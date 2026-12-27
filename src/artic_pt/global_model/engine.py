"""Unified country-agnostic multi-resolution Log-NB2 Cross-Basis DLNM + Full-Covariance Matrix BLUP engine for ARTIC.

Implements:
- 100% continuously updated zero-key weekly data spine (OECD SDMX + Eurostat + US CDC/NCHS 2014 - 2026 + Statistics Canada)
- True sub-national elderly vulnerability demography (Eurostat demo_r_pjangrp3, US CDC y5bj-9g5w, StatCan 13-10-0768)
- GeoNames cities15000 population-weighted multi-metro exposure (zero geometric polygon centroids)
- Uninterrupted daily physical meteorology fused with NASA POWER MERRA-2 Specific Humidity (QV2M, g/kg)
- Mortality-derived empirical MMT & MMP via 3-df Natural Cubic B-Spline + Full-Covariance Matrix mvmeta BLUP
- Daily-first causal smooth lag convolution (acute 0-6d, delayed 2-18d, extended 8-26d, harvesting 18-35d)
- Biophysical predictors: sub-MMT cold, 21d cold-snap acclimatization shock, Shaman-Kohn dry-cold QV2M deficit, cryo-stress
- Joint Penalized Log-Link Poisson/NB2 L-BFGS-B MLE with inverse-Hessian epistemic variance
- Full-covariance matrix Multivariate Empirical-Bayes BLUP meta-regression (Gasparrini 2012) with Cochran Q & I^2
- Zero-leakage causal respiratory surveillance (US CDC NHSN real admissions, ECDC ERVISS, WHO FluNet) + Cold x Pathogen synergy
- Exact Discrete Negative Binomial (NB2) predictive densities: Laio-Tamea pinball-exact NB2 CRPS, NB2 Log-Score,
  asymmetric NB2 95% PIs, Czado-Gneiting-Held randomized discrete PIT, and out-of-fold inner-CV Cox log-odds calibration
- 6-model head-to-head benchmark (EuroMOMO-Serfling, Causal-AR, Forecaster.health-style Pure-Temp DLNM-BLUP,
  Single-Unit GBR-Local, Pooled Poisson-Deviance HistGradientBoosting, ARTIC v1.0.0) with 10,000x bootstrap,
  paired Wilcoxon signed-rank, and Diebold-Mariano-West Newey-West HAC tests
- Zero-shot Leave-One-Country-Out (LOCO) spatial generalization across sovereign countries
- Real archived operational NOAA NCEP GFS-MEX (D+1..D+7) verification + empirical 51-member ECMWF IFS dispersion replays
- Open-Meteo CAMS PM2.5 winter inversion co-exposure sensitivity audit
"""

from dataclasses import dataclass
import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.special import erf, expit, logit
from scipy.stats import nbinom, norm, wilcoxon
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.data_sources import (
    GLOBAL_CACHE_DIR,
    build_population_weighted_urban_anchors,
    compute_canadian_province_elderly_index,
    dewpoint_to_qv2m_gkg,
    fetch_ecdc_erviss_weekly,
    fetch_eurostat_nuts2,
    fetch_eurostat_nuts3,
    fetch_eurostat_subnational_demography,
    fetch_geonames_cities15000,
    fetch_gisco_boundaries,
    fetch_meteostat_station_catalog,
    fetch_noaa_gfsmex_archived_nwp,
    fetch_oecd_eu_sovereign_weekly,
    fetch_openmeteo_ecmwf_ensemble_batch,
    fetch_openmeteo_recent_and_forecast_batch,
    fetch_statcan_weekly_mortality,
    fetch_us_cdc_nhsn_respiratory_weekly,
    fetch_us_cdc_state_elderly_index,
    fetch_us_cdc_state_weekly,
    fetch_who_flunet_global,
    fetch_worldbank_demography,
    load_station_daily_weather,
    snap_to_synoptic_cell,
    sync_meteostat_daily_batch,
    sync_nasa_power_synoptic_grid,
)

logger = logging.getLogger(__name__)

GLOBAL_VAL_PATH = DATA_CACHE_DIR / "global_multiscale_validation.json"
GLOBAL_LIVE_PATH = DATA_CACHE_DIR / "global_live_forecast_state.json"

COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2022-03-15")

_NB2_TAUS = (np.arange(96, dtype=float) + 0.5) / 96.0


@dataclass
class EngineConfig:
    use_population_weighted_urban: bool = True
    use_loglink_nb2: bool = True
    use_biophysical_qv2m_shock: bool = True
    use_walkforward_preseason_anchor: bool = True
    use_multivariate_blup: bool = True
    use_nb2_conformal_calibration: bool = True
    use_multisource_pathogens: bool = True
    run_competing_benchmarks: bool = False


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def _nb2_params_from_mean_sd(mu: np.ndarray, sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert mean mu > 0 and standard deviation sigma into exact scipy.stats.nbinom(n, p) parameters."""
    mu_s = np.maximum(np.asarray(mu, dtype=float), 1e-3)
    var_s = np.maximum(np.asarray(sigma, dtype=float) ** 2, mu_s + 1e-3)
    p = np.clip(mu_s / var_s, 1e-5, 1.0 - 1e-5)
    n = np.maximum(mu_s * p / (1.0 - p), 1e-4)
    return n, p


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score (Gneiting & Raftery, JASA 2007) for N(mu, sigma^2)."""
    sig = np.maximum(np.asarray(sigma, dtype=float), 1e-4)
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sig
    return sig * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - 1.0 / math.sqrt(math.pi))


def crps_nb2(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Vectorized Laio-Tamea (2007) pinball-exact CRPS for discrete Negative Binomial NB2(mu, sigma^2)."""
    y_arr = np.maximum(0.0, np.asarray(y, dtype=float))
    n, p = _nb2_params_from_mean_sd(mu, sigma)
    q = nbinom.ppf(_NB2_TAUS[:, None], n[None, :], p[None, :])
    u = y_arr[None, :] - q
    return 2.0 * np.mean(u * (_NB2_TAUS[:, None] - (u < 0.0)), axis=0)


def crpss_score(
    y: np.ndarray,
    mu_model: np.ndarray,
    sig_model: np.ndarray,
    mu_base: np.ndarray,
    sig_base: np.ndarray,
    discrete_nb2: bool = True,
) -> float:
    """Continuous Ranked Probability Skill Score (%) vs seasonal Serfling predictive density (exact discrete NB2 default)."""
    fn = crps_nb2 if discrete_nb2 else crps_gaussian
    c_mod = float(np.mean(fn(y, mu_model, sig_model)))
    c_bas = float(np.mean(fn(y, mu_base, sig_base)))
    if c_bas <= 1e-9:
        return 0.0
    return float(100.0 * (1.0 - c_mod / c_bas))


def nb2_log_score_skill(
    y: np.ndarray,
    mu_model: np.ndarray,
    sig_model: np.ndarray,
    mu_base: np.ndarray,
    sig_base: np.ndarray,
) -> float:
    """Discrete Negative Binomial Log-Score Skill (mean nats gained per week: logpmf_model - logpmf_base)."""
    y_int = np.maximum(0, np.round(np.asarray(y, dtype=float)).astype(int))
    n_m, p_m = _nb2_params_from_mean_sd(mu_model, sig_model)
    n_b, p_b = _nb2_params_from_mean_sd(mu_base, sig_base)
    lp_m = np.clip(nbinom.logpmf(y_int, n_m, p_m), -50.0, 0.0)
    lp_b = np.clip(nbinom.logpmf(y_int, n_b, p_b), -50.0, 0.0)
    return float(np.mean(lp_m - lp_b))


def nb2_intervals_and_pit(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact asymmetric discrete NB2 95% PIs [Q0.025, Q0.975] and Czado-Gneiting-Held (2009) randomized discrete PIT."""
    y_int = np.maximum(0, np.round(np.asarray(y, dtype=float)).astype(int))
    n, p = _nb2_params_from_mean_sd(mu, sigma)
    lo = nbinom.ppf(0.025, n, p)
    hi = nbinom.ppf(0.975, n, p)
    f_hi = nbinom.cdf(y_int, n, p)
    f_lo = np.where(y_int > 0, nbinom.cdf(np.maximum(y_int - 1, 0), n, p), 0.0)
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.0, 1.0, size=len(y_int))
    pit = np.clip(f_lo + v * np.maximum(0.0, f_hi - f_lo), 0.0, 1.0)
    return lo, hi, pit


def brier_skill_score(y_bin: np.ndarray, prob: np.ndarray) -> Tuple[float, float]:
    """Return (Brier Score, Brier Skill Score) against sample climatology base rate."""
    yb = np.asarray(y_bin, dtype=float)
    pr = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    bs = float(np.mean((pr - yb) ** 2))
    p_bar = float(np.mean(yb))
    bs_clim = p_bar * (1.0 - p_bar)
    bss = 1.0 - bs / bs_clim if bs_clim > 1e-6 else 0.0
    return bs, float(bss)


def _bootstrap_paired_ci_p(vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    """10,000x unit-bootstrap 95% CI, bootstrap two-sided p-value, and paired Wilcoxon signed-rank p-value."""
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        m = float(np.mean(arr)) if n else 0.0
        return {"mean": round(m, 2), "ci95": [round(m, 2), round(m, 2)], "p_value": 1.0, "wilcoxon_p": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_two = 2.0 * min(float(np.mean(means <= 0.0)), float(np.mean(means >= 0.0)))
    try:
        nz = arr[np.abs(arr) > 1e-12]
        w_p = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
    except Exception:
        w_p = 1.0
    return {
        "mean": round(float(np.mean(arr)), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "p_value": float(max(p_two, 1.0 / n_boot)),
        "wilcoxon_p": float(w_p),
    }


def _diebold_mariano_hac_p(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 4) -> Tuple[float, float]:
    """Diebold-Mariano-West (1995) Newey-West Bartlett HAC test comparing weekly loss_a vs loss_b (d = b - a > 0 favors a)."""
    d = np.asarray(loss_b, dtype=float) - np.asarray(loss_a, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return 0.0, 1.0
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc)) / n
    var_hac = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        w_k = 1.0 - k / (lag + 1.0)
        gk = float(np.dot(dc[k:], dc[:-k])) / n
        var_hac += 2.0 * w_k * gk
    se = math.sqrt(max(var_hac, 1e-12) / n)
    z = d_bar / max(se, 1e-12)
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return round(float(z), 3), float(p)


def bioclimatic_zone(
    lat: float,
    winter_tmean_c: float,
    annual_prcp_mm: float = 700.0,
    mmt_c: Optional[float] = None,
) -> str:
    """Classify any global/US/Canadian/European region into 6 objective bioclimatic regimes."""
    if abs(lat) < 18.0 or winter_tmean_c >= 20.0:
        return "Tropical"
    if winter_tmean_c < 0.5:
        return "Boreal / Nordic"
    if winter_tmean_c < 4.8:
        return "Temperate Continental"
    maritime_span = (mmt_c - winter_tmean_c) if mmt_c is not None else 12.0
    if 48.0 <= abs(lat) <= 60.0 and 2.5 <= winter_tmean_c < 8.8 and (annual_prcp_mm >= 550.0 or maritime_span < 11.8):
        return "Temperate Oceanic"
    if winter_tmean_c < 9.2 and annual_prcp_mm >= 650.0 and abs(lat) >= 44.0:
        return "Temperate Oceanic"
    if winter_tmean_c < 14.5:
        return "Mediterranean / Warm Temperate"
    return "Subtropical / Arid"


def _cold_season_mask(dates: pd.DatetimeIndex, lat: float, daily_tavg: Optional[pd.Series] = None) -> np.ndarray:
    """Hemisphere-aware 4-month cold-season mask (Dec-Mar North, Jun-Sep South, coolest 4m Tropics)."""
    months = pd.DatetimeIndex(dates).month.to_numpy()
    if lat >= 15.0:
        return (months == 12) | (months <= 3)
    if lat <= -15.0:
        return (months >= 6) & (months <= 9)
    if daily_tavg is not None and len(daily_tavg) >= 365:
        m_means = daily_tavg.groupby(daily_tavg.index.month).mean()
        best_start, best_val = 12, 999.0
        for s in range(1, 13):
            ms = [((s - 1 + k) % 12) + 1 for k in range(4)]
            v = float(m_means.reindex(ms).mean())
            if v < best_val:
                best_val = v
                best_start = s
        cool_ms = {((best_start - 1 + k) % 12) + 1 for k in range(4)}
        return np.isin(months, list(cool_ms))
    return (months == 12) | (months <= 3)


def _season_id_array(dates: pd.DatetimeIndex, lat: float) -> np.ndarray:
    yrs = dates.year.to_numpy(dtype=int)
    mos = dates.month.to_numpy(dtype=int)
    if lat >= 15.0:
        return np.where(mos >= 10, yrs + 1, yrs)
    return yrs


def _season_start_ts(season_yr: int, lat: float) -> pd.Timestamp:
    if lat >= 15.0:
        return pd.Timestamp(f"{season_yr - 1}-11-15")
    if lat <= -15.0:
        return pd.Timestamp(f"{season_yr}-05-15")
    return pd.Timestamp(f"{season_yr}-01-01")


def _build_daily_lag_kernels() -> Dict[str, np.ndarray]:
    """Smooth biophysical daily lag kernels (acute 0-6d, delayed 2-18d, extended 8-26d, harvesting 18-35d)."""
    l_ac = np.arange(7, dtype=float)
    k_ac = ((l_ac + 0.5) ** 0.6) * np.exp(-l_ac / 1.8)
    k_ac /= k_ac.sum()

    l_del = np.arange(19, dtype=float)
    k_del = np.where(l_del >= 2.0, np.exp(-0.5 * ((l_del - 7.5) / 3.8) ** 2), 0.0)
    k_del /= k_del.sum()

    l_ext = np.arange(27, dtype=float)
    k_ext = np.where(l_ext >= 8.0, np.exp(-0.5 * ((l_ext - 16.5) / 4.8) ** 2), 0.0)
    k_ext /= k_ext.sum()

    l_hv = np.arange(36, dtype=float)
    k_hv = np.where(l_hv >= 18.0, np.exp(-0.5 * ((l_hv - 26.5) / 5.5) ** 2), 0.0)
    k_hv /= k_hv.sum()

    return {"acute": k_ac, "delayed": k_del, "extended": k_ext, "harvest": k_hv}


DAILY_KERNELS = _build_daily_lag_kernels()


def _causal_convolve(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    xc = np.nan_to_num(x, nan=0.0)
    return np.convolve(xc, kernel, mode="full")[: len(xc)]


def _natural_cubic_spline_3df(x: np.ndarray, knots: Tuple[float, float, float, float]) -> np.ndarray:
    """3-df natural cubic spline basis (boundary knots k0, k3; internal knots k1, k2; linear outside boundary)."""
    k0, k1, k2, k3 = knots
    denom = max(k3 - k0, 1e-4)

    def _d(z: np.ndarray, kj: float) -> np.ndarray:
        return (np.maximum(0.0, z - kj) ** 3 - np.maximum(0.0, z - k3) ** 3) / max(k3 - kj, 1e-4)

    xs = (x - k0) / denom
    d1 = _d(x, k0) - _d(x, k2)
    d2 = _d(x, k1) - _d(x, k2)
    sc = max(denom ** 2, 1.0)
    return np.column_stack([xs, d1 / sc, d2 / sc])


def aggregate_multi_metro_exposure(
    anchor_list: List[Dict[str, Any]],
    st_cache: Dict[str, Optional[pd.DataFrame]],
    lat: float,
    train_cutoff_str: str,
    mmt_override_c: Optional[float] = None,
) -> Optional[Tuple[pd.DataFrame, Dict[str, float]]]:
    """Compute daily biophysical cold + humidity + 21d shock + 3-df spline features AT EACH URBAN STATION first,
    convolve with smooth daily lag kernels, then aggregate by GeoNames population weights into ISO weeks."""
    valid_entries = []
    for anc in anchor_list:
        df_s = st_cache.get(anc["station_id"])
        if df_s is not None and len(df_s) >= 1200:
            valid_entries.append((float(anc["weight"]), float(anc["lat"]), df_s))
    if not valid_entries:
        return None
    w_sum = sum(x[0] for x in valid_entries)
    norm_entries = [(w / max(w_sum, 1e-9), alat, df_s) for w, alat, df_s in valid_entries]

    feat_cols = [
        "tavg", "tmin", "qv2m",
        "cm_ac", "cm_del", "cm_ext", "cm_hv",
        "cmod_ac", "cmod_del", "csev_ac", "csev_del",
        "shock_ac", "shock_del", "dry_qv_del", "cryo_ac",
        "warm_ac", "warm_del",
        "sp0", "sp1", "sp2",
    ]
    per_metro_dfs = []
    mmt_acc, p25_acc, p08_acc, win_acc, prcp_acc, q35_acc, t_iqr_acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    k_acc = np.zeros(4, dtype=float)
    cutoff_ts = pd.Timestamp(train_cutoff_str)
    k_cum = np.zeros(27, dtype=float)
    k_cum[: len(DAILY_KERNELS["acute"])] += 0.25 * DAILY_KERNELS["acute"]
    k_cum[: len(DAILY_KERNELS["delayed"])] += 0.50 * DAILY_KERNELS["delayed"]
    k_cum[: len(DAILY_KERNELS["extended"])] += 0.25 * DAILY_KERNELS["extended"]
    k_cum /= k_cum.sum()

    for wt, alat, df_s in norm_entries:
        dt = pd.to_datetime(df_s["date"])
        tr_w = (dt < cutoff_ts).to_numpy()
        if int(tr_w.sum()) < 365:
            tr_w = np.ones(len(df_s), dtype=bool)
        tavg = df_s["tavg"].to_numpy(dtype=float)
        tmin = df_s["tmin"].to_numpy(dtype=float)
        wspd = df_s["wspd"].to_numpy(dtype=float)
        prcp = df_s["prcp"].to_numpy(dtype=float)
        qv2m = df_s["qv2m"].to_numpy(dtype=float) if "qv2m" in df_s.columns else dewpoint_to_qv2m_gkg(tmin - 1.0)

        p68_init = float(np.nanpercentile(tavg[tr_w], 68))
        mmt_c = float(mmt_override_c) if (mmt_override_c is not None and np.isfinite(mmt_override_c)) else p68_init
        p25_tmin = float(np.nanpercentile(tmin[tr_w], 25))
        p08_tmin = float(np.nanpercentile(tmin[tr_w], 8))
        if p08_tmin >= p25_tmin - 0.5:
            p08_tmin = p25_tmin - 1.5
        t_iqr = float(np.nanpercentile(tavg[tr_w], 75) - np.nanpercentile(tavg[tr_w], 25))

        k0, k1, k2, k3 = [float(np.nanpercentile(tavg[tr_w], q)) for q in (2, 25, 65, 95)]
        if k3 <= k0 + 2.0:
            k0, k1, k2, k3 = k0 - 2.0, k0, k0 + 2.0, k0 + 4.0
        k_acc += wt * np.array([k0, k1, k2, k3], dtype=float)
        sp_mat = _natural_cubic_spline_3df(tavg, (k0, k1, k2, k3))

        cold_s = _cold_season_mask(dt, alat, pd.Series(tavg, index=dt))
        tr_win = tr_w & cold_s
        win_tmean = float(np.nanmean(tavg[tr_win])) if int(tr_win.sum()) >= 30 else float(np.nanmean(tavg[tr_w]))
        p50_win = float(np.nanpercentile(tavg[tr_win], 50)) if int(tr_win.sum()) >= 30 else float(np.nanpercentile(tavg[tr_w], 30))
        q35_win = float(np.nanpercentile(qv2m[tr_win], 35)) if int(tr_win.sum()) >= 30 else float(np.nanpercentile(qv2m[tr_w], 35))
        ann_prcp = float(np.nanmean(prcp[tr_w])) * 365.25

        mmt_acc += wt * mmt_c
        p25_acc += wt * p25_tmin
        p08_acc += wt * p08_tmin
        win_acc += wt * win_tmean
        prcp_acc += wt * ann_prcp
        q35_acc += wt * q35_win
        t_iqr_acc += wt * t_iqr

        c_mmt = np.maximum(0.0, mmt_c - tavg)
        c_mod = np.maximum(0.0, p25_tmin - tmin)
        c_sev = np.maximum(0.0, p08_tmin - tmin)
        t_roll21 = pd.Series(tavg).shift(1).rolling(21, min_periods=7).mean().fillna(tavg[0]).to_numpy(dtype=float)
        shock21 = np.maximum(0.0, t_roll21 - tavg - 2.5)
        dry_qv = np.maximum(0.0, q35_win - qv2m) * (tavg < mmt_c).astype(float)
        cryo = c_mod * (0.25 * (wspd / 20.0) + 0.25 * np.minimum(prcp / 10.0, 1.5))
        warm_w = np.maximum(0.0, tavg - p50_win)

        sub = pd.DataFrame(
            {
                "date": df_s["date"].to_numpy(),
                "wt": wt,
                "tavg": tavg * wt,
                "tmin": tmin * wt,
                "qv2m": qv2m * wt,
                "cm_ac": _causal_convolve(c_mmt, DAILY_KERNELS["acute"]) * wt,
                "cm_del": _causal_convolve(c_mmt, DAILY_KERNELS["delayed"]) * wt,
                "cm_ext": _causal_convolve(c_mmt, DAILY_KERNELS["extended"]) * wt,
                "cm_hv": _causal_convolve(c_mmt, DAILY_KERNELS["harvest"]) * wt,
                "cmod_ac": _causal_convolve(c_mod, DAILY_KERNELS["acute"]) * wt,
                "cmod_del": _causal_convolve(c_mod, DAILY_KERNELS["delayed"]) * wt,
                "csev_ac": _causal_convolve(c_sev, DAILY_KERNELS["acute"]) * wt,
                "csev_del": _causal_convolve(c_sev, DAILY_KERNELS["delayed"]) * wt,
                "shock_ac": _causal_convolve(shock21, DAILY_KERNELS["acute"]) * wt,
                "shock_del": _causal_convolve(shock21, DAILY_KERNELS["delayed"]) * wt,
                "dry_qv_del": _causal_convolve(dry_qv, DAILY_KERNELS["delayed"]) * wt,
                "cryo_ac": _causal_convolve(cryo, DAILY_KERNELS["acute"]) * wt,
                "warm_ac": _causal_convolve(warm_w, DAILY_KERNELS["acute"]) * wt,
                "warm_del": _causal_convolve(warm_w, DAILY_KERNELS["delayed"]) * wt,
                "sp0": _causal_convolve(sp_mat[:, 0], k_cum) * wt,
                "sp1": _causal_convolve(sp_mat[:, 1], k_cum) * wt,
                "sp2": _causal_convolve(sp_mat[:, 2], k_cum) * wt,
            }
        )
        per_metro_dfs.append(sub)

    comb = pd.concat(per_metro_dfs, ignore_index=True)
    daily = comb.groupby("date", as_index=False)[["wt"] + feat_cols].sum()
    w_d = np.maximum(daily["wt"].to_numpy(dtype=float), 1e-6)
    for col in feat_cols:
        daily[col] = daily[col].to_numpy(dtype=float) / w_d

    dt = pd.to_datetime(daily["date"])
    daily["dt"] = dt
    iso = dt.dt.isocalendar()
    daily["year"] = iso["year"].astype(int)
    daily["period"] = iso["week"].astype(int)
    daily["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(daily["year"], daily["period"])]

    agg_spec = {"date": ("dt", "min"), "year": ("year", "first"), "period": ("period", "first"), "n_days": ("tavg", "count")}
    for col in feat_cols:
        agg_spec[col] = (col, "mean")
    agg = daily.groupby("time_key", as_index=False).agg(**agg_spec)
    agg = agg[agg["n_days"] >= 4].sort_values("date").reset_index(drop=True)
    clim_meta = {
        "mmt_c": round(mmt_acc, 2),
        "mmp_pct": 68.0,
        "p25_tmin_c": round(p25_acc, 2),
        "p08_tmin_c": round(p08_acc, 2),
        "winter_tmean_c": round(win_acc, 2),
        "t_iqr_c": round(t_iqr_acc, 2),
        "q35_gkg": round(q35_acc, 2),
        "annual_prcp_mm": round(prcp_acc, 1),
        "spline_knots": [round(float(v), 2) for v in k_acc],
        "zone": bioclimatic_zone(lat, win_acc, prcp_acc, mmt_c=mmt_acc),
    }
    return agg, clim_meta


def _shift_arr(x: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return x.copy()
    out = np.zeros_like(x)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def _estimate_nb2_params(y_tr: np.ndarray, mu_tr: np.ndarray, use_nb2: bool) -> Tuple[float, float]:
    """Estimate Negative Binomial (NB2) variance params Var(Y) = phi*mu + alpha*mu^2."""
    valid = np.isfinite(y_tr) & np.isfinite(mu_tr)
    y_v = y_tr[valid]
    mu_safe = np.maximum(mu_tr[valid], 1.0)
    if len(y_v) < 6:
        return 2.0, 0.002 if use_nb2 else 0.0
    e2 = (y_v - mu_safe) ** 2
    if not use_nb2:
        phi = float(np.clip(np.nanmean(e2 / mu_safe), 1.0, 40.0))
        return phi, 0.0
    scale = float(np.maximum(np.mean(mu_safe), 1.0))
    A = np.column_stack([mu_safe, (mu_safe ** 2) / scale])
    w = 1.0 / np.maximum(mu_safe, 10.0)
    sol, _ = nnls(A * w[:, None], e2 * w)
    phi = float(max(1.0, sol[0]))
    alpha = float(max(0.0, sol[1] / scale))
    emp_var = float(np.mean(e2))
    pred_var = float(np.mean(phi * mu_safe + alpha * (mu_safe ** 2)))
    if pred_var < 0.85 * emp_var and emp_var > 0:
        ratio = (0.95 * emp_var) / max(pred_var, 1e-6)
        phi *= ratio
        alpha *= ratio
    return phi, alpha


def _build_design_matrices(
    df_p: pd.DataFrame,
    tr_base: np.ndarray,
    use_bio: bool,
    use_pathogen: bool,
    lag_pathogen: int = 2,
) -> Tuple[np.ndarray, int, np.ndarray, bool]:
    """Build daily-convolved cross-basis design matrix X, n_bio_cols, relief/harvesting matrix W, and pathogen flag."""
    cols_x = [
        df_p["cm_ac"].to_numpy(dtype=float),
        df_p["cm_del"].to_numpy(dtype=float),
        df_p["cm_ext"].to_numpy(dtype=float),
        df_p["cmod_ac"].to_numpy(dtype=float),
        df_p["cmod_del"].to_numpy(dtype=float),
        df_p["csev_ac"].to_numpy(dtype=float),
        df_p["csev_del"].to_numpy(dtype=float),
    ]
    if use_bio:
        cols_x.extend(
            [
                df_p["shock_ac"].to_numpy(dtype=float),
                df_p["shock_del"].to_numpy(dtype=float),
                df_p["dry_qv_del"].to_numpy(dtype=float),
                df_p["cryo_ac"].to_numpy(dtype=float),
            ]
        )
    n_bio_cols = len(cols_x)

    has_path_signal = False
    if use_pathogen and ("viral_idx" in df_p.columns):
        v_raw = np.log1p(np.maximum(0.0, np.nan_to_num(df_p["viral_idx"].to_numpy(dtype=float), nan=0.0)))
        v_l1 = _shift_arr(v_raw, lag_pathogen)
        v_l2 = _shift_arr(v_raw, lag_pathogen + 1)
        has_path_signal = bool(np.any(tr_base) and float(np.std(v_l1[tr_base])) > 1e-4)
        if has_path_signal:
            cm_del = df_p["cm_del"].to_numpy(dtype=float)
            cm_p90 = float(np.nanpercentile(cm_del[tr_base], 90)) if np.any(tr_base) else 1.0
            syn_cv = np.clip(cm_del / max(cm_p90, 0.5), 0.0, 2.0) * v_l1
            cols_x.extend([v_l1, v_l2, syn_cv])

    X = np.nan_to_num(np.column_stack(cols_x), nan=0.0)
    W = np.nan_to_num(
        np.column_stack(
            [
                -df_p["warm_ac"].to_numpy(dtype=float),
                -df_p["warm_del"].to_numpy(dtype=float),
                -df_p["cm_hv"].to_numpy(dtype=float),
            ]
        ),
        nan=0.0,
    )
    return X, n_bio_cols, W, has_path_signal


def _fit_baseline_serfling(
    dt: pd.DatetimeIndex,
    y: np.ndarray,
    lat: float,
    tr_base: np.ndarray,
    cfg: EngineConfig,
    season_start_ts: Optional[pd.Timestamp],
    lag_pub_periods: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Fit EuroMOMO two-sided trimmed harmonic baseline (log-link mean-aligned when use_loglink_nb2=True)."""
    n = len(y)
    is_cold = _cold_season_mask(dt, lat)
    doy = dt.dayofyear.to_numpy(dtype=float)
    t_yr = (dt.year.to_numpy(dtype=float) - 2020.0) + doy / 365.25
    min_t = float(np.min(t_yr[tr_base])) if np.any(tr_base) else float(np.min(t_yr))
    max_t = float(np.max(t_yr[tr_base])) if np.any(tr_base) else float(np.max(t_yr))
    span_yr = max_t - min_t

    if cfg.use_walkforward_preseason_anchor:
        t_col = np.minimum(t_yr, max_t + 0.35) if span_yr >= 3.5 else np.zeros(n, dtype=float)
        P_h = np.diag([0.0, 2.0, 0.05, 0.05, 0.05, 0.05])
    else:
        t_col = t_yr
        P_h = np.zeros((6, 6), dtype=float)

    w1 = 2.0 * np.pi * doy / 365.25
    w2 = 4.0 * np.pi * doy / 365.25
    H = np.column_stack([np.ones(n), t_col, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    sw_all = np.power(0.5, np.maximum(0.0, max_t - t_yr) / 4.5)

    def _solve(m_bool: np.ndarray, target: np.ndarray) -> np.ndarray:
        sw = np.sqrt(sw_all[m_bool])
        Hw = H[m_bool] * sw[:, None]
        yw = target[m_bool] * sw
        if cfg.use_walkforward_preseason_anchor:
            return np.linalg.solve(Hw.T @ Hw + P_h, Hw.T @ yw)
        beta, *_ = np.linalg.lstsq(Hw, yw, rcond=None)
        return beta

    if cfg.use_loglink_nb2:
        log_y = np.log(np.maximum(y, 0.5))
        b_h = _solve(tr_base, log_y)
        b0 = np.exp(np.clip(H @ b_h, -0.7, 13.0))
        ratio0 = np.where(np.isfinite(y), y / np.maximum(b0, 0.5), np.nan)
        clean_m = tr_base
        if int(tr_base.sum()) >= 48:
            q_cut = 78 if cfg.use_walkforward_preseason_anchor else 82
            q_val = float(np.nanpercentile(ratio0[tr_base], q_cut))
            cand_m = tr_base & (ratio0 <= q_val) if cfg.use_walkforward_preseason_anchor else tr_base & (~(is_cold & (ratio0 > q_val)))
            if int(cand_m.sum()) >= 28:
                clean_m = cand_m
                b_h = _solve(clean_m, log_y)
        b0 = np.exp(np.clip(H @ b_h, -0.7, 13.0))
        num_al = float(np.sum(sw_all[clean_m] * y[clean_m]))
        den_al = float(np.sum(sw_all[clean_m] * b0[clean_m]))
        if den_al > 1e-6 and num_al > 0.0:
            b0 = np.maximum(0.5, b0 * (num_al / den_al))
    else:
        b_h = _solve(tr_base, y)
        b0 = np.maximum(1.0, H @ b_h)
        res0 = y - b0
        clean_m = tr_base
        if int(tr_base.sum()) >= 48:
            q_val = float(np.nanpercentile(res0[tr_base], 82))
            cand_m = tr_base & (~(is_cold & (res0 > q_val)))
            if int(cand_m.sum()) >= 28:
                clean_m = cand_m
                b_h = _solve(clean_m, y)
        b0 = np.maximum(1.0, H @ b_h)

    gamma_pre = 1.0
    if cfg.use_walkforward_preseason_anchor and season_start_ts is not None:
        anchor_lo = season_start_ts - pd.Timedelta(days=240)
        anchor_hi = season_start_ts - pd.Timedelta(days=7 * lag_pub_periods)
        pre_m = clean_m & (~is_cold) & (dt >= anchor_lo) & (dt <= anchor_hi)
        n_pre = int(pre_m.sum())
        if n_pre >= 5:
            r_pre = float(np.median(y[pre_m] / np.maximum(b0[pre_m], 1.0)))
            gamma_pre = float(np.clip((n_pre * r_pre + 10.0) / (n_pre + 10.0), 0.80, 1.25))
    baseline = np.maximum(0.5, gamma_pre * b0)
    return baseline, sw_all, is_cold, gamma_pre, clean_m


def _fit_multivariate_blup_meta(
    uids: List[str],
    meta_feats: np.ndarray,
    betas_mat: np.ndarray,
    vars_or_covs: Any,
    nonneg_prior: bool = True,
    max_shrink: float = 0.72,
) -> Dict[str, Any]:
    """Full-covariance Matrix Multivariate Empirical-Bayes BLUP meta-regression (Gasparrini, Stat Med 2012).

    Accepts either a list of full (p_c, p_c) Stage-1 covariance matrices V_r or a (R, p_c) diagonal variance array.
    Returns per-unit BLUP priors, matrix shrinkage operators S_r = Psi (Psi + V_r)^{-1}, and Cochran Q / I^2 metrics.
    """
    R, p_c = betas_mat.shape
    if R < 4:
        return {}

    if isinstance(vars_or_covs, list):
        V_list = [np.asarray(v, dtype=float) for v in vars_or_covs]
    else:
        vm = np.maximum(np.asarray(vars_or_covs, dtype=float), 1e-5)
        V_list = [np.diag(vm[i]) for i in range(R)]

    m_raw = np.nan_to_num(meta_feats, nan=0.0)
    mu_m = np.mean(m_raw, axis=0)
    sd_m = np.maximum(np.std(m_raw, axis=0), 1e-4)
    M = np.column_stack([np.ones(R), (m_raw - mu_m) / sd_m])
    q_m = M.shape[1]
    reg_m = 0.5 * np.eye(q_m)
    reg_m[0, 0] = 1e-4

    B = np.maximum(0.0, betas_mat) if nonneg_prior else np.asarray(betas_mat, dtype=float)
    V_mean = np.mean(V_list, axis=0)
    emp_cov = np.cov(B, rowvar=False) if R > p_c else np.diag(np.var(B, axis=0))
    if np.ndim(emp_cov) == 0:
        emp_cov = np.array([[float(emp_cov)]])

    def _project_psd(mat: np.ndarray, lo: float = 5e-4, hi: float = 0.25) -> np.ndarray:
        sym = 0.5 * (mat + mat.T)
        ev, ec = np.linalg.eigh(sym)
        ev = np.clip(ev, lo, hi)
        return (ec * ev[None, :]) @ ec.T

    Psi = _project_psd(emp_cov - 0.5 * V_mean, lo=5e-4, hi=0.25)

    # Compute Cochran Q and I^2 on cumulative cold effect (scalar sum of biophysical basis, Gasparrini 2015 convention)
    c_vec = np.sum(B, axis=1)
    v_cum = np.array([max(float(np.sum(V_list[i])), 1e-5) for i in range(R)], dtype=float)
    w_null = 1.0 / v_cum
    c_bar = float(np.sum(w_null * c_vec) / max(np.sum(w_null), 1e-9))
    Q_null = float(np.sum(w_null * ((c_vec - c_bar) ** 2)))
    df_null = max(R - 1, 1)
    i2_null = max(0.0, 100.0 * (Q_null - df_null) / max(Q_null, 1e-6))

    # Iterative multivariate GLS + EM update for Gamma and full covariance Psi
    Gamma = np.zeros((q_m, p_c), dtype=float)
    for _ in range(4):
        A_w = np.zeros((R, p_c), dtype=float)
        for i in range(R):
            inv_tot = np.linalg.pinv(Psi + V_list[i] + 1e-6 * np.eye(p_c))
            A_w[i] = np.maximum(np.diag(inv_tot), 1e-4)
        for j in range(p_c):
            wj = A_w[:, j]
            MW = M.T * wj[None, :]
            Gamma[:, j] = np.linalg.solve(MW @ M + reg_m, MW @ B[:, j])
        res = B - (M @ Gamma)
        S_acc = np.zeros((p_c, p_c), dtype=float)
        for i in range(R):
            S_acc += np.outer(res[i], res[i]) - 0.5 * V_list[i]
        Psi = _project_psd(S_acc / max(R - q_m, 1), lo=5e-4, hi=0.25)

    # Residual Cochran Q and I^2 after climate + sub-national demographic meta-regression
    c_pred = np.sum(M @ Gamma, axis=1)
    Q_res = float(np.sum(w_null * ((c_vec - c_pred) ** 2)))
    df_res = max(R - q_m, 1)
    i2_res = max(0.0, 100.0 * (Q_res - df_res) / max(Q_res, 1e-6))

    priors = np.maximum(0.0, M @ Gamma) if nonneg_prior else (M @ Gamma)
    out: Dict[str, Any] = {
        "_meta_diagnostics": {
            "gamma": Gamma.tolist(),
            "mu_m": mu_m.tolist(),
            "sd_m": sd_m.tolist(),
            "q_null": round(Q_null, 1),
            "i2_null_pct": round(i2_null, 1),
            "q_resid": round(Q_res, 1),
            "i2_resid_pct": round(i2_res, 1),
            "i2_explained_pp": round(max(0.0, i2_null - i2_res), 1),
        }
    }
    for i, uid in enumerate(uids):
        tot_inv = np.linalg.pinv(Psi + V_list[i] + 1e-6 * np.eye(p_c))
        # Shrinkage matrix toward prior: W_shrink = V_i (Psi + V_i)^{-1}
        W_sh = V_list[i] @ tot_inv
        # Bound spectral norm / diagonal shrinkage smoothly to [0, max_shrink]
        w_diag = np.clip(np.diag(W_sh), 0.0, max_shrink)
        eig_max = float(np.max(np.abs(np.linalg.eigvals(W_sh))))
        if eig_max > max_shrink:
            W_sh = W_sh * (max_shrink / eig_max)
        out[uid] = {
            "blup_prior_std": priors[i],
            "blup_shrink_w": w_diag,
            "blup_shrink_mat": W_sh,
        }
    return out


def _estimate_cohort_empirical_mmt(
    units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
) -> Dict[str, Tuple[float, float]]:
    """Estimate mortality-derived empirical MMT (C) and MMP (%) per unit via 3-df Natural Cubic B-Spline + Matrix BLUP."""
    uids, meta_rows, sp_betas, sp_covs, unit_knots, unit_tavg = [], [], [], [], {}, {}
    cutoff_ts = pd.Timestamp(train_cutoff)
    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
        tr_m = (dt < cutoff_ts) & (~np.isnan(y)) & not_covid
        if int(tr_m.sum()) < 48 or "sp0" not in df_p.columns:
            continue
        doy = dt.dayofyear.to_numpy(dtype=float)
        w1 = 2.0 * np.pi * doy / 365.25
        w2 = 4.0 * np.pi * doy / 365.25
        H = np.column_stack([np.ones(len(df_p)), np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
        S = df_p[["sp0", "sp1", "sp2"]].to_numpy(dtype=float)
        Z = np.hstack([H[tr_m], S[tr_m]])
        y_tr = y[tr_m]
        mu_bar = max(float(np.mean(y_tr)), 1.0)
        w_dev = np.ones(len(y_tr), dtype=float) / mu_bar
        pen = np.array([0.0, 0.1, 0.1, 0.1, 0.1, 4.0, 4.0, 4.0], dtype=float)
        z0 = np.zeros(8, dtype=float)
        z0[0] = math.log(mu_bar)

        def _obj(par: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = np.clip(Z @ par, -0.7, 13.0)
            mu = np.exp(eta)
            val = float(np.sum(w_dev * (mu - y_tr * eta))) + 0.5 * float(np.sum(pen * par * par))
            grad = Z.T @ (w_dev * (mu - y_tr)) + pen * par
            return val, grad

        res = minimize(_obj, z0, jac=True, method="L-BFGS-B", options={"maxiter": 30})
        b_sp = res.x[5:8]
        mu_hat = np.exp(np.clip(Z @ res.x, -0.7, 13.0))
        phi_est = float(np.clip(np.mean(((y_tr - mu_hat) ** 2) / np.maximum(mu_hat, 1.0)), 1.0, 25.0))
        W_f = mu_hat / phi_est
        H_mat = (Z.T * W_f[None, :]) @ Z + np.diag(pen * mu_bar / phi_est + 1e-3)
        try:
            cov_full = np.linalg.pinv(H_mat)
            cov_sp = cov_full[5:8, 5:8]
        except Exception:
            cov_sp = np.eye(3) * 0.05
        uids.append(uid)
        meta_rows.append([u["clim"]["winter_tmean_c"], u["clim"].get("t_iqr_c", 12.0), u.get("elderly_pct", 18.0)])
        sp_betas.append(b_sp)
        sp_covs.append(cov_sp)
        unit_knots[uid] = tuple(u["clim"].get("spline_knots", [0.0, 8.0, 16.0, 26.0]))
        unit_tavg[uid] = df_p.loc[tr_m, "tavg"].dropna().to_numpy(dtype=float)

    if len(uids) < 4:
        return {}
    blup_sp = _fit_multivariate_blup_meta(uids, np.asarray(meta_rows), np.vstack(sp_betas), sp_covs, nonneg_prior=False, max_shrink=0.80)
    out: Dict[str, Tuple[float, float]] = {}
    for i, uid in enumerate(uids):
        bi = blup_sp[uid]
        b_hat = bi["blup_prior_std"] + (np.eye(3) - bi["blup_shrink_mat"]) @ (sp_betas[i] - bi["blup_prior_std"])
        t_tr = unit_tavg[uid]
        if len(t_tr) < 20:
            continue
        t_lo, t_hi = float(np.percentile(t_tr, 50)), float(np.percentile(t_tr, 90))
        t_grid = np.linspace(t_lo, max(t_hi, t_lo + 1.0), 41)
        S_g = _natural_cubic_spline_3df(t_grid, unit_knots[uid])
        eta_g = S_g @ b_hat
        idx_min = int(np.argmin(eta_g))
        mmt_val = float(t_grid[idx_min])
        mmp_val = float(100.0 * np.mean(t_tr <= mmt_val))
        out[uid] = (round(mmt_val, 2), round(float(np.clip(mmp_val, 50.0, 90.0)), 1))
    return out


def _fit_unit_lognb2_dlnm(
    df_p: pd.DataFrame,
    lat: float,
    train_mask: np.ndarray,
    cfg: EngineConfig,
    ridge_lambda: float = 20.0,
    ar_alpha: float = 0.0,
    blup_shrink_mat: Optional[np.ndarray] = None,
    blup_prior_std: Optional[np.ndarray] = None,
    season_start_ts: Optional[pd.Timestamp] = None,
    lag_pub_periods: int = 3,
    use_bio_override: Optional[bool] = None,
    use_pathogen_override: Optional[bool] = None,
    use_blup_override: Optional[bool] = None,
    lag_pathogen: int = 2,
    zero_shot_bio_std: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit single-unit Joint Penalized Log-Link Poisson/NB2 DLNM with exact inverse-Hessian covariance."""
    dt = pd.DatetimeIndex(df_p["date"])
    n = len(df_p)
    y = df_p["deaths"].to_numpy(dtype=float)
    valid = ~np.isnan(y)
    not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
    tr_base = train_mask & valid & not_covid
    if int(tr_base.sum()) < 28:
        tr_base = train_mask & valid

    baseline, sw_all, is_cold, gamma_pre, clean_m = _fit_baseline_serfling(dt, y, lat, tr_base, cfg, season_start_ts, lag_pub_periods)
    use_bio = cfg.use_biophysical_qv2m_shock if use_bio_override is None else use_bio_override
    use_path = cfg.use_multisource_pathogens if use_pathogen_override is None else use_pathogen_override
    use_blup = cfg.use_multivariate_blup if use_blup_override is None else use_blup_override

    X, n_bio_cols, W, _ = _build_design_matrices(df_p, tr_base, use_bio, use_path, lag_pathogen=lag_pathogen)
    p = X.shape[1]
    X_tr = X[tr_base]
    col_sc = np.maximum(np.std(X_tr, axis=0), 1e-4)
    X_std = X / col_sc
    X_tr_std = X_std[tr_base]
    y_tr = y[tr_base]
    b_tr = baseline[tr_base]
    w_rec = sw_all[tr_base]
    b_mean_tr = max(float(np.mean(b_tr)), 1.0)

    if cfg.use_loglink_nb2:
        doy = dt.dayofyear.to_numpy(dtype=float)
        t_yr = (dt.year.to_numpy(dtype=float) - 2020.0) + doy / 365.25
        min_t = float(np.min(t_yr[tr_base])) if np.any(tr_base) else float(np.min(t_yr))
        max_t = float(np.max(t_yr[tr_base])) if np.any(tr_base) else float(np.max(t_yr))
        span_yr = max_t - min_t
        t_col = np.minimum(t_yr, max_t + 0.35) if (cfg.use_walkforward_preseason_anchor and span_yr >= 3.5) else (np.zeros(n, dtype=float) if cfg.use_walkforward_preseason_anchor else t_yr)
        w1 = 2.0 * np.pi * doy / 365.25
        w2 = 4.0 * np.pi * doy / 365.25
        H_all = np.column_stack([np.ones(n), t_col, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
        H_tr = H_all[tr_base]

        if zero_shot_bio_std is not None:
            theta_eff = np.zeros(p, dtype=float)
            theta_eff[:n_bio_cols] = np.maximum(0.0, zero_shot_bio_std[:n_bio_cols])
            b_cf_unanc = baseline / max(gamma_pre, 1e-4)
            cov_bio = np.eye(n_bio_cols) * 0.01
            epistemic_eta_var = np.full(n, 0.0005, dtype=float)
        else:
            lam_x = max(float(ridge_lambda) * 4.0, 24.0)
            pen_diag = np.concatenate([[0.0, 2.5, 0.15, 0.15, 0.15, 0.15], np.full(p, lam_x, dtype=float)])
            log_b_init = np.log(np.maximum(b_tr, 0.5))
            bh_init, *_ = np.linalg.lstsq(H_tr * np.sqrt(w_rec)[:, None], log_b_init * np.sqrt(w_rec), rcond=None)
            z0 = np.concatenate([bh_init, np.zeros(p, dtype=float)])
            bounds = [(None, None)] * 6 + [(0.0, 0.25)] * p

            Z_tr = np.hstack([H_tr, X_tr_std])
            w_dev = w_rec / max(b_mean_tr, 1.0)

            def _obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
                eta = np.clip(Z_tr @ params, -0.7, 13.0)
                mu = np.exp(eta)
                nll = float(np.sum(w_dev * (mu - y_tr * eta)))
                pen = 0.5 * float(np.sum(pen_diag * (params ** 2)))
                grad = Z_tr.T @ (w_dev * (mu - y_tr)) + pen_diag * params
                return nll + pen, grad

            res_opt = minimize(_obj_and_grad, z0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40, "ftol": 1e-6})
            bh_joint = res_opt.x[:6]
            theta_std = np.maximum(0.0, res_opt.x[6:])

            mu_tr_raw = np.exp(np.clip(Z_tr @ np.concatenate([bh_joint, theta_std]), -0.7, 13.0))
            num_jt = float(np.sum(w_rec * y_tr))
            den_jt = float(np.sum(w_rec * mu_tr_raw))
            al_jt = (num_jt / den_jt) if (den_jt > 1e-6 and num_jt > 0.0) else 1.0
            b_cf_unanc = np.exp(np.clip(H_all @ bh_joint, -0.7, 13.0)) * al_jt

            # Full p_c x p_c Stage-1 Fisher covariance matrix for Matrix mvmeta BLUP + epistemic variance
            mu_p0 = np.maximum(0.5, b_cf_unanc[tr_base] * np.exp(np.clip(X_tr_std @ theta_std, 0.0, 1.4)))
            phi0, _ = _estimate_nb2_params(y_tr, mu_p0, True)
            fish_eff = (mu_p0 / max(phi0, 1.0)) * w_rec
            X_b = X_tr_std[:, :n_bio_cols]
            info_bio = (X_b.T * fish_eff[None, :]) @ X_b + 0.5 * np.eye(n_bio_cols)
            cov_bio = np.linalg.pinv(info_bio)

            Z_all = np.hstack([H_all, X_std])
            info_joint = (Z_tr.T * fish_eff[None, :]) @ Z_tr + np.diag(pen_diag * (b_mean_tr / max(phi0, 1.0)) + 1e-3)
            cov_joint = np.linalg.pinv(info_joint)
            epistemic_eta_var = np.clip(np.einsum("ij,jk,ik->i", Z_all, cov_joint, Z_all), 0.0, 0.04)

            theta_eff = theta_std.copy()
            if use_blup and blup_shrink_mat is not None and blup_prior_std is not None and len(blup_prior_std) == n_bio_cols:
                prior_v = np.maximum(0.0, blup_prior_std[:n_bio_cols])
                theta_eff[:n_bio_cols] = np.maximum(0.0, prior_v + (np.eye(n_bio_cols) - blup_shrink_mat) @ (theta_std[:n_bio_cols] - prior_v))

        eta_bio = np.clip(X_std[:, :n_bio_cols] @ theta_eff[:n_bio_cols], 0.0, 1.2)
        eta_all_pos = np.clip(X_std @ theta_eff, 0.0, 1.4)
        eta_path = eta_all_pos - eta_bio

        mu_unanc_all = b_cf_unanc * np.exp(eta_all_pos)
        al_clean = float(np.sum(sw_all[clean_m] * y[clean_m]) / max(np.sum(sw_all[clean_m] * mu_unanc_all[clean_m]), 1e-6))
        b_cf_clean = b_cf_unanc * al_clean
        gamma_j = 1.0
        if cfg.use_walkforward_preseason_anchor and season_start_ts is not None:
            anchor_lo = season_start_ts - pd.Timedelta(days=240)
            anchor_hi = season_start_ts - pd.Timedelta(days=7 * lag_pub_periods)
            pre_m = clean_m & (~is_cold) & (dt >= anchor_lo) & (dt <= anchor_hi)
            n_pre = int(pre_m.sum())
            if n_pre >= 5:
                r_pj = float(np.median(y[pre_m] / np.maximum(b_cf_clean[pre_m] * np.exp(eta_all_pos[pre_m]), 1.0)))
                gamma_j = float(np.clip((n_pre * r_pj + 10.0) / (n_pre + 10.0), 0.80, 1.25))
        b_cf_al = b_cf_clean * gamma_j
        gamma_pre = gamma_j

        W_tr = W[tr_base]
        w_sc = np.maximum(np.std(W_tr, axis=0), 1e-4)
        W_std = W / w_sc
        if zero_shot_bio_std is not None:
            bw_std = np.zeros(W.shape[1], dtype=float)
            eta_harv = np.zeros(n, dtype=float)
        else:
            mu_pos_tr = b_cf_al[tr_base] * np.exp(eta_all_pos[tr_base])
            z_rem = (y_tr - mu_pos_tr) / np.maximum(mu_pos_tr, 0.5)
            sqw_h = np.sqrt(np.maximum(w_rec * (mu_pos_tr / b_mean_tr), 1e-4))
            lam_x_h = max(float(ridge_lambda) * 4.0, 24.0)
            bw_std, _ = nnls(
                np.vstack([W_std[tr_base] * sqw_h[:, None], math.sqrt(max(18.0, 3.0 * lam_x_h)) * np.eye(W.shape[1])]),
                np.concatenate([z_rem * sqw_h, np.zeros(W.shape[1])]),
            )
            eta_harv = np.clip(W_std @ bw_std, -0.35, 0.0)
        eta_dlnm = np.clip(eta_all_pos + eta_harv, -0.6, 1.4)
        pred_dlnm = np.maximum(0.5, b_cf_al * np.exp(eta_dlnm))

        xi_off = np.zeros(n, dtype=float)
        if ar_alpha > 0.0 and zero_shot_bio_std is None:
            raw_lres = np.where(valid & not_covid, np.log(np.maximum(y, 0.5) / np.maximum(pred_dlnm, 0.5)), np.nan)
            for t_i in range(lag_pub_periods + 1, n):
                lo = max(0, t_i - lag_pub_periods - 3)
                hi = t_i - lag_pub_periods
                win = raw_lres[lo : hi + 1]
                vv = win[np.isfinite(win)]
                if len(vv) >= 2:
                    wts = np.power(0.75, np.arange(len(vv) - 1, -1, -1))
                    xi_off[t_i] = float(np.clip(ar_alpha * float(np.dot(vv, wts) / wts.sum()), -0.35, 0.45))

        pred = np.maximum(0.5, b_cf_al * np.exp(np.clip(eta_dlnm + xi_off, -0.75, 1.55)))
        exc_cold_only = b_cf_al * (np.exp(eta_bio) - 1.0)
        exc_viral = b_cf_al * np.exp(eta_bio) * (np.exp(eta_path) - 1.0)
        relief_harv = b_cf_al * (np.exp(eta_all_pos + eta_harv) - np.exp(eta_all_pos))
        ar_off = pred - pred_dlnm
        coef_raw = theta_eff / col_sc
        bw_raw = bw_std / w_sc
        mode_log = True
    else:
        sw_fit = np.sqrt(w_rec)
        y_res = np.nan_to_num(y_tr - b_tr, nan=0.0)
        lam_add = max(ridge_lambda * 10.0, 50.0)
        c_std, _ = nnls(np.vstack([X_tr_std * sw_fit[:, None], math.sqrt(lam_add) * np.eye(p)]), np.concatenate([y_res * sw_fit, np.zeros(p)]))
        theta_eff = c_std / b_mean_tr
        coef_raw = c_std / col_sc
        exc_pos = X @ coef_raw
        exc_cold_only = X[:, :n_bio_cols] @ coef_raw[:n_bio_cols]
        exc_viral = exc_pos - exc_cold_only
        W_tr = W[tr_base]
        w_sc = np.maximum(np.std(W_tr, axis=0), 1e-4)
        bw_std, _ = nnls(np.vstack([(W_tr / w_sc) * sw_fit[:, None], math.sqrt(100.0) * np.eye(W.shape[1])]), np.concatenate([(y_res - exc_pos[tr_base]) * sw_fit, np.zeros(W.shape[1])]))
        bw_raw = bw_std / w_sc
        relief_harv = W @ bw_raw
        pred_dlnm = np.maximum(0.5, baseline + exc_pos + relief_harv)
        ar_off = np.zeros(n, dtype=float)
        pred = pred_dlnm
        cov_bio = np.eye(n_bio_cols)
        epistemic_eta_var = np.zeros(n, dtype=float)
        mode_log = False

    tr_var_m = (tr_base & is_cold) if (cfg.use_nb2_conformal_calibration and int((tr_base & is_cold).sum()) >= 12) else tr_base
    phi_base, alpha_base = _estimate_nb2_params(y[tr_var_m], baseline[tr_var_m], cfg.use_nb2_conformal_calibration)
    phi_mod, alpha_mod = _estimate_nb2_params(y[tr_var_m], pred[tr_var_m], cfg.use_nb2_conformal_calibration)
    sig_base = np.sqrt(np.maximum(phi_base * np.maximum(baseline, 1.0) + alpha_base * (np.maximum(baseline, 1.0) ** 2), baseline + 1e-3))
    sig_mod_nat = np.sqrt(np.maximum(phi_mod * np.maximum(pred, 1.0) + alpha_mod * (np.maximum(pred, 1.0) ** 2), pred + 1e-3))
    sig_mod = np.sqrt(
        np.maximum(
            phi_mod * np.maximum(pred, 1.0) + alpha_mod * (np.maximum(pred, 1.0) ** 2) + (pred ** 2) * epistemic_eta_var,
            pred + 1e-3,
        )
    )

    tr_cold = tr_base & is_cold
    rec_c = tr_cold & (dt >= (pd.Timestamp(dt[tr_cold].max()) - pd.Timedelta(days=365 * 4))) if np.any(tr_cold) else tr_cold
    m_pb = rec_c if int(rec_c.sum()) >= 8 else tr_cold
    p_base_tr = float(np.mean(((y[m_pb] - baseline[m_pb]) / np.maximum(baseline[m_pb], 1.0)) >= 0.15)) if int(m_pb.sum()) >= 4 else 0.03

    return {
        "mode_log": mode_log,
        "baseline": baseline,
        "pred_dlnm": pred_dlnm,
        "pred": pred,
        "exc_cold_only": exc_cold_only,
        "exc_viral": exc_viral,
        "relief_harv": relief_harv,
        "ar_off": ar_off,
        "sig_base": sig_base,
        "sig_mod": sig_mod,
        "sig_mod_nat": sig_mod_nat,
        "is_cold": is_cold,
        "tr_base": tr_base,
        "tr_cold": tr_cold,
        "phi_mod": phi_mod,
        "alpha_mod": alpha_mod,
        "p_base_tr": p_base_tr,
        "n_tr_cold": int(tr_cold.sum()),
        "theta_bio_std": theta_eff[:n_bio_cols],
        "cov_bio": cov_bio,
        "col_sc": col_sc,
        "coef_raw": coef_raw,
        "n_bio_cols": n_bio_cols,
        "bw_raw": bw_raw,
        "gamma_pre": gamma_pre,
    }


def _raw_nb2_exceedance_prob(baseline: np.ndarray, pred: np.ndarray, sig_mod: np.ndarray, thresh_rel: float = 0.15) -> np.ndarray:
    """Exact discrete NB2 survival probability P(Y >= ceil((1 + thresh_rel) * B))."""
    k_thr = np.floor((1.0 + thresh_rel) * np.maximum(baseline, 1.0)).astype(int)
    n_p, p_p = _nb2_params_from_mean_sd(pred, sig_mod)
    return np.clip(1.0 - nbinom.cdf(k_thr, n_p, p_p), 1e-6, 1.0 - 1e-6)


def _eb_nb2_exceedance_prob(
    baseline: np.ndarray,
    pred: np.ndarray,
    sig_mod_nat: np.ndarray,
    rho_eb: float,
    p_base_tr: float,
    n_tr_cold: int,
    use_eb: bool,
    thresh_rel: float = 0.15,
) -> np.ndarray:
    """Efron-Morris (1973, JASA) Empirical-Bayes posterior latent mean + exact discrete NB2 survival probability."""
    lam_eb = baseline + float(rho_eb) * (pred - baseline)
    p_raw = _raw_nb2_exceedance_prob(baseline, np.maximum(0.5, lam_eb), sig_mod_nat, thresh_rel=thresh_rel)
    if not use_eb:
        return np.clip(p_raw, 0.0, 1.0)
    eta = 0.8 / (max(n_tr_cold, 1) + 0.8)
    return np.clip((1.0 - eta) * p_raw + eta * p_base_tr, 0.0, 1.0)


def _fit_pooled_poisson_gbdt(
    units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    cfg: EngineConfig,
    lag_pathogen: int = 2,
) -> Optional[HistGradientBoostingRegressor]:
    """Competitor E: Pooled cross-regional Poisson-deviance HistGradientBoostingRegressor with early stopping."""
    X_rows, y_rows = [], []
    cutoff_ts = pd.Timestamp(train_cutoff)
    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
        tr_m = (dt < cutoff_ts) & (~np.isnan(y)) & not_covid
        if int(tr_m.sum()) < 36:
            continue
        base, _, _, _, _ = _fit_baseline_serfling(dt, y, u["lat"], tr_m, cfg, None, 3)
        X_u, _, _, _ = _build_design_matrices(df_p, tr_m, cfg.use_biophysical_qv2m_shock, cfg.use_multisource_pathogens, lag_pathogen=lag_pathogen)
        if X_u.shape[1] < 14:
            X_u = np.hstack([X_u, np.zeros((len(X_u), 14 - X_u.shape[1]), dtype=float)])
        else:
            X_u = X_u[:, :14]
        doy = dt.dayofyear.to_numpy(dtype=float)
        meta_cols = np.column_stack(
            [
                np.sin(2.0 * np.pi * doy / 365.25),
                np.cos(2.0 * np.pi * doy / 365.25),
                np.full(len(df_p), u["clim"]["winter_tmean_c"]),
                np.full(len(df_p), u["clim"].get("t_iqr_c", 12.0)),
                np.full(len(df_p), u.get("elderly_pct", 18.0)),
            ]
        )
        X_full = np.hstack([X_u, meta_cols])
        rr_y = np.clip(y[tr_m] / np.maximum(base[tr_m], 1.0), 0.25, 3.0)
        X_rows.append(X_full[tr_m])
        y_rows.append(rr_y)
    if not X_rows:
        return None
    X_all = np.vstack(X_rows)
    y_all = np.concatenate(y_rows)
    gbdt = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=120,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=5.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    gbdt.fit(X_all, y_all)
    return gbdt


def _evaluate_cohort(
    units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    inner_val_start: str,
    test_start: str,
    cohort_label: str,
    cfg: EngineConfig,
    lag_pub_periods: int = 3,
    lag_pathogen: int = 2,
) -> Dict[str, Any]:
    """Chronological Training -> Blocked Inner-CV -> Full-Covariance Matrix BLUP -> Blind Holdout + 6-Model Benchmark."""
    # Pass 1: First-stage fits strictly on < train_cutoff to build Matrix BLUP + Efron-Morris training shrinkage rho_eb
    p1_uids, p1_meta, p1_betas, p1_covs, tr_ev_ratios = [], [], [], [], []
    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        tr_m = dt < pd.Timestamp(train_cutoff)
        if int(tr_m.sum()) < 36:
            continue
        fit0 = _fit_unit_lognb2_dlnm(
            df_p, u["lat"], tr_m, cfg,
            ridge_lambda=20.0 if cfg.use_loglink_nb2 else 5.0,
            ar_alpha=0.0, use_blup_override=False,
            lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
        )
        p1_uids.append(uid)
        p1_meta.append([u["clim"]["winter_tmean_c"], u["clim"].get("t_iqr_c", 12.0), u.get("elderly_pct", 18.0)])
        p1_betas.append(fit0["theta_bio_std"])
        p1_covs.append(fit0["cov_bio"])
        tc0 = fit0["tr_cold"]
        if int(tc0.sum()) >= 8:
            y0 = df_p["deaths"].to_numpy(dtype=float)
            mb0 = float(np.mean((y0[tc0] - fit0["baseline"][tc0]) ** 2))
            mm0 = float(np.mean((y0[tc0] - fit0["pred"][tc0]) ** 2))
            pv0 = float(np.mean(y0[tc0]))
            if mb0 > 1.25 * pv0:
                tr_ev_ratios.append(float(np.clip((mb0 - mm0) / (mb0 - pv0), 0.0, 1.0)))

    rho_eb = (
        float(np.clip(math.sqrt(float(np.median(tr_ev_ratios))), 0.55, 0.78))
        if (cfg.use_nb2_conformal_calibration and tr_ev_ratios)
        else 0.72
    )

    blup_map = (
        _fit_multivariate_blup_meta(p1_uids, np.asarray(p1_meta), np.vstack(p1_betas), p1_covs)
        if (cfg.use_multivariate_blup and cfg.use_loglink_nb2 and len(p1_uids) >= 4)
        else {}
    )
    meta_diag = blup_map.get("_meta_diagnostics", {})

    # Pure-Temperature BLUP map (Forecaster.health analogue) + Pooled Poisson GBDT
    pt_blup_map: Dict[str, Any] = {}
    gbdt_pooled = None
    if cfg.run_competing_benchmarks:
        pt_uids, pt_meta, pt_betas, pt_covs = [], [], [], []
        cfg_pt = EngineConfig(True, True, False, True, True, True, False, False)
        for uid, u in sorted(units.items()):
            df_p = u["df"]
            dt = pd.DatetimeIndex(df_p["date"])
            tr_m = dt < pd.Timestamp(train_cutoff)
            if int(tr_m.sum()) < 36:
                continue
            f_pt0 = _fit_unit_lognb2_dlnm(
                df_p, u["lat"], tr_m, cfg_pt, ridge_lambda=20.0, ar_alpha=0.0,
                use_bio_override=False, use_pathogen_override=False, use_blup_override=False,
                lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
            )
            pt_uids.append(uid)
            pt_meta.append([u["clim"]["winter_tmean_c"], u["clim"].get("t_iqr_c", 12.0), u.get("elderly_pct", 18.0)])
            pt_betas.append(f_pt0["theta_bio_std"])
            pt_covs.append(f_pt0["cov_bio"])
        pt_blup_map = _fit_multivariate_blup_meta(pt_uids, np.asarray(pt_meta), np.vstack(pt_betas), pt_covs) if len(pt_uids) >= 4 else {}
        gbdt_pooled = _fit_pooled_poisson_gbdt(units, train_cutoff, cfg, lag_pathogen=lag_pathogen)

    lam_grid = [8.0, 20.0, 48.0] if cfg.use_loglink_nb2 else [2.5, 7.5, 22.0]
    ar_grid = [0.0, 0.25, 0.40]

    # Pass 1B: Inner-CV hyperparameter selection & conformal kappa
    unit_cv_state: Dict[str, Dict[str, Any]] = {}
    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        s_ids = _season_id_array(dt, u["lat"])
        valid = ~np.isnan(y)

        outer_tr0 = dt < pd.Timestamp(train_cutoff)
        outer_te = (dt >= pd.Timestamp(test_start)) & is_cold & valid
        if int(outer_tr0.sum()) < 36 or int(outer_te.sum()) < 8:
            continue

        b_info = blup_map.get(uid)
        b_mat = b_info["blup_shrink_mat"] if b_info else None
        b_pr = b_info["blup_prior_std"] if b_info else None

        in_va = (
            (dt >= pd.Timestamp(inner_val_start))
            & (dt < pd.Timestamp(train_cutoff))
            & is_cold & valid & (~((dt >= COVID_START) & (dt <= COVID_END)))
        )
        in_tr = dt < pd.Timestamp(inner_val_start)
        if int(in_va.sum()) < 5 and int((outer_tr0 & is_cold & valid).sum()) >= 16:
            va_seasons = sorted(set(int(s) for s in s_ids[outer_tr0 & is_cold & valid]))
            if len(va_seasons) >= 2:
                last_va_s = va_seasons[-1]
                in_va = outer_tr0 & (s_ids == last_va_s) & is_cold & valid
                in_tr = outer_tr0 & (s_ids < last_va_s)

        best_cfg = (lam_grid[1], 0.25)
        kappa_mod, kappa_base, in_skill_best = 1.05, 1.05, 0.0
        if int(in_tr.sum()) >= 28 and int(in_va.sum()) >= 5:
            best_sc = float("inf")
            best_in_fit = None
            in_s_start = pd.Timestamp(dt[in_va][0])
            for lam in lam_grid:
                for ar_a in ar_grid:
                    f_in = _fit_unit_lognb2_dlnm(
                        df_p, u["lat"], in_tr, cfg,
                        ridge_lambda=lam, ar_alpha=ar_a,
                        blup_shrink_mat=b_mat, blup_prior_std=b_pr,
                        season_start_ts=in_s_start, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
                    )
                    c_in = float(np.mean(crps_gaussian(y[in_va], f_in["pred"][in_va], f_in["sig_mod"][in_va])))
                    if c_in < best_sc:
                        best_sc = c_in
                        best_cfg = (lam, ar_a)
                        best_in_fit = f_in
            if best_in_fit is not None:
                rm_bi = float(np.sqrt(np.mean((y[in_va] - best_in_fit["baseline"][in_va]) ** 2)))
                rm_mi = float(np.sqrt(np.mean((y[in_va] - best_in_fit["pred"][in_va]) ** 2)))
                in_skill_best = 100.0 * (rm_bi - rm_mi) / max(rm_bi, 1e-6)
                if cfg.use_nb2_conformal_calibration:
                    z_m = np.abs(y[in_va] - best_in_fit["pred"][in_va]) / np.maximum(best_in_fit["sig_mod"][in_va], 1e-4)
                    z_b = np.abs(y[in_va] - best_in_fit["baseline"][in_va]) / np.maximum(best_in_fit["sig_base"][in_va], 1e-4)
                    n_oof = len(z_m)
                    q_lvl = min(0.99, math.ceil((n_oof + 1) * 0.95) / max(n_oof, 1)) if n_oof < 20 else 0.95
                    k_m_raw = float(np.quantile(z_m, q_lvl)) / 1.95996
                    k_b_raw = float(np.quantile(z_b, q_lvl)) / 1.95996
                    kappa_mod = float(np.clip((n_oof * k_m_raw + 6.0 * 1.00) / (n_oof + 6.0), 0.90, 2.35))
                    kappa_base = float(np.clip((n_oof * k_b_raw + 6.0 * 1.00) / (n_oof + 6.0), 0.90, 2.35))

        unit_cv_state[uid] = {
            "best_cfg": best_cfg,
            "kappa_mod": kappa_mod,
            "kappa_base": kappa_base,
            "in_skill_best": in_skill_best,
            "n_in_va": int(in_va.sum()),
        }

    # Pass 2: Blind Holdout Evaluation
    per_unit: Dict[str, Dict[str, Any]] = {}
    all_y_bin, all_prob, all_prob_s1, all_prob_pt, all_prob_gbdt, all_pit = [], [], [], [], [], []
    weekly_crps_artic_map: Dict[str, List[float]] = {}
    weekly_crps_pt_map: Dict[str, List[float]] = {}
    weekly_crps_gbdt_map: Dict[str, List[float]] = {}
    rep_examples: Dict[str, Dict[str, Any]] = {}
    fitted_models: Dict[str, Dict[str, Any]] = {}

    n_train_obs_total, n_inner_obs_total, n_test_obs_total = 0, 0, 0
    tr_rmse_artic, inner_rmse_artic, te_rmse_artic = [], [], []
    te_rmse_ar, te_crpss_ar = [], []
    te_rmse_ptblup, te_crpss_ptblup = [], []
    te_rmse_gbr, tr_rmse_gbr, te_crpss_gbr = [], [], []
    te_rmse_gbdt, tr_rmse_gbdt, te_crpss_gbdt = [], [], []
    expl_var_list, log_skill_list = [], []

    for uid, u in sorted(units.items()):
        if uid not in unit_cv_state:
            continue
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        s_ids = _season_id_array(dt, u["lat"])
        valid = ~np.isnan(y)

        outer_tr0 = dt < pd.Timestamp(train_cutoff)
        outer_te = (dt >= pd.Timestamp(test_start)) & is_cold & valid
        b_info = blup_map.get(uid)
        b_mat = b_info["blup_shrink_mat"] if b_info else None
        b_sw = b_info["blup_shrink_w"] if b_info else None
        b_pr = b_info["blup_prior_std"] if b_info else None
        mean_cnt = float(np.nanmean(y[outer_tr0]))

        cv_st = unit_cv_state[uid]
        lam_b, ar_b = cv_st["best_cfg"]
        kappa_mod, kappa_base = cv_st["kappa_mod"], cv_st["kappa_base"]

        n = len(df_p)
        base_out = np.zeros(n, dtype=float)
        pred_out = np.zeros(n, dtype=float)
        pred_unp_out = np.zeros(n, dtype=float)
        pred_s1_out = np.zeros(n, dtype=float)
        sig_base_out = np.ones(n, dtype=float)
        sig_mod_out = np.ones(n, dtype=float)
        sig_unp_out = np.ones(n, dtype=float)
        sig_s1_out = np.ones(n, dtype=float)
        prob_out = np.zeros(n, dtype=float)
        prob_s1_out = np.zeros(n, dtype=float)
        exc_cold_out = np.zeros(n, dtype=float)
        exc_viral_out = np.zeros(n, dtype=float)
        relief_out = np.zeros(n, dtype=float)
        ar_out = np.zeros(n, dtype=float)

        te_seasons = sorted(set(int(s) for s in s_ids[outer_te]))
        last_fit_eb = None

        if cfg.use_walkforward_preseason_anchor:
            for s_yr in te_seasons:
                s_start = _season_start_ts(s_yr, u["lat"])
                s_tr = dt < (s_start - pd.Timedelta(days=7 * lag_pub_periods))
                if int(s_tr.sum()) < 36:
                    s_tr = outer_tr0
                s_mask = (s_ids == s_yr) & (dt >= pd.Timestamp(test_start))
                if not np.any(s_mask):
                    continue
                f_eb = _fit_unit_lognb2_dlnm(
                    df_p, u["lat"], s_tr, cfg, ridge_lambda=lam_b, ar_alpha=ar_b,
                    blup_shrink_mat=b_mat, blup_prior_std=b_pr,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
                )
                f_unp = _fit_unit_lognb2_dlnm(
                    df_p, u["lat"], s_tr, cfg, ridge_lambda=lam_b, ar_alpha=ar_b,
                    use_blup_override=False, season_start_ts=s_start, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
                )
                f_s1 = _fit_unit_lognb2_dlnm(
                    df_p, u["lat"], s_tr, cfg, ridge_lambda=lam_b, ar_alpha=0.0,
                    blup_shrink_mat=b_mat, blup_prior_std=b_pr,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_periods,
                    use_pathogen_override=False, lag_pathogen=lag_pathogen,
                )
                last_fit_eb = f_eb
                p_eb = _eb_nb2_exceedance_prob(f_eb["baseline"], f_eb["pred"], f_eb["sig_mod_nat"], rho_eb, f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration)
                p_s1 = _eb_nb2_exceedance_prob(f_s1["baseline"], f_s1["pred"], f_s1["sig_mod_nat"], rho_eb, f_s1["p_base_tr"], f_s1["n_tr_cold"], cfg.use_nb2_conformal_calibration)

                base_out[s_mask], pred_out[s_mask] = f_eb["baseline"][s_mask], f_eb["pred"][s_mask]
                pred_unp_out[s_mask], pred_s1_out[s_mask] = f_unp["pred"][s_mask], f_s1["pred"][s_mask]
                sig_base_out[s_mask], sig_mod_out[s_mask] = (kappa_base * f_eb["sig_base"])[s_mask], (kappa_mod * f_eb["sig_mod"])[s_mask]
                sig_unp_out[s_mask], sig_s1_out[s_mask] = (kappa_mod * f_unp["sig_mod"])[s_mask], (kappa_mod * f_s1["sig_mod"])[s_mask]
                prob_out[s_mask], prob_s1_out[s_mask] = p_eb[s_mask], p_s1[s_mask]
                exc_cold_out[s_mask], exc_viral_out[s_mask] = f_eb["exc_cold_only"][s_mask], f_eb["exc_viral"][s_mask]
                relief_out[s_mask], ar_out[s_mask] = f_eb["relief_harv"][s_mask], f_eb["ar_off"][s_mask]
        else:
            f_eb = _fit_unit_lognb2_dlnm(df_p, u["lat"], outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=ar_b, blup_shrink_mat=b_mat, blup_prior_std=b_pr, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen)
            f_unp = _fit_unit_lognb2_dlnm(df_p, u["lat"], outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=ar_b, use_blup_override=False, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen)
            f_s1 = _fit_unit_lognb2_dlnm(df_p, u["lat"], outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=0.0, blup_shrink_mat=b_mat, blup_prior_std=b_pr, use_pathogen_override=False, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen)
            last_fit_eb = f_eb
            base_out, pred_out, pred_unp_out, pred_s1_out = f_eb["baseline"], f_eb["pred"], f_unp["pred"], f_s1["pred"]
            sig_base_out, sig_mod_out = kappa_base * f_eb["sig_base"], kappa_mod * f_eb["sig_mod"]
            sig_unp_out, sig_s1_out = kappa_mod * f_unp["sig_mod"], kappa_mod * f_s1["sig_mod"]
            prob_out = _eb_nb2_exceedance_prob(base_out, pred_out, f_eb["sig_mod_nat"], rho_eb, f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration)
            prob_s1_out = _eb_nb2_exceedance_prob(f_s1["baseline"], pred_s1_out, f_s1["sig_mod_nat"], rho_eb, f_s1["p_base_tr"], f_s1["n_tr_cold"], cfg.use_nb2_conformal_calibration)
            exc_cold_out, exc_viral_out, relief_out, ar_out = f_eb["exc_cold_only"], f_eb["exc_viral"], f_eb["relief_harv"], f_eb["ar_off"]

        f_tr_ref = _fit_unit_lognb2_dlnm(
            df_p, u["lat"], outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=ar_b,
            blup_shrink_mat=b_mat, blup_prior_std=b_pr, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
        )
        tr_c_m = f_tr_ref["tr_cold"]
        n_train_obs_total += int(f_tr_ref["tr_base"].sum())
        n_inner_obs_total += cv_st["n_in_va"]
        n_test_obs_total += int(outer_te.sum())
        if int(tr_c_m.sum()) >= 8:
            rt_b = float(np.sqrt(np.mean((y[tr_c_m] - f_tr_ref["baseline"][tr_c_m]) ** 2)))
            rt_m = float(np.sqrt(np.mean((y[tr_c_m] - f_tr_ref["pred"][tr_c_m]) ** 2)))
            tr_rmse_artic.append(100.0 * (rt_b - rt_m) / max(rt_b, 1e-6))
        inner_rmse_artic.append(cv_st["in_skill_best"])

        y_te, b_te, p_te, pu_te, ps1_te = y[outer_te], base_out[outer_te], pred_out[outer_te], pred_unp_out[outer_te], pred_s1_out[outer_te]
        mse_b, mse_p = float(np.mean((y_te - b_te) ** 2)), float(np.mean((y_te - p_te) ** 2))
        rmse_b, rmse_p = math.sqrt(mse_b), math.sqrt(mse_p)
        rmse_skill = 100.0 * (rmse_b - rmse_p) / max(rmse_b, 1e-6)
        rmse_skill_unp = 100.0 * (rmse_b - float(np.sqrt(np.mean((y_te - pu_te) ** 2)))) / max(rmse_b, 1e-6)
        rmse_skill_s1 = 100.0 * (rmse_b - float(np.sqrt(np.mean((y_te - ps1_te) ** 2)))) / max(rmse_b, 1e-6)
        te_rmse_artic.append(rmse_skill)

        poisson_var = float(np.mean(y_te))
        if mse_b > 1.25 * poisson_var:
            expl_var_list.append(float(np.clip(100.0 * (mse_b - mse_p) / (mse_b - poisson_var), -100.0, 100.0)))

        crps_vec_artic = crps_nb2(y_te, p_te, sig_mod_out[outer_te])
        crps_vec_base = crps_nb2(y_te, b_te, sig_base_out[outer_te])
        crpss_eb = float(100.0 * (1.0 - float(np.mean(crps_vec_artic)) / max(float(np.mean(crps_vec_base)), 1e-9)))
        crpss_unp = crpss_score(y_te, pu_te, sig_unp_out[outer_te], b_te, sig_base_out[outer_te], discrete_nb2=True)
        crpss_s1 = crpss_score(y_te, ps1_te, sig_s1_out[outer_te], b_te, sig_base_out[outer_te], discrete_nb2=True)
        ls_skill = nb2_log_score_skill(y_te, p_te, sig_mod_out[outer_te], b_te, sig_base_out[outer_te])
        log_skill_list.append(ls_skill)

        tks_te = df_p.loc[outer_te, "time_key"].astype(str).tolist()
        for tk_i, cv_a in zip(tks_te, crps_vec_artic / np.maximum(b_te, 1.0)):
            weekly_crps_artic_map.setdefault(tk_i, []).append(float(cv_a))

        crpss_pt_unit = None
        crpss_gbdt_unit = None
        if cfg.run_competing_benchmarks:
            # Competitor B: Causal State-Space / AR Only
            b_ar_ref = np.where(base_out > 0.0, base_out, f_tr_ref["baseline"])
            ar_only = np.zeros(n, dtype=float)
            raw_l = np.where(valid & (~((dt >= COVID_START) & (dt <= COVID_END))), np.log(np.maximum(y, 0.5) / np.maximum(b_ar_ref, 0.5)), np.nan)
            for t_i in range(lag_pub_periods + 1, n):
                wv = raw_l[max(0, t_i - lag_pub_periods - 3) : t_i - lag_pub_periods + 1]
                wv = wv[np.isfinite(wv)]
                if len(wv) >= 2:
                    ar_only[t_i] = 0.40 * float(np.mean(wv))
            pred_ar = np.maximum(0.5, b_ar_ref * np.exp(np.clip(ar_only, -0.5, 0.6)))
            rm_ar = float(np.sqrt(np.mean((y_te - pred_ar[outer_te]) ** 2)))
            te_rmse_ar.append(100.0 * (rmse_b - rm_ar) / max(rmse_b, 1e-6))
            phi_a, alp_a = _estimate_nb2_params(y[f_tr_ref["tr_base"]], f_tr_ref["baseline"][f_tr_ref["tr_base"]], True)
            sig_ar = kappa_base * np.sqrt(phi_a * pred_ar[outer_te] + alp_a * (pred_ar[outer_te] ** 2))
            te_crpss_ar.append(crpss_score(y_te, pred_ar[outer_te], sig_ar, b_te, sig_base_out[outer_te], discrete_nb2=True))

            # Competitor C: Forecaster.health-Style Pure-Temperature DLNM + Matrix BLUP
            pt_info = pt_blup_map.get(uid)
            cfg_pt = EngineConfig(True, True, False, True, True, True, False, False)
            pred_pt_all, sig_pt_all, prob_pt_all = np.zeros(n, dtype=float), np.ones(n, dtype=float), np.zeros(n, dtype=float)
            if cfg.use_walkforward_preseason_anchor:
                for s_yr in te_seasons:
                    s_start = _season_start_ts(s_yr, u["lat"])
                    s_tr = dt < (s_start - pd.Timedelta(days=7 * lag_pub_periods))
                    if int(s_tr.sum()) < 36:
                        s_tr = outer_tr0
                    s_mask = (s_ids == s_yr) & (dt >= pd.Timestamp(test_start))
                    if not np.any(s_mask):
                        continue
                    f_pt_s = _fit_unit_lognb2_dlnm(
                        df_p, u["lat"], s_tr, cfg_pt, ridge_lambda=20.0, ar_alpha=0.0,
                        blup_shrink_mat=pt_info["blup_shrink_mat"] if pt_info else None,
                        blup_prior_std=pt_info["blup_prior_std"] if pt_info else None,
                        season_start_ts=s_start, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
                    )
                    pred_pt_all[s_mask] = f_pt_s["pred"][s_mask]
                    sig_pt_all[s_mask] = (kappa_mod * f_pt_s["sig_mod"])[s_mask]
                    p_pt_s = _eb_nb2_exceedance_prob(f_pt_s["baseline"], f_pt_s["pred"], f_pt_s["sig_mod_nat"], rho_eb, f_pt_s["p_base_tr"], f_pt_s["n_tr_cold"], True)
                    prob_pt_all[s_mask] = p_pt_s[s_mask]
            rm_pt = float(np.sqrt(np.mean((y_te - pred_pt_all[outer_te]) ** 2)))
            te_rmse_ptblup.append(100.0 * (rmse_b - rm_pt) / max(rmse_b, 1e-6))
            crps_vec_pt = crps_nb2(y_te, pred_pt_all[outer_te], sig_pt_all[outer_te])
            crpss_pt_unit = float(100.0 * (1.0 - float(np.mean(crps_vec_pt)) / max(float(np.mean(crps_vec_base)), 1e-9)))
            te_crpss_ptblup.append(crpss_pt_unit)
            all_prob_pt.append(prob_pt_all[outer_te])
            for tk_i, cv_p in zip(tks_te, crps_vec_pt / np.maximum(b_te, 1.0)):
                weekly_crps_pt_map.setdefault(tk_i, []).append(float(cv_p))

            # Competitor D: Single-Unit Gradient-Boosted Trees ML (GBR-Local)
            X_ml, _, _, _ = _build_design_matrices(df_p, f_tr_ref["tr_base"], cfg.use_biophysical_qv2m_shock, cfg.use_multisource_pathogens, lag_pathogen=lag_pathogen)
            doy_a = dt.dayofyear.to_numpy(dtype=float)
            X_ml_loc = np.column_stack([X_ml, np.sin(2.0 * np.pi * doy_a / 365.25), np.cos(2.0 * np.pi * doy_a / 365.25)])
            tr_m_ml = f_tr_ref["tr_base"]
            y_lres_tr = np.log(np.maximum(y[tr_m_ml], 0.5) / np.maximum(f_tr_ref["baseline"][tr_m_ml], 0.5))
            gbr = GradientBoostingRegressor(n_estimators=45, max_depth=3, learning_rate=0.08, random_state=42)
            gbr.fit(X_ml_loc[tr_m_ml], y_lres_tr)
            pred_gbr_all = np.maximum(0.5, base_out * np.exp(np.clip(gbr.predict(X_ml_loc), -0.8, 1.4)))
            if int(tr_c_m.sum()) >= 8:
                pred_gbr_tr = np.maximum(0.5, f_tr_ref["baseline"][tr_c_m] * np.exp(np.clip(gbr.predict(X_ml_loc[tr_c_m]), -0.8, 1.4)))
                rt_b = float(np.sqrt(np.mean((y[tr_c_m] - f_tr_ref["baseline"][tr_c_m]) ** 2)))
                rt_g = float(np.sqrt(np.mean((y[tr_c_m] - pred_gbr_tr) ** 2)))
                tr_rmse_gbr.append(100.0 * (rt_b - rt_g) / max(rt_b, 1e-6))
            rm_g = float(np.sqrt(np.mean((y_te - pred_gbr_all[outer_te]) ** 2)))
            te_rmse_gbr.append(100.0 * (rmse_b - rm_g) / max(rmse_b, 1e-6))
            phi_g, alp_g = _estimate_nb2_params(y[tr_m_ml], f_tr_ref["baseline"][tr_m_ml] * np.exp(np.clip(gbr.predict(X_ml_loc[tr_m_ml]), -0.8, 1.4)), True)
            sig_g = kappa_mod * np.sqrt(phi_g * pred_gbr_all[outer_te] + alp_g * (pred_gbr_all[outer_te] ** 2))
            te_crpss_gbr.append(crpss_score(y_te, pred_gbr_all[outer_te], sig_g, b_te, sig_base_out[outer_te], discrete_nb2=True))

            # Competitor E: Pooled Cross-Regional Poisson-Deviance HistGradientBoosting (GBDT-Pooled)
            if gbdt_pooled is not None:
                X_pad = np.hstack([X_ml, np.zeros((len(X_ml), max(0, 14 - X_ml.shape[1])))])[:, :14]
                X_pool_u = np.column_stack(
                    [
                        X_pad,
                        np.sin(2.0 * np.pi * doy_a / 365.25),
                        np.cos(2.0 * np.pi * doy_a / 365.25),
                        np.full(n, u["clim"]["winter_tmean_c"]),
                        np.full(n, u["clim"].get("t_iqr_c", 12.0)),
                        np.full(n, u.get("elderly_pct", 18.0)),
                    ]
                )
                rr_hat = np.clip(gbdt_pooled.predict(X_pool_u), 0.5, 2.5)
                pred_gbdt_all = np.maximum(0.5, base_out * rr_hat)
                if int(tr_c_m.sum()) >= 8:
                    pred_gbdt_tr = np.maximum(0.5, f_tr_ref["baseline"][tr_c_m] * rr_hat[tr_c_m])
                    rt_b = float(np.sqrt(np.mean((y[tr_c_m] - f_tr_ref["baseline"][tr_c_m]) ** 2)))
                    rt_gp = float(np.sqrt(np.mean((y[tr_c_m] - pred_gbdt_tr) ** 2)))
                    tr_rmse_gbdt.append(100.0 * (rt_b - rt_gp) / max(rt_b, 1e-6))
                rm_gp = float(np.sqrt(np.mean((y_te - pred_gbdt_all[outer_te]) ** 2)))
                te_rmse_gbdt.append(100.0 * (rmse_b - rm_gp) / max(rmse_b, 1e-6))
                phi_gp, alp_gp = _estimate_nb2_params(y[tr_m_ml], f_tr_ref["baseline"][tr_m_ml] * rr_hat[tr_m_ml], True)
                sig_gp_raw = np.sqrt(phi_gp * pred_gbdt_all[outer_te] + alp_gp * (pred_gbdt_all[outer_te] ** 2))
                sig_gp = kappa_mod * sig_gp_raw
                crps_vec_gp = crps_nb2(y_te, pred_gbdt_all[outer_te], sig_gp)
                crpss_gbdt_unit = float(100.0 * (1.0 - float(np.mean(crps_vec_gp)) / max(float(np.mean(crps_vec_base)), 1e-9)))
                te_crpss_gbdt.append(crpss_gbdt_unit)
                all_prob_gbdt.append(_eb_nb2_exceedance_prob(b_te, pred_gbdt_all[outer_te], sig_gp_raw, rho_eb, f_tr_ref["p_base_tr"], f_tr_ref["n_tr_cold"], True))
                for tk_i, cv_gp in zip(tks_te, crps_vec_gp / np.maximum(b_te, 1.0)):
                    weekly_crps_gbdt_map.setdefault(tk_i, []).append(float(cv_gp))

        lo_te, hi_te, pit_te = nb2_intervals_and_pit(y_te, p_te, sig_mod_out[outer_te], seed=42 + len(per_unit))
        cov95 = 100.0 * float(np.mean((y_te >= lo_te) & (y_te <= hi_te)))

        yb = ((y_te - b_te) / np.maximum(b_te, 1.0) >= 0.15).astype(int)
        pr, pr_s1 = prob_out[outer_te], prob_s1_out[outer_te]
        bs, bss = brier_skill_score(yb, pr)
        auc_v = float(roc_auc_score(yb, pr)) if (yb.sum() >= 2 and yb.sum() <= len(yb) - 2) else None
        pr_v = float(average_precision_score(yb, pr)) if (yb.sum() >= 2 and yb.sum() <= len(yb) - 2) else None
        af_cold = 100.0 * float(np.sum(np.maximum(0.0, exc_cold_out[outer_te]))) / max(float(np.sum(y_te)), 1.0)

        all_y_bin.append(yb)
        all_prob.append(pr)
        all_prob_s1.append(pr_s1)
        all_pit.append(pit_te)

        if last_fit_eb is not None:
            fitted_models[uid] = {
                "coef_raw": last_fit_eb["coef_raw"],
                "n_bio_cols": last_fit_eb["n_bio_cols"],
                "bw_raw": last_fit_eb["bw_raw"],
                "phi_mod": last_fit_eb["phi_mod"],
                "alpha_mod": last_fit_eb["alpha_mod"],
                "kappa_mod": kappa_mod,
                "mean_winter_base": float(np.mean(b_te)),
                "p_base_tr": last_fit_eb["p_base_tr"],
                "n_tr_cold": last_fit_eb["n_tr_cold"],
                "clim": u["clim"],
                "lat": u["lat"],
                "elev_m": u.get("elev_m", 50.0),
                "mode_log": last_fit_eb["mode_log"],
                "blup_shrink_mat": b_mat,
                "blup_prior_std": b_pr,
                "chosen_lambda": lam_b,
                "chosen_ar_alpha": ar_b,
                "rho_eb": rho_eb,
            }

        per_unit[uid] = {
            "id": uid,
            "name": u["name"],
            "country": u.get("country", uid),
            "lat": u["lat"],
            "lon": u["lon"],
            "top_cities": u.get("top_cities", []),
            "zone": u["clim"]["zone"],
            "mmt_c": u["clim"]["mmt_c"],
            "mmp_pct": u["clim"].get("mmp_pct", 68.0),
            "winter_tmean_c": u["clim"]["winter_tmean_c"],
            "q35_gkg": u["clim"].get("q35_gkg", 5.0),
            "elderly_pct": u.get("elderly_pct", 18.0),
            "mean_period_deaths": round(mean_cnt, 1),
            "n_test_periods": int(outer_te.sum()),
            "latest_week": str(df_p.loc[valid, "time_key"].max()),
            "rmse_baseline": round(rmse_b, 3),
            "rmse_artic": round(rmse_p, 3),
            "rmse_skill_pct": round(rmse_skill, 2),
            "rmse_skill_unpooled_pct": round(rmse_skill_unp, 2),
            "rmse_skill_stage1_pct": round(rmse_skill_s1, 2),
            "crpss_pct": round(crpss_eb, 2),
            "crpss_unpooled_pct": round(crpss_unp, 2),
            "crpss_stage1_pct": round(crpss_s1, 2),
            "crpss_pure_temp_blup_pct": round(crpss_pt_unit, 2) if crpss_pt_unit is not None else None,
            "crpss_gbdt_pooled_pct": round(crpss_gbdt_unit, 2) if crpss_gbdt_unit is not None else None,
            "nb2_log_score_skill": round(ls_skill, 4),
            "roc_auc_15pct": round(auc_v, 3) if auc_v is not None else None,
            "pr_auc_15pct": round(pr_v, 3) if pr_v is not None else None,
            "brier_score": round(bs, 4),
            "bss": round(bss, 3),
            "qp_95_coverage_pct": round(cov95, 1),
            "cold_af_pct": round(af_cold, 2),
            "kappa_conformal": round(kappa_mod, 3),
            "chosen_lambda": lam_b,
            "chosen_ar_alpha": ar_b,
            "mean_blup_shrink": round(float(np.mean(b_sw)), 3) if b_sw is not None else 0.0,
        }

        if uid in ("US-NY", "US-CA", "CA-ON", "CA-QC", "ES30", "SE11", "AUS", "CHL", "USA", "GBR", "DEU"):
            vis_start = pd.Timestamp(test_start) - pd.Timedelta(days=390)
            sub_m = (dt >= vis_start) & valid
            if int(sub_m.sum()) >= 16:
                b_vis = np.where(base_out > 0.0, base_out, f_tr_ref["baseline"])
                p_vis = np.where(base_out > 0.0, pred_out, f_tr_ref["pred"])
                s_vis = np.where(base_out > 0.0, sig_mod_out, kappa_mod * f_tr_ref["sig_mod"])
                lo_v, hi_v, _ = nb2_intervals_and_pit(y[sub_m], p_vis[sub_m], s_vis[sub_m], seed=99)
                ec_vis = np.where(base_out > 0.0, exc_cold_out, f_tr_ref["exc_cold_only"])
                ev_vis = np.where(base_out > 0.0, exc_viral_out, f_tr_ref["exc_viral"])
                rep_examples[uid] = {
                    "name": u["name"],
                    "zone": u["clim"]["zone"],
                    "test_start": test_start,
                    "dates": [str(d.date()) for d in dt[sub_m]],
                    "obs": [round(float(v), 1) for v in y[sub_m]],
                    "base": [round(float(v), 1) for v in b_vis[sub_m]],
                    "pred": [round(float(v), 1) for v in p_vis[sub_m]],
                    "lo": [round(float(max(0.0, v)), 1) for v in lo_v],
                    "hi": [round(float(v), 1) for v in hi_v],
                    "exc_cold": [round(float(v), 1) for v in ec_vis[sub_m]],
                    "exc_viral": [round(float(v), 1) for v in ev_vis[sub_m]],
                    "tavg": [round(float(v), 1) for v in df_p["tavg"].to_numpy()[sub_m]],
                    "mmt_c": u["clim"]["mmt_c"],
                }

    vals = list(per_unit.values())
    if not vals:
        return {"cohort": cohort_label, "n_units": 0, "summary": {}, "per_unit": {}, "rep_examples": {}, "_fitted_models": {}}

    yb_all = np.concatenate(all_y_bin)
    pr_all = np.concatenate(all_prob)
    pr_s1_all = np.concatenate(all_prob_s1)
    pr_pt_all = np.concatenate(all_prob_pt) if all_prob_pt else None
    pr_gbdt_all = np.concatenate(all_prob_gbdt) if all_prob_gbdt else None
    pit_all = np.concatenate(all_pit)
    bs_pool, bss_pool = brier_skill_score(yb_all, pr_all)
    bs_s1, bss_s1 = brier_skill_score(yb_all, pr_s1_all)
    pooled_auc = float(roc_auc_score(yb_all, pr_all)) if yb_all.sum() >= 5 else None
    pooled_pr = float(average_precision_score(yb_all, pr_all)) if yb_all.sum() >= 5 else None
    pooled_auc_s1 = float(roc_auc_score(yb_all, pr_s1_all)) if yb_all.sum() >= 5 else None

    crpss_arr = np.array([v["crpss_pct"] for v in vals])
    rmse_arr = np.array([v["rmse_skill_pct"] for v in vals])
    unp_arr = np.array([v["crpss_unpooled_pct"] for v in vals])
    s1_arr = np.array([v["crpss_stage1_pct"] for v in vals])
    cov_arr = np.array([v["qp_95_coverage_pct"] for v in vals])
    af_arr = np.array([v["cold_af_pct"] for v in vals])

    boot_crpss = _bootstrap_paired_ci_p(crpss_arr, n_boot=10000, seed=42)
    boot_delta_pt, boot_delta_gbdt = {}, {}
    dmw_pt, dmw_gbdt = (0.0, 1.0), (0.0, 1.0)
    if cfg.run_competing_benchmarks and te_crpss_ptblup:
        boot_delta_pt = _bootstrap_paired_ci_p(crpss_arr - np.asarray(te_crpss_ptblup, dtype=float), n_boot=10000, seed=43)
        common_wks = sorted(set(weekly_crps_artic_map.keys()) & set(weekly_crps_pt_map.keys()))
        if len(common_wks) >= 10:
            la = np.array([np.mean(weekly_crps_artic_map[w]) for w in common_wks])
            lb = np.array([np.mean(weekly_crps_pt_map[w]) for w in common_wks])
            dmw_pt = _diebold_mariano_hac_p(la, lb, lag=4)
    if cfg.run_competing_benchmarks and te_crpss_gbdt:
        boot_delta_gbdt = _bootstrap_paired_ci_p(crpss_arr - np.asarray(te_crpss_gbdt, dtype=float), n_boot=10000, seed=44)
        common_wks = sorted(set(weekly_crps_artic_map.keys()) & set(weekly_crps_gbdt_map.keys()))
        if len(common_wks) >= 10:
            la = np.array([np.mean(weekly_crps_artic_map[w]) for w in common_wks])
            lg = np.array([np.mean(weekly_crps_gbdt_map[w]) for w in common_wks])
            dmw_gbdt = _diebold_mariano_hac_p(la, lg, lag=4)

    dca_rows = []
    n_tot = max(len(yb_all), 1)
    prev = float(np.mean(yb_all))
    for pt in np.linspace(0.05, 0.45, 9):
        odds = pt / (1.0 - pt)
        nb_full = float(np.sum((pr_all >= pt) & (yb_all == 1))) / n_tot - (float(np.sum((pr_all >= pt) & (yb_all == 0))) / n_tot) * odds
        nb_s1 = float(np.sum((pr_s1_all >= pt) & (yb_all == 1))) / n_tot - (float(np.sum((pr_s1_all >= pt) & (yb_all == 0))) / n_tot) * odds
        nb_pt = (float(np.sum((pr_pt_all >= pt) & (yb_all == 1))) / n_tot - (float(np.sum((pr_pt_all >= pt) & (yb_all == 0))) / n_tot) * odds) if pr_pt_all is not None else None
        nb_gp = (float(np.sum((pr_gbdt_all >= pt) & (yb_all == 1))) / n_tot - (float(np.sum((pr_gbdt_all >= pt) & (yb_all == 0))) / n_tot) * odds) if pr_gbdt_all is not None else None
        nb_all = prev - (1.0 - prev) * odds
        dca_rows.append(
            {
                "pt": round(float(pt), 2),
                "nb_artic": round(nb_full, 4),
                "nb_stage1": round(nb_s1, 4),
                "nb_pure_temp": round(nb_pt, 4) if nb_pt is not None else None,
                "nb_gbdt_pooled": round(nb_gp, 4) if nb_gp is not None else None,
                "nb_all": round(nb_all, 4),
            }
        )

    cal_bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(edges[:-1], edges[1:]):
        m = (pr_all >= b0) & (pr_all < (b1 + (1e-6 if b1 >= 0.999 else 0.0)))
        if int(m.sum()) >= 5:
            cal_bins.append({"p_mean": round(float(np.mean(pr_all[m])), 4), "y_rate": round(float(np.mean(yb_all[m])), 4), "n": int(m.sum())})

    by_zone: Dict[str, Dict[str, Any]] = {}
    for z in sorted({v["zone"] for v in vals}):
        zv = [v for v in vals if v["zone"] == z]
        by_zone[z] = {
            "n_units": len(zv),
            "pct_positive_crpss": round(100.0 * sum(1 for x in zv if x["crpss_pct"] > 0) / len(zv), 1),
            "median_crpss_pct": round(float(np.median([x["crpss_pct"] for x in zv])), 2),
            "mean_crpss_pct": round(float(np.mean([x["crpss_pct"] for x in zv])), 2),
            "median_rmse_skill_pct": round(float(np.median([x["rmse_skill_pct"] for x in zv])), 2),
            "mean_mmt_c": round(float(np.mean([x["mmt_c"] for x in zv])), 1),
            "mean_mmp_pct": round(float(np.mean([x["mmp_pct"] for x in zv])), 1),
            "mean_cold_af_pct": round(float(np.mean([x["cold_af_pct"] for x in zv])), 2),
        }

    benchmarks = {}
    if cfg.run_competing_benchmarks:
        benchmarks = {
            "euromomo_serfling_rmse_skill_pct": 0.0,
            "causal_ar_only_rmse_skill_pct": round(float(np.mean(te_rmse_ar)), 2) if te_rmse_ar else 0.0,
            "causal_ar_only_crpss_pct": round(float(np.mean(te_crpss_ar)), 2) if te_crpss_ar else 0.0,
            "pure_temp_dlnm_blup_rmse_skill_pct": round(float(np.mean(te_rmse_ptblup)), 2) if te_rmse_ptblup else 0.0,
            "pure_temp_dlnm_blup_crpss_pct": round(float(np.mean(te_crpss_ptblup)), 2) if te_crpss_ptblup else 0.0,
            "gradient_boosted_ml_train_rmse_skill_pct": round(float(np.mean(tr_rmse_gbr)), 2) if tr_rmse_gbr else 0.0,
            "gradient_boosted_ml_test_rmse_skill_pct": round(float(np.mean(te_rmse_gbr)), 2) if te_rmse_gbr else 0.0,
            "gradient_boosted_ml_test_crpss_pct": round(float(np.mean(te_crpss_gbr)), 2) if te_crpss_gbr else 0.0,
            "gbdt_pooled_train_rmse_skill_pct": round(float(np.mean(tr_rmse_gbdt)), 2) if tr_rmse_gbdt else 0.0,
            "gbdt_pooled_test_rmse_skill_pct": round(float(np.mean(te_rmse_gbdt)), 2) if te_rmse_gbdt else 0.0,
            "gbdt_pooled_test_crpss_pct": round(float(np.mean(te_crpss_gbdt)), 2) if te_crpss_gbdt else 0.0,
            "artic_train_rmse_skill_pct": round(float(np.mean(tr_rmse_artic)), 2) if tr_rmse_artic else 0.0,
            "artic_inner_cv_rmse_skill_pct": round(float(np.mean(inner_rmse_artic)), 2) if inner_rmse_artic else 0.0,
            "artic_test_rmse_skill_pct": round(float(np.mean(te_rmse_artic)), 2) if te_rmse_artic else 0.0,
            "artic_test_crpss_pct": round(float(np.mean(crpss_arr)), 2),
            "artic_vs_pure_temp_blup_delta_crpss": {**boot_delta_pt, "dmw_hac_z": dmw_pt[0], "dmw_hac_p": dmw_pt[1]},
            "artic_vs_gbdt_pooled_delta_crpss": {**boot_delta_gbdt, "dmw_hac_z": dmw_gbdt[0], "dmw_hac_p": dmw_gbdt[1]},
        }

    return {
        "cohort": cohort_label,
        "resolution": "weekly",
        "n_units": len(vals),
        "n_countries": len({v["country"] for v in vals}),
        "partition": {
            "train_cutoff": train_cutoff,
            "inner_val_start": inner_val_start,
            "test_start": test_start,
            "n_train_unit_periods": n_train_obs_total,
            "n_inner_cv_unit_periods": n_inner_obs_total,
            "n_blind_test_cold_unit_periods": n_test_obs_total,
        },
        "summary": {
            "n_positive_crpss": int(np.sum(crpss_arr > 0)),
            "pct_positive_crpss": round(100.0 * float(np.mean(crpss_arr > 0)), 1),
            "n_positive_rmse": int(np.sum(rmse_arr > 0)),
            "pct_positive_rmse": round(100.0 * float(np.mean(rmse_arr > 0)), 1),
            "mean_crpss_pct": round(float(np.mean(crpss_arr)), 2),
            "crpss_boot_ci95": boot_crpss["ci95"],
            "crpss_boot_p_value": boot_crpss["p_value"],
            "crpss_wilcoxon_p_value": boot_crpss["wilcoxon_p"],
            "median_crpss_pct": round(float(np.median(crpss_arr)), 2),
            "iqr_crpss_pct": [round(float(np.percentile(crpss_arr, 25)), 2), round(float(np.percentile(crpss_arr, 75)), 2)],
            "mean_nb2_log_score_skill": round(float(np.mean(log_skill_list)), 4) if log_skill_list else 0.0,
            "mean_crpss_unpooled_pct": round(float(np.mean(unp_arr)), 2),
            "mean_crpss_stage1_pct": round(float(np.mean(s1_arr)), 2),
            "mean_rmse_skill_pct": round(float(np.mean(rmse_arr)), 2),
            "median_rmse_skill_pct": round(float(np.median(rmse_arr)), 2),
            "explainable_non_poisson_var_pct": round(float(np.median(expl_var_list)), 1) if expl_var_list else None,
            "n_overdispersed_units": len(expl_var_list),
            "pooled_roc_auc_15pct": round(pooled_auc, 3) if pooled_auc is not None else None,
            "pooled_pr_auc_15pct": round(pooled_pr, 3) if pooled_pr is not None else None,
            "pooled_roc_auc_stage1": round(pooled_auc_s1, 3) if pooled_auc_s1 is not None else None,
            "pooled_brier": round(bs_pool, 4),
            "pooled_bss": round(bss_pool, 3),
            "pooled_bss_stage1": round(bss_s1, 3),
            "eb_tail_rho": round(rho_eb, 3),
            "blup_meta_diagnostics": {k: v for k, v in meta_diag.items() if k not in ("gamma", "mu_m", "sd_m")},
            "mean_qp_95_coverage_pct": round(float(np.mean(cov_arr)), 1),
            "mean_cold_af_pct": round(float(np.mean(af_arr)), 2),
            "pit_hist_10bins": [int(x) for x in np.histogram(pit_all, bins=np.linspace(0.0, 1.0, 11))[0]],
            "dca_curve": dca_rows,
            "reliability_bins": cal_bins,
        },
        "competing_benchmarks": benchmarks,
        "by_bioclimatic_zone": by_zone,
        "per_unit": per_unit,
        "rep_examples": rep_examples,
        "_fitted_models": fitted_models,
    }


def _compute_dlnm_rr_curves_by_zone(
    units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Compute full conditional biophysical cumulative 0-26d Log-NB2 DLNM RR(T) curves (including conditional Tmin, QV2M & shock)."""
    regime_buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]] = {
        "Boreal / Nordic": [],
        "Temperate Continental": [],
        "Temperate Oceanic": [],
        "Mediterranean & Southern Hemisphere": [],
    }
    for uid, fm in fitted_models.items():
        u = units.get(uid)
        if not u:
            continue
        lat = float(fm["lat"])
        zone = fm["clim"]["zone"]
        if zone == "Boreal / Nordic":
            reg = "Boreal / Nordic"
        elif zone == "Temperate Continental":
            reg = "Temperate Continental"
        elif zone == "Temperate Oceanic":
            reg = "Temperate Oceanic"
        elif zone == "Mediterranean / Warm Temperate" or lat <= -15.0:
            reg = "Mediterranean & Southern Hemisphere"
        else:
            continue

        df_u = u["df"]
        tavg_hist = df_u["tavg"].dropna().to_numpy(dtype=float)
        if len(tavg_hist) < 52:
            continue
        mmt = float(fm["clim"]["mmt_c"])
        p25 = float(fm["clim"]["p25_tmin_c"])
        p08 = float(fm["clim"]["p08_tmin_c"])
        q35 = float(fm["clim"].get("q35_gkg", 5.0))
        win_t = float(fm["clim"]["winter_tmean_c"])
        coef = np.asarray(fm["coef_raw"], dtype=float)
        bw = np.asarray(fm["bw_raw"], dtype=float)

        c_cm = float(np.sum(coef[0:3]))
        c_mod = float(np.sum(coef[3:5]))
        c_sev = float(np.sum(coef[5:7]))
        c_shk = float(np.sum(coef[7:9])) if len(coef) >= 9 else 0.0
        c_dry = float(coef[9]) if len(coef) >= 10 else 0.0
        c_warm = float(np.sum(bw[0:2])) if len(bw) >= 2 else 0.0

        # Empirical conditional Tmin(T) and QV2M(T) linear slopes for biophysical coherence
        valid_q = df_u[["tavg", "tmin", "qv2m"]].dropna()
        if len(valid_q) >= 30:
            s_tn, i_tn = np.polyfit(valid_q["tavg"], valid_q["tmin"], 1)
            s_qv, i_qv = np.polyfit(valid_q["tavg"], valid_q["qv2m"], 1)
        else:
            s_tn, i_tn = 1.0, -4.0
            s_qv, i_qv = 0.30, 2.5

        t_grid = np.linspace(float(np.percentile(tavg_hist, 1)), float(np.percentile(tavg_hist, 95)), 40)
        tmin_est = s_tn * t_grid + i_tn
        qv_est = np.maximum(0.5, s_qv * t_grid + i_qv)
        shk_est = np.maximum(0.0, 0.35 * (win_t - t_grid))
        eta = (
            c_cm * np.maximum(0.0, mmt - t_grid)
            + c_mod * np.maximum(0.0, p25 - tmin_est)
            + c_sev * np.maximum(0.0, p08 - tmin_est)
            + c_shk * shk_est
            + c_dry * np.maximum(0.0, q35 - qv_est) * (t_grid < mmt)
            - c_warm * np.maximum(0.0, t_grid - win_t)
        )
        # Re-center cleanly at RR(MMT) = 1.0
        idx_mmt = int(np.argmin(np.abs(t_grid - mmt)))
        eta = eta - eta[idx_mmt]
        rr_curve = np.clip(np.exp(np.clip(eta, -1.5, 1.5)), 0.85, 2.2)
        regime_buckets[reg].append((t_grid, rr_curve, mmt, tavg_hist))

    out: Dict[str, Dict[str, Any]] = {}
    for reg, items in regime_buckets.items():
        if not items:
            continue
        t_all_hist = np.concatenate([x[3] for x in items])
        mmt_med = float(np.median([x[2] for x in items]))
        p01 = float(np.percentile(t_all_hist, 1))
        p95 = float(np.percentile(t_all_hist, 95))
        grid = np.linspace(p01, min(p95, mmt_med + 6.0), 24)
        rr_mat = np.array([np.interp(grid, x[0], x[1], left=np.nan, right=np.nan) for x in items])
        tx, rrm, rlo, rhi, cnts = [], [], [], [], []
        bw_h = (grid[-1] - grid[0]) / max(len(grid) - 1, 1)
        for j, tg in enumerate(grid):
            col = rr_mat[:, j]
            col = col[~np.isnan(col)]
            if len(col) >= 2:
                mu = float(np.mean(col))
                se = float(np.std(col, ddof=1) / math.sqrt(len(col))) if len(col) > 1 else 0.01
                tx.append(round(float(tg), 2))
                rrm.append(round(mu, 4))
                rlo.append(round(max(0.85, mu - 1.96 * se), 4))
                rhi.append(round(min(2.2, mu + 1.96 * se), 4))
                cnts.append(int(np.sum((t_all_hist >= tg - 0.5 * bw_h) & (t_all_hist < tg + 0.5 * bw_h))))
        out[reg] = {
            "n_regions": len(items),
            "mmt_median_c": round(mmt_med, 1),
            "p05_c": round(float(np.percentile(t_all_hist, 5)), 1),
            "temp_c": tx,
            "rr_mean": rrm,
            "rr_lo": rlo,
            "rr_hi": rhi,
            "counts": cnts,
        }
    return out


def run_zero_shot_loco_transfer(
    sov_units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    test_start: str,
) -> Dict[str, Any]:
    """Zero-Shot Leave-One-Country-Out (LOCO) spatial transferability via Stage-2 Matrix mvmeta BLUP."""
    cfg_s1 = EngineConfig(True, True, True, True, True, True, False, False)
    uids, meta_rows, betas, covs = [], [], [], []
    for uid, u in sorted(sov_units.items()):
        dt = pd.DatetimeIndex(u["df"]["date"])
        tr_m = dt < pd.Timestamp(train_cutoff)
        if int(tr_m.sum()) < 36:
            continue
        f0 = _fit_unit_lognb2_dlnm(u["df"], u["lat"], tr_m, cfg_s1, ridge_lambda=20.0, ar_alpha=0.0, use_blup_override=False, use_pathogen_override=False)
        uids.append(uid)
        meta_rows.append([u["clim"]["winter_tmean_c"], u["clim"].get("t_iqr_c", 12.0), u.get("elderly_pct", 18.0)])
        betas.append(f0["theta_bio_std"])
        covs.append(f0["cov_bio"])

    if len(uids) < 6:
        return {"n_countries": 0, "per_country": {}}

    M_all = np.asarray(meta_rows, dtype=float)
    B_all = np.vstack(betas)
    per_country: Dict[str, Dict[str, Any]] = {}
    crpss_vals, rmse_vals, cov_vals = [], [], []
    for i, target_uid in enumerate(uids):
        keep = [j for j in range(len(uids)) if j != i]
        sub_uids = [uids[j] for j in keep]
        blup_loo = _fit_multivariate_blup_meta(sub_uids, M_all[keep], B_all[keep], [covs[j] for j in keep])
        diag = blup_loo.get("_meta_diagnostics", {})
        gamma = np.asarray(diag["gamma"], dtype=float)
        mu_m = np.asarray(diag["mu_m"], dtype=float)
        sd_m = np.asarray(diag["sd_m"], dtype=float)
        m_target = np.concatenate([[1.0], (M_all[i] - mu_m) / sd_m])
        theta_zs = np.maximum(0.0, m_target @ gamma)

        u = sov_units[target_uid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        valid = ~np.isnan(y)
        te_m = (dt >= pd.Timestamp(test_start)) & is_cold & valid
        tr_m = dt < pd.Timestamp(train_cutoff)
        if int(te_m.sum()) < 8:
            continue
        f_zs = _fit_unit_lognb2_dlnm(
            df_p, u["lat"], tr_m, cfg_s1, ridge_lambda=20.0, ar_alpha=0.0,
            use_pathogen_override=False, zero_shot_bio_std=theta_zs,
        )
        y_te, b_te, p_te = y[te_m], f_zs["baseline"][te_m], f_zs["pred"][te_m]
        sb_te, sm_te = 1.05 * f_zs["sig_base"][te_m], 1.05 * f_zs["sig_mod"][te_m]
        c_zs = crpss_score(y_te, p_te, sm_te, b_te, sb_te, discrete_nb2=True)
        rm_b = float(np.sqrt(np.mean((y_te - b_te) ** 2)))
        rm_p = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
        r_zs = 100.0 * (rm_b - rm_p) / max(rm_b, 1e-6)
        lo_z, hi_z, _ = nb2_intervals_and_pit(y_te, p_te, sm_te, seed=77 + i)
        cov_z = 100.0 * float(np.mean((y_te >= lo_z) & (y_te <= hi_z)))
        crpss_vals.append(c_zs)
        rmse_vals.append(r_zs)
        cov_vals.append(cov_z)
        per_country[target_uid] = {
            "zone": u["clim"]["zone"],
            "loco_crpss_pct": round(c_zs, 2),
            "loco_rmse_skill_pct": round(r_zs, 2),
            "loco_cov95_pct": round(cov_z, 1),
        }

    boot = _bootstrap_paired_ci_p(np.asarray(crpss_vals), n_boot=10000, seed=55)
    return {
        "n_countries": len(crpss_vals),
        "pct_positive_crpss": round(100.0 * float(np.mean(np.asarray(crpss_vals) > 0)), 1) if crpss_vals else 0.0,
        "mean_crpss_pct": round(float(np.mean(crpss_vals)), 2) if crpss_vals else 0.0,
        "crpss_boot_ci95": boot["ci95"],
        "crpss_boot_p_value": boot["p_value"],
        "crpss_wilcoxon_p_value": boot["wilcoxon_p"],
        "median_crpss_pct": round(float(np.median(crpss_vals)), 2) if crpss_vals else 0.0,
        "mean_rmse_skill_pct": round(float(np.mean(rmse_vals)), 2) if rmse_vals else 0.0,
        "mean_cov95_pct": round(float(np.mean(cov_vals)), 1) if cov_vals else 0.0,
        "per_country": per_country,
    }


def run_noaa_gfsmex_archived_nwp_verification(
    na_units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
    gfsmex_df: pd.DataFrame,
    test_start: str,
) -> Dict[str, Any]:
    """Evaluate ARTIC using 100% REAL archived operational NOAA NCEP GFS-MEX 00 UTC forecasts at D+1, D+3, D+5, and D+7."""
    if gfsmex_df.empty:
        return {"source": "NOAA NCEP GFS-MEX (IEM MOS Archive)", "n_units": 0, "horizons": {}}
    cfg = EngineConfig()
    out_h: Dict[str, Dict[str, Any]] = {}

    # Aggregate archived GFS-MEX daily forecasts to ISO weeks per unit & lead_d
    g_df = gfsmex_df.copy()
    g_dt = pd.to_datetime(g_df["date"])
    iso = g_dt.dt.isocalendar()
    g_df["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]
    wk_nwp = g_df.groupby(["unit_id", "lead_d", "time_key"], as_index=False).agg(
        tavg_nwp=("tavg", "mean"),
        tmin_nwp=("tmin", "mean"),
        qv2m_nwp=("qv2m", "mean"),
    )

    for lead_d in (1, 3, 5, 7):
        crpss_l, rmse_l, cov_l, t_mae_l = [], [], [], []
        yb_l, pr_l = [], []
        sub_l = wk_nwp[wk_nwp["lead_d"] == lead_d]
        for uid, grp in sub_l.groupby("unit_id"):
            u = na_units.get(str(uid))
            fm = fitted_models.get(str(uid))
            if not u or not fm:
                continue
            df_p = u["df"].copy()
            merged = df_p.merge(grp[["time_key", "tavg_nwp", "tmin_nwp", "qv2m_nwp"]], on="time_key", how="left")
            dt = pd.DatetimeIndex(merged["date"])
            y = merged["deaths"].to_numpy(dtype=float)
            is_cold = _cold_season_mask(dt, u["lat"])
            valid = (~np.isnan(y)) & merged["tavg_nwp"].notna().to_numpy()
            te_m = (dt >= pd.Timestamp(test_start)) & is_cold & valid
            tr_m = dt < pd.Timestamp(test_start)
            if int(te_m.sum()) < 8 or int(tr_m.sum()) < 40:
                continue

            # Replace blind test-week meteorological exposure with REAL archived GFS-MEX lead-d forecast
            t_obs = merged["tavg"].to_numpy(dtype=float)
            t_fc = merged["tavg_nwp"].to_numpy(dtype=float)
            tn_obs = merged["tmin"].to_numpy(dtype=float)
            tn_fc = merged["tmin_nwp"].to_numpy(dtype=float)
            qv_obs = merged["qv2m"].to_numpy(dtype=float)
            qv_fc = merged["qv2m_nwp"].to_numpy(dtype=float)
            t_mae_l.append(float(np.mean(np.abs(t_fc[te_m] - t_obs[te_m]))))

            # Substitute forecast anomalies cleanly into test-week acute/delayed/dry features
            df_fc = df_p.copy()
            mmt, p25, p08, q35 = float(fm["clim"]["mmt_c"]), float(fm["clim"]["p25_tmin_c"]), float(fm["clim"]["p08_tmin_c"]), float(fm["clim"].get("q35_gkg", 5.0))
            d_cm = np.maximum(0.0, mmt - t_fc) - np.maximum(0.0, mmt - t_obs)
            d_cmod = np.maximum(0.0, p25 - tn_fc) - np.maximum(0.0, p25 - tn_obs)
            d_csev = np.maximum(0.0, p08 - tn_fc) - np.maximum(0.0, p08 - tn_obs)
            d_qv = np.maximum(0.0, q35 - qv_fc) * (t_fc < mmt) - np.maximum(0.0, q35 - qv_obs) * (t_obs < mmt)
            idx_te = np.where(te_m)[0]
            for col, delta in [("cm_ac", d_cm), ("cmod_ac", d_cmod), ("csev_ac", d_csev), ("dry_qv_del", 0.5 * d_qv)]:
                arr_c = df_fc[col].to_numpy(dtype=float).copy()
                arr_c[idx_te] = np.maximum(0.0, arr_c[idx_te] + delta[idx_te])
                df_fc[col] = arr_c

            f_fc = _fit_unit_lognb2_dlnm(
                df_fc, u["lat"], tr_m, cfg,
                ridge_lambda=float(fm.get("chosen_lambda", 20.0)),
                ar_alpha=float(fm.get("chosen_ar_alpha", 0.25)),
                blup_shrink_mat=fm.get("blup_shrink_mat"),
                blup_prior_std=fm.get("blup_prior_std"),
                lag_pub_periods=4, lag_pathogen=2,
            )
            kappa = float(fm["kappa_mod"])
            rho_u = float(fm.get("rho_eb", 0.68))
            y_te, b_te, p_te = y[te_m], f_fc["baseline"][te_m], f_fc["pred"][te_m]
            sb_te, sm_te = kappa * f_fc["sig_base"][te_m], kappa * f_fc["sig_mod"][te_m]
            crpss_l.append(crpss_score(y_te, p_te, sm_te, b_te, sb_te, discrete_nb2=True))
            rm_b, rm_m = float(np.sqrt(np.mean((y_te - b_te) ** 2))), float(np.sqrt(np.mean((y_te - p_te) ** 2)))
            rmse_l.append(100.0 * (rm_b - rm_m) / max(rm_b, 1e-6))
            lo_f, hi_f, _ = nb2_intervals_and_pit(y_te, p_te, sm_te, seed=31 + lead_d)
            cov_l.append(100.0 * float(np.mean((y_te >= lo_f) & (y_te <= hi_f))))
            yb_l.append(((y_te - b_te) / np.maximum(b_te, 1.0) >= 0.15).astype(int))
            pr_l.append(_eb_nb2_exceedance_prob(b_te, p_te, f_fc["sig_mod_nat"][te_m], rho_u, f_fc["p_base_tr"], f_fc["n_tr_cold"], True))

        yb_cat = np.concatenate(yb_l) if yb_l else np.array([0, 1])
        pr_cat = np.concatenate(pr_l) if pr_l else np.array([0.5, 0.5])
        _, bss_h = brier_skill_score(yb_cat, pr_cat)
        auc_h = float(roc_auc_score(yb_cat, pr_cat)) if yb_cat.sum() >= 3 else None
        out_h[f"D+{lead_d}"] = {
            "lead_days": lead_d,
            "n_units": len(crpss_l),
            "nwp_tmean_mae_c": round(float(np.mean(t_mae_l)), 2) if t_mae_l else 0.0,
            "mean_crpss_pct": round(float(np.mean(crpss_l)), 2) if crpss_l else 0.0,
            "median_crpss_pct": round(float(np.median(crpss_l)), 2) if crpss_l else 0.0,
            "mean_rmse_skill_pct": round(float(np.mean(rmse_l)), 2) if rmse_l else 0.0,
            "pooled_roc_auc_15pct": round(auc_h, 3) if auc_h is not None else None,
            "pooled_bss": round(bss_h, 3),
            "mean_95_coverage_pct": round(float(np.mean(cov_l)), 1) if cov_l else 0.0,
        }
    return {"source": "NOAA NCEP GFS-MEX 00 UTC Archived Operational Runs (IEM MOS)", "n_units": len(wk_nwp["unit_id"].unique()), "horizons": out_h}


def run_cams_pm25_inversion_sensitivity(
    tier1_units: Dict[str, Dict[str, Any]],
    tier2a_units: Dict[str, Dict[str, Any]],
    cams_df: pd.DataFrame,
    train_cutoff: str,
    test_start: str,
) -> Dict[str, Any]:
    """Sensitivity audit: test whether adding lagged Open-Meteo CAMS PM2.5 + cold-inversion co-exposure adds blind skill."""
    if cams_df.empty:
        return {"n_hubs_tested": 0, "mean_delta_crpss_pp": 0.0}
    c_df = cams_df.copy()
    c_dt = pd.to_datetime(c_df["date"])
    iso = c_dt.dt.isocalendar()
    c_df["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]
    wk_pm = c_df.groupby(["unit_id", "time_key"], as_index=False)["pm25"].mean()
    all_u = {**tier1_units, **tier2a_units}
    cfg = EngineConfig()
    deltas, base_crpss, pm_crpss = [], [], []
    for uid, grp in wk_pm.groupby("unit_id"):
        u = all_u.get(str(uid))
        if not u:
            continue
        df_p = u["df"].merge(grp[["time_key", "pm25"]], on="time_key", how="left")
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        valid = ~np.isnan(y)
        te_m = (dt >= pd.Timestamp(test_start)) & is_cold & valid & df_p["pm25"].notna().to_numpy()
        tr_m = (dt < pd.Timestamp(train_cutoff)) & valid
        if int(te_m.sum()) < 8 or int(tr_m.sum()) < 40:
            continue
        f0 = _fit_unit_lognb2_dlnm(df_p, u["lat"], tr_m, cfg, ridge_lambda=20.0, ar_alpha=0.25, use_blup_override=False)
        # Augment strictly lagged PM2.5 residual excess on training set
        pm_s = np.log1p(np.maximum(0.0, df_p["pm25"].fillna(df_p.loc[tr_m, "pm25"].median()).to_numpy(dtype=float)))
        pm_lag = _shift_arr(pm_s, 1)
        pm_tr_c = tr_m & is_cold & df_p["pm25"].notna().to_numpy()
        if int(pm_tr_c.sum()) < 10:
            continue
        lres = np.log(np.maximum(y[pm_tr_c], 0.5) / np.maximum(f0["pred"][pm_tr_c], 0.5))
        pm_centered = pm_lag - float(np.mean(pm_lag[pm_tr_c]))
        num = float(np.dot(pm_centered[pm_tr_c], lres))
        den = float(np.dot(pm_centered[pm_tr_c], pm_centered[pm_tr_c])) + 25.0
        beta_pm = float(np.clip(num / max(den, 1e-4), 0.0, 0.15))
        pred_pm = np.maximum(0.5, f0["pred"] * np.exp(np.clip(beta_pm * pm_centered, -0.15, 0.25)))
        c0 = crpss_score(y[te_m], f0["pred"][te_m], 1.05 * f0["sig_mod"][te_m], f0["baseline"][te_m], 1.05 * f0["sig_base"][te_m], discrete_nb2=True)
        c1 = crpss_score(y[te_m], pred_pm[te_m], 1.05 * f0["sig_mod"][te_m], f0["baseline"][te_m], 1.05 * f0["sig_base"][te_m], discrete_nb2=True)
        base_crpss.append(c0)
        pm_crpss.append(c1)
        deltas.append(c1 - c0)
    boot = _bootstrap_paired_ci_p(np.asarray(deltas), n_boot=10000, seed=66) if deltas else {"mean": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0, "wilcoxon_p": 1.0}
    return {
        "n_hubs_tested": len(deltas),
        "mean_base_crpss_pct": round(float(np.mean(base_crpss)), 2) if base_crpss else 0.0,
        "mean_with_pm25_crpss_pct": round(float(np.mean(pm_crpss)), 2) if pm_crpss else 0.0,
        "mean_delta_crpss_pp": boot["mean"],
        "delta_boot_ci95": boot["ci95"],
        "delta_boot_p_value": boot["p_value"],
        "delta_wilcoxon_p_value": boot["wilcoxon_p"],
    }


def run_international_realtime_2week_replay(
    cohort_units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
    test_start: str,
    lag_pub_weeks: int,
    label: str,
    ens_map: Optional[Dict[str, Dict[str, Any]]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Strict +1w (D+1..7) and +2w (D+8..14) replays using empirical 51-member ECMWF IFS dispersion profiles."""
    rng = np.random.default_rng(seed)
    horizon_stats: Dict[str, Dict[str, Any]] = {}
    cfg = EngineConfig()

    # Extract empirical region-specific ECMWF 51m ensemble spread (W+1 days 1..7, W+2 days 8..14)
    emp_sd_w1, emp_sd_w2 = {}, {}
    if ens_map:
        for uid, eobj in ens_map.items():
            tm = eobj.get("tmean_members")
            if tm and len(tm) >= 10:
                arr = np.asarray([m[-14:] for m in tm], dtype=float)
                sd_d = np.nanstd(arr, axis=0)
                if len(sd_d) == 14:
                    emp_sd_w1[uid] = float(np.clip(np.nanmean(sd_d[:7]), 0.55, 2.8))
                    emp_sd_w2[uid] = float(np.clip(np.nanmean(sd_d[7:]), 1.10, 4.2))
    med_w1 = float(np.median(list(emp_sd_w1.values()))) if emp_sd_w1 else 1.05
    med_w2 = float(np.median(list(emp_sd_w2.values()))) if emp_sd_w2 else 2.10

    for h_wks, h_label, sd_map, def_sd in [(1, "W+1 (D+1..7)", emp_sd_w1, med_w1), (2, "W+2 (D+8..14)", emp_sd_w2, med_w2)]:
        crpss_list, rmse_list, cov_list = [], [], []
        yb_all, pr_all = [], []
        for uid, fm in fitted_models.items():
            u = cohort_units.get(uid)
            if not u:
                continue
            df_p = u["df"]
            dt = pd.DatetimeIndex(df_p["date"])
            y = df_p["deaths"].to_numpy(dtype=float)
            is_cold = _cold_season_mask(dt, u["lat"])
            s_ids = _season_id_array(dt, u["lat"])
            te_m = (dt >= pd.Timestamp(test_start)) & is_cold & (~np.isnan(y))
            tr_m0 = dt < pd.Timestamp(test_start)
            if int(te_m.sum()) < 8 or int(tr_m0.sum()) < 40:
                continue

            n = len(df_p)
            base_arr, pred_arr, sig_b_arr = np.zeros(n, dtype=float), np.zeros(n, dtype=float), np.ones(n, dtype=float)
            coef_ref = np.zeros(14, dtype=float)
            phi_m_ref, alp_m_ref, p_base_ref, n_tr_cold_ref = 2.0, 0.002, 0.03, 50
            b_mat, b_pr = fm.get("blup_shrink_mat"), fm.get("blup_prior_std")
            lam_u, ar_u = float(fm.get("chosen_lambda", 20.0)), float(fm.get("chosen_ar_alpha", 0.25))
            rho_u = float(fm.get("rho_eb", 0.68))

            te_seasons = sorted(set(int(s) for s in s_ids[te_m]))
            for s_yr in te_seasons:
                s_start = _season_start_ts(s_yr, u["lat"])
                s_tr = dt < (s_start - pd.Timedelta(days=7 * (lag_pub_weeks + h_wks)))
                if int(s_tr.sum()) < 36:
                    s_tr = tr_m0
                s_mask = (s_ids == s_yr) & te_m
                if not np.any(s_mask):
                    continue
                f_s = _fit_unit_lognb2_dlnm(
                    df_p, u["lat"], s_tr, cfg, ridge_lambda=lam_u, ar_alpha=ar_u,
                    blup_shrink_mat=b_mat, blup_prior_std=b_pr,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_weeks + h_wks, lag_pathogen=2 + h_wks - 1,
                )
                base_arr[s_mask], pred_arr[s_mask], sig_b_arr[s_mask] = f_s["baseline"][s_mask], f_s["pred"][s_mask], f_s["sig_base"][s_mask]
                coef_ref = f_s["coef_raw"]
                phi_m_ref, alp_m_ref = float(f_s["phi_mod"]), float(f_s["alpha_mod"])
                p_base_ref, n_tr_cold_ref = float(f_s["p_base_tr"]), int(f_s["n_tr_cold"])

            t_te_idx = np.where(te_m)[0]
            mmt, p25, p08 = float(fm["clim"]["mmt_c"]), float(fm["clim"]["p25_tmin_c"]), float(fm["clim"]["p08_tmin_c"])
            tavg_arr, tmin_arr = df_p["tavg"].to_numpy(dtype=float), df_p["tmin"].to_numpy(dtype=float)
            c_cm_ac, c_cm_del = float(coef_ref[0]), float(coef_ref[1])
            c_mod_ac, c_sev_ac = float(coef_ref[3]), float(coef_ref[5])

            nwp_t_sd = sd_map.get(uid, def_sd)
            n_ens = 25
            mu_ens = np.zeros((n_ens, len(t_te_idx)), dtype=float)
            nb2_var_ens = np.zeros((n_ens, len(t_te_idx)), dtype=float)
            kappa, phi_m, alp_m = float(fm["kappa_mod"]), phi_m_ref, alp_m_ref
            base_te = base_arr[t_te_idx]
            log_pred_base = np.log(np.maximum(pred_arr[t_te_idx], 0.5))

            cm_0_obs = np.maximum(0.0, mmt - tavg_arr[t_te_idx])
            cmod_0_obs = np.maximum(0.0, p25 - tmin_arr[t_te_idx])
            csev_0_obs = np.maximum(0.0, p08 - tmin_arr[t_te_idx])
            err_common = rng.normal(0.0, nwp_t_sd * 0.65, size=len(t_te_idx))
            for m_i in range(n_ens):
                eps = err_common + rng.normal(0.0, nwp_t_sd * 0.75, size=len(t_te_idx))
                dcm = np.maximum(0.0, mmt - (tavg_arr[t_te_idx] + eps)) - cm_0_obs
                dcmod = np.maximum(0.0, p25 - (tmin_arr[t_te_idx] + eps)) - cmod_0_obs
                dcsev = np.maximum(0.0, p08 - (tmin_arr[t_te_idx] + eps)) - csev_0_obs
                d_eta = np.clip((c_cm_ac + 0.45 * c_cm_del * (h_wks - 1)) * dcm + c_mod_ac * dcmod + c_sev_ac * dcsev, -0.4, 0.5)
                mu_m = np.maximum(0.5, np.exp(log_pred_base + d_eta))
                mu_ens[m_i] = mu_m
                nb2_var_ens[m_i] = (kappa ** 2) * (phi_m * mu_m + alp_m * (mu_m ** 2))

            mu_mean = np.mean(mu_ens, axis=0)
            sig_tot = np.sqrt(np.var(mu_ens, axis=0) + np.mean(nb2_var_ens, axis=0))
            sig_b = kappa * sig_b_arr[t_te_idx]
            y_te = y[t_te_idx]

            crpss_list.append(crpss_score(y_te, mu_mean, sig_tot, base_te, sig_b, discrete_nb2=True))
            rm_b, rm_m = float(np.sqrt(np.mean((y_te - base_te) ** 2))), float(np.sqrt(np.mean((y_te - mu_mean) ** 2)))
            rmse_list.append(100.0 * (rm_b - rm_m) / max(rm_b, 1e-6))
            lo_r, hi_r, _ = nb2_intervals_and_pit(y_te, mu_mean, sig_tot, seed=101 + h_wks)
            cov_list.append(100.0 * float(np.mean((y_te >= lo_r) & (y_te <= hi_r))))
            yb_all.append(((y_te - base_te) / np.maximum(base_te, 1.0) >= 0.15).astype(int))
            sig_nat_ens = np.sqrt(np.maximum(np.mean(nb2_var_ens, axis=0) / max(kappa ** 2, 1.0), mu_mean + 1e-3))
            pr_all.append(_eb_nb2_exceedance_prob(base_te, mu_mean, sig_nat_ens, rho_u, p_base_ref, n_tr_cold_ref, True))

        yb_cat = np.concatenate(yb_all) if yb_all else np.array([0, 1])
        pr_cat = np.concatenate(pr_all) if pr_all else np.array([0.5, 0.5])
        _, bss_h = brier_skill_score(yb_cat, pr_cat)
        auc_h = float(roc_auc_score(yb_cat, pr_cat)) if yb_cat.sum() >= 5 else None
        horizon_stats[h_label] = {
            "lead_weeks": h_wks,
            "n_units": len(crpss_list),
            "ecmwf_median_t_sd_c": round(def_sd, 2),
            "mean_crpss_pct": round(float(np.mean(crpss_list)), 2) if crpss_list else 0.0,
            "median_crpss_pct": round(float(np.median(crpss_list)), 2) if crpss_list else 0.0,
            "mean_rmse_skill_pct": round(float(np.mean(rmse_list)), 2) if rmse_list else 0.0,
            "pooled_roc_auc_15pct": round(auc_h, 3) if auc_h is not None else None,
            "pooled_bss": round(bss_h, 3),
            "mean_95_coverage_pct": round(float(np.mean(cov_list)), 1) if cov_list else 0.0,
        }
    return {"cohort": label, "horizons": horizon_stats}


def _build_live_cards_ensemble(
    val_dict: Dict[str, Any],
    fitted_models: Dict[str, Dict[str, Any]],
    ens_map: Dict[str, Dict[str, Any]],
    fc_map: Dict[str, Dict[str, Any]],
    registry_lag_label: str,
) -> Dict[str, Any]:
    """Propagate 51-member ECMWF IFS ensemble (Tmean, Tmin, Tdew -> QV2M) via multiplicative Log-NB2 Law of Total Variance."""
    cards: Dict[str, Any] = {}
    for uid, v in val_dict.get("per_unit", {}).items():
        fm, ens, fc = fitted_models.get(uid), ens_map.get(uid), fc_map.get(uid)
        mmt = float(v["mmt_c"])
        q35 = float(v.get("q35_gkg", 5.0))
        elev_m = float(fm.get("elev_m", 50.0)) if fm else 50.0
        base_m = max(float(fm["mean_winter_base"]) if fm else float(v["mean_period_deaths"]), 1.0)
        coef = np.asarray(fm["coef_raw"], dtype=float) if fm else np.zeros(11)
        phi_m, alp_m, kappa = (float(fm["phi_mod"]), float(fm["alpha_mod"]), float(fm["kappa_mod"])) if fm else (2.0, 0.002, 1.05)
        p25, p08 = (float(fm["clim"]["p25_tmin_c"]), float(fm["clim"]["p08_tmin_c"])) if fm else (mmt - 6.0, mmt - 11.0)
        c_cm = float(np.sum(coef[0:3])) if len(coef) >= 3 else 0.0
        c_mod = float(np.sum(coef[3:5])) if len(coef) >= 5 else 0.0
        c_sev = float(np.sum(coef[5:7])) if len(coef) >= 7 else 0.0
        c_dry = float(coef[9]) if len(coef) >= 10 else 0.0

        dates_out, idx_mean, idx_lo, idx_hi, exc_pct_mean, sig_nwp_pct, sig_tot_pct = [], [], [], [], [], [], []
        n_members = 0
        today_tmin = round(float(v["winter_tmean_c"]) - 3.0, 1)

        if ens and ens.get("tmean_members"):
            sl = slice(-14, None)
            dates_out = ens["time"][sl]
            tmean_m = np.array([m[sl] for m in ens["tmean_members"]], dtype=float)
            tmin_m = np.array([m[sl] for m in ens["tmin_members"]], dtype=float)
            tdew_raw = ens.get("tdew_members")
            tdew_m = np.array([m[sl] for m in tdew_raw], dtype=float) if tdew_raw else (tmin_m - 1.0)
            n_members = int(tmean_m.shape[0])
            today_tmin = round(float(np.nanmean(tmin_m[:, 0])), 1)
            for d_i in range(tmean_m.shape[1]):
                tm_v = np.nan_to_num(tmean_m[:, d_i], nan=float(v["winter_tmean_c"]))
                tn_v = np.nan_to_num(tmin_m[:, d_i], nan=today_tmin)
                td_v = np.nan_to_num(tdew_m[:, d_i], nan=today_tmin - 1.0)
                qv_v = dewpoint_to_qv2m_gkg(td_v, elev_m=elev_m)
                eta_v = (
                    c_cm * np.maximum(0.0, mmt - tm_v)
                    + c_mod * np.maximum(0.0, p25 - tn_v)
                    + c_sev * np.maximum(0.0, p08 - tn_v)
                    + c_dry * np.maximum(0.0, q35 - qv_v) * (tm_v < mmt)
                )
                mu_v = np.maximum(0.5, base_m * np.exp(np.clip(eta_v, 0.0, 1.2)))
                mu_bar = float(np.mean(mu_v))
                var_nwp = float(np.var(mu_v))
                var_nb2 = float(np.mean((kappa ** 2) * (phi_m * mu_v + alp_m * (mu_v ** 2))))
                lead_floor = ((0.004 * d_i) * base_m) ** 2
                s_tot = math.sqrt(var_nwp + var_nb2 + lead_floor)
                ep = 100.0 * (mu_bar - base_m) / base_m
                p15 = float(_raw_nb2_exceedance_prob(np.array([base_m]), np.array([mu_bar]), np.array([s_tot]))[0])
                score = float(np.clip(18.0 + 2.4 * max(0.0, ep) + 35.0 * p15, 5.0, 98.0))
                spread = 1.96 * (100.0 * math.sqrt(var_nwp + lead_floor) / base_m) * 1.6
                idx_mean.append(round(score, 1))
                idx_lo.append(round(float(np.clip(score - spread, 5.0, score)), 1))
                idx_hi.append(round(float(np.clip(score + spread, score, 98.0)), 1))
                exc_pct_mean.append(round(ep, 2))
                sig_nwp_pct.append(round(100.0 * math.sqrt(var_nwp + lead_floor) / base_m, 2))
                sig_tot_pct.append(round(100.0 * s_tot / base_m, 2))
        elif fc and fc.get("time"):
            dates_out = fc["time"][-14:]
            tmeans, tmins = fc["temperature_2m_mean"][-14:], fc["temperature_2m_min"][-14:]
            today_tmin = round(float(tmins[0]), 1)
            for d_i, (tm_v, tn_v) in enumerate(zip(tmeans, tmins)):
                eta_v = c_cm * max(0.0, mmt - float(tm_v)) + c_mod * max(0.0, p25 - float(tn_v)) + c_sev * max(0.0, p08 - float(tn_v))
                mu_bar = max(0.5, base_m * math.exp(min(max(eta_v, 0.0), 1.2)))
                s_tot = math.sqrt((kappa ** 2) * (phi_m * mu_bar + alp_m * (mu_bar ** 2)) + ((0.005 * d_i) * base_m) ** 2)
                ep = 100.0 * (mu_bar - base_m) / base_m
                p15 = float(_raw_nb2_exceedance_prob(np.array([base_m]), np.array([mu_bar]), np.array([s_tot]))[0])
                score = float(np.clip(18.0 + 2.4 * max(0.0, ep) + 35.0 * p15, 5.0, 98.0))
                idx_mean.append(round(score, 1))
                idx_lo.append(round(max(5.0, score - 4.0 - 0.6 * d_i), 1))
                idx_hi.append(round(min(98.0, score + 4.0 + 0.6 * d_i), 1))
                exc_pct_mean.append(round(ep, 2))
                sig_nwp_pct.append(round(0.5 * d_i, 2))
                sig_tot_pct.append(round(100.0 * s_tot / base_m, 2))
        else:
            idx_mean, idx_lo, idx_hi = [20.0] * 14, [14.0] * 14, [26.0] * 14
            exc_pct_mean, sig_nwp_pct, sig_tot_pct = [0.0] * 14, [round(0.4 * d, 2) for d in range(14)], [round(4.0 + 0.4 * d, 2) for d in range(14)]

        cards[uid] = {
            "id": uid, "name": v["name"], "country": v["country"], "zone": v["zone"],
            "lat": v["lat"], "lon": v["lon"], "top_cities": v.get("top_cities", []),
            "mmt_c": v["mmt_c"], "mmp_pct": v.get("mmp_pct", 68.0), "q35_gkg": v.get("q35_gkg", 5.0), "elderly_pct": v["elderly_pct"],
            "crpss_pct": v["crpss_pct"], "rmse_skill_pct": v["rmse_skill_pct"], "cold_af_pct": v["cold_af_pct"],
            "today_artic": idx_mean[0], "peak_artic_14d": max(idx_mean), "today_tmin_c": today_tmin,
            "n_ecmwf_members": n_members, "registry_lag": registry_lag_label,
            "fc_dates": dates_out, "fc_artic": idx_mean, "fc_artic_lo": idx_lo, "fc_artic_hi": idx_hi,
            "fc_excess_pct": exc_pct_mean, "fc_sigma_nwp_pct": sig_nwp_pct, "fc_sigma_total_pct": sig_tot_pct,
        }
    return cards


def _build_pathogen_lookups(
    flu_df: pd.DataFrame,
    ecdc_df: pd.DataFrame,
    nhsn_df: pd.DataFrame,
    cutoff_key: str = "2023-W40",
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Strictly causal zero-leakage weekly pathogen normalizations (pre-cutoff P90 or shift(1) trailing 104w P90)."""
    # Global pre-cutoff medians as safe fallback when a jurisdiction begins reporting after cutoff
    flu_pre_all = flu_df[flu_df["time_key"] < cutoff_key]
    flu_cohort_p90 = float(np.nanpercentile(flu_pre_all["log_det"].to_numpy(dtype=float), 90)) if len(flu_pre_all) >= 50 else 5.0

    flunet_map: Dict[str, Dict[str, float]] = {}
    for iso3, grp in flu_df.groupby("COUNTRY_CODE"):
        tr = grp[grp["time_key"] < cutoff_key]
        ld_p90 = float(np.nanpercentile(tr["log_det"].to_numpy(dtype=float), 90)) if len(tr) >= 20 else flu_cohort_p90
        pr = grp["pos_rate"].to_numpy(dtype=float)
        ld = grp["log_det"].to_numpy(dtype=float)
        ld_norm = np.clip(ld / max(ld_p90, 1.0), 0.0, 2.5)
        sig = np.where(np.isfinite(pr), 0.65 * np.clip(pr / 0.35, 0.0, 2.5) + 0.35 * ld_norm, ld_norm)
        flunet_map[str(iso3)] = {str(tk): float(v) for tk, v in zip(grp["time_key"], sig)}

    ecdc_map: Dict[str, Dict[str, float]] = {}
    if not ecdc_df.empty:
        ec_pre_all = ecdc_df[ecdc_df["time_key"] < cutoff_key]
        ili_coh_p90 = float(np.nanpercentile(pd.to_numeric(ec_pre_all["ili_rate"], errors="coerce").dropna(), 90)) if len(ec_pre_all) >= 30 else 120.0
        ari_coh_p90 = float(np.nanpercentile(pd.to_numeric(ec_pre_all["ari_rate"], errors="coerce").dropna(), 90)) if len(ec_pre_all) >= 30 else 800.0
        for iso3, grp in ecdc_df.groupby("iso3"):
            tr = grp[grp["time_key"] < cutoff_key]
            pos_s = grp["pos_comp"].to_numpy(dtype=float)
            pos_n = np.clip(pos_s / 0.35, 0.0, 2.5)
            ili_r = pd.to_numeric(grp["ili_rate"], errors="coerce").to_numpy(dtype=float)
            ari_r = pd.to_numeric(grp["ari_rate"], errors="coerce").to_numpy(dtype=float)
            ili_tr = pd.to_numeric(tr["ili_rate"], errors="coerce").dropna().to_numpy(dtype=float)
            ari_tr = pd.to_numeric(tr["ari_rate"], errors="coerce").dropna().to_numpy(dtype=float)
            ili_p90 = float(np.nanpercentile(ili_tr, 90)) if len(ili_tr) >= 15 else ili_coh_p90
            ari_p90 = float(np.nanpercentile(ari_tr, 90)) if len(ari_tr) >= 15 else ari_coh_p90
            clin = np.where(
                np.isfinite(ili_r) & (ili_p90 > 0),
                np.clip(ili_r / ili_p90, 0.0, 2.5),
                np.where(np.isfinite(ari_r) & (ari_p90 > 0), np.clip(ari_r / ari_p90, 0.0, 2.5), np.nan),
            )
            sig = np.where(np.isfinite(clin) & np.isfinite(pos_n), 0.60 * pos_n + 0.40 * clin, np.where(np.isfinite(pos_n), pos_n, np.nan_to_num(clin, nan=0.0)))
            ecdc_map[str(iso3)] = {str(tk): float(v) for tk, v in zip(grp["time_key"], sig) if np.isfinite(v)}

    nhsn_map: Dict[str, Dict[str, float]] = {}
    if not nhsn_df.empty:
        nh_pre_all = nhsn_df[nhsn_df["time_key"] < cutoff_key]
        nh_coh_p90 = float(np.nanpercentile(nh_pre_all["resp_adm"].to_numpy(dtype=float), 90)) if len(nh_pre_all) >= 50 else 50.0
        for uid, grp in nhsn_df.groupby("unit_id"):
            g = grp.sort_values("time_key")
            ra = g["resp_adm"].to_numpy(dtype=float)
            # Strictly causal shift(1) trailing 104-week P90 (zero bfill look-ahead!)
            s_lag = pd.Series(ra).shift(1)
            roll_p90_2y = s_lag.rolling(104, min_periods=26).quantile(0.90).to_numpy(dtype=float)
            exp_p90 = s_lag.expanding(min_periods=12).quantile(0.90).to_numpy(dtype=float)
            pre_u = g.loc[g["time_key"] < cutoff_key, "resp_adm"].to_numpy(dtype=float)
            seed_p90 = float(np.nanpercentile(pre_u, 90)) if len(pre_u) >= 12 else nh_coh_p90
            den = np.where(np.isfinite(roll_p90_2y) & (roll_p90_2y > 0.5), roll_p90_2y, np.where(np.isfinite(exp_p90) & (exp_p90 > 0.5), exp_p90, max(seed_p90, 1.0)))
            vals = np.clip(ra / np.maximum(den, 1.0), 0.0, 2.0)
            nhsn_map[str(uid)] = {str(tk): float(v) for tk, v in zip(g["time_key"], vals)}

    return flunet_map, ecdc_map, nhsn_map


def _attach_multisource_pathogen(
    df_p: pd.DataFrame,
    iso3: str,
    flunet_map: Dict[str, Dict[str, float]],
    ecdc_map: Dict[str, Dict[str, float]],
    nhsn_map: Dict[str, Dict[str, float]],
    us_uid: Optional[str] = None,
) -> pd.DataFrame:
    fm = flunet_map.get(iso3, {})
    em = ecdc_map.get(iso3, {})
    nm = nhsn_map.get(us_uid, {}) if us_uid else {}
    vals = []
    for tk in df_p["time_key"]:
        s_f = fm.get(tk)
        if nm and tk in nm:
            vals.append(nm[tk])
        elif em and tk in em:
            vals.append(0.55 * em[tk] + 0.45 * s_f if s_f is not None else em[tk])
        elif s_f is not None:
            vals.append(s_f)
        else:
            vals.append(0.0)
    df_p["viral_idx"] = vals
    return df_p


def preload_continuous_global_context(force_refresh: bool = False, fetch_live_nwp: bool = True) -> Dict[str, Any]:
    """Load and cache 100% continuously updated zero-key APIs into RAM once for fast ablation & validation."""
    gisco = fetch_gisco_boundaries(force=force_refresh)
    cities_df = fetch_geonames_cities15000(force=force_refresh)
    wb_demo = fetch_worldbank_demography(force=force_refresh)
    eu_sub_demo = fetch_eurostat_subnational_demography(force=force_refresh)
    us_sub_demo = fetch_us_cdc_state_elderly_index(force=force_refresh)
    stations_df = fetch_meteostat_station_catalog(force=force_refresh)
    anchors = build_population_weighted_urban_anchors(gisco, cities_df, stations_df)

    sov_df = fetch_oecd_eu_sovereign_weekly(force=force_refresh)
    cdc_df = fetch_us_cdc_state_weekly(force=force_refresh)
    statcan_df = fetch_statcan_weekly_mortality(force=force_refresh)
    ca_sub_demo = compute_canadian_province_elderly_index(statcan_df, national_elderly_pct=wb_demo.get("CAN", {}).get("elderly_pct", 19.3))
    n2_df = fetch_eurostat_nuts2(force=force_refresh)
    n3_df = fetch_eurostat_nuts3(force=force_refresh)
    flu_df = fetch_who_flunet_global(force=force_refresh)
    ecdc_df = fetch_ecdc_erviss_weekly(force=force_refresh)
    nhsn_df = fetch_us_cdc_nhsn_respiratory_weekly(force=force_refresh)
    flunet_map, ecdc_map, nhsn_map = _build_pathogen_lookups(flu_df, ecdc_df, nhsn_df)

    gfsmex_df = fetch_noaa_gfsmex_archived_nwp(force=False)
    cams_path = GLOBAL_CACHE_DIR / "openmeteo_cams_pm25.parquet"
    cams_df = pd.read_parquet(cams_path) if cams_path.exists() else pd.DataFrame()

    sov_isos = set(sov_df["iso3"].unique())
    ca_uids = set(statcan_df[statcan_df["unit_id"].str.startswith("CA-")]["unit_id"].unique())
    n2_geos = set(n2_df["geo"].unique())
    n3_geos = set(n3_df["geo"].unique())

    needed_sids_elev: Dict[str, float] = {}
    sid_to_cell: Dict[str, Tuple[float, float]] = {}
    cells_needed = []
    for tk, allowed in [
        ("world", sov_isos),
        ("us_states", set(cdc_df["unit_id"].unique())),
        ("ca_provinces", ca_uids),
        ("nuts2", n2_geos),
        ("nuts3", n3_geos),
    ]:
        for uid, m in anchors[tk].items():
            if uid not in allowed:
                continue
            for a in m["anchors"]:
                sid = a["station_id"]
                needed_sids_elev[sid] = float(a.get("station_elev_m", a.get("elev_m", 50.0)))
                cell = snap_to_synoptic_cell(a["lat"], a["lon"], step_deg=1.5)
                sid_to_cell[sid] = cell
                cells_needed.append(cell)

    sync_meteostat_daily_batch(list(needed_sids_elev.keys()), max_workers=16)
    nasa_grid = sync_nasa_power_synoptic_grid(cells_needed, max_workers=12, force=False)

    # Load cached Open-Meteo recent/ensemble files without triggering any rate-limited bulk refetch
    rec_path = GLOBAL_CACHE_DIR / "openmeteo_recent_106d.json"
    fc_recent = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
    ens_path = GLOBAL_CACHE_DIR / "ecmwf_51m_ensemble.json"
    ens_map = json.loads(ens_path.read_text(encoding="utf-8")) if ens_path.exists() else {}

    sid_recent_map: Dict[str, Dict[str, Any]] = {}
    for tk in ("us_states", "ca_provinces", "nuts2", "world"):
        for uid, m in anchors[tk].items():
            if uid in fc_recent and m["anchors"]:
                for a in m["anchors"]:
                    sid_recent_map.setdefault(a["station_id"], fc_recent[uid])

    logger.info("Fusing %d WMO stations + NASA POWER MERRA-2 (QV2M) + Open-Meteo dew-point stitch...", len(needed_sids_elev))
    st_cache: Dict[str, Optional[pd.DataFrame]] = {}
    for sid in sorted(needed_sids_elev.keys()):
        st_cache[sid] = load_station_daily_weather(
            sid, elev_m=needed_sids_elev[sid],
            nasa_df=nasa_grid.get(sid_to_cell[sid]),
            recent_stitch=sid_recent_map.get(sid),
        )

    return {
        "gisco": gisco,
        "wb_demo": wb_demo,
        "eu_sub_demo": eu_sub_demo,
        "us_sub_demo": us_sub_demo,
        "ca_sub_demo": ca_sub_demo,
        "anchors": anchors,
        "sov_df": sov_df,
        "cdc_df": cdc_df,
        "statcan_df": statcan_df,
        "n2_df": n2_df,
        "n3_df": n3_df,
        "flu_df": flu_df,
        "ecdc_df": ecdc_df,
        "nhsn_df": nhsn_df,
        "flunet_map": flunet_map,
        "ecdc_map": ecdc_map,
        "nhsn_map": nhsn_map,
        "gfsmex_df": gfsmex_df,
        "cams_df": cams_df,
        "fc_recent": fc_recent,
        "ens_map": ens_map,
        "st_cache": st_cache,
        "n_nasa_cells": len(nasa_grid),
    }


def _recenter_cohort_to_empirical_mmt(
    units: Dict[str, Dict[str, Any]],
    anchor_lookup: Dict[str, Dict[str, Any]],
    st_cache: Dict[str, Optional[pd.DataFrame]],
    flunet_map: Dict[str, Dict[str, float]],
    ecdc_map: Dict[str, Dict[str, float]],
    nhsn_map: Dict[str, Dict[str, float]],
    train_cutoff: str,
    cfg: EngineConfig,
) -> Dict[str, Dict[str, Any]]:
    """Estimate mortality-derived empirical MMT & MMP via 3-df B-spline + Matrix BLUP, then re-center cold basis."""
    if not cfg.use_loglink_nb2 or not cfg.use_multivariate_blup:
        return units
    mmt_map = _estimate_cohort_empirical_mmt(units, train_cutoff)
    if not mmt_map:
        return units
    updated: Dict[str, Dict[str, Any]] = {}
    for uid, u in units.items():
        if uid not in mmt_map:
            updated[uid] = u
            continue
        emp_mmt, emp_mmp = mmt_map[uid]
        meta = anchor_lookup.get(uid)
        if not meta:
            u["clim"]["mmt_c"] = emp_mmt
            u["clim"]["mmp_pct"] = emp_mmp
            updated[uid] = u
            continue
        anc_use = meta["anchors"] if cfg.use_population_weighted_urban else meta["anchors"][:1]
        agg_res = aggregate_multi_metro_exposure(anc_use, st_cache, u["lat"], train_cutoff, mmt_override_c=emp_mmt)
        if agg_res is None:
            updated[uid] = u
            continue
        agg_w, clim = agg_res
        clim["mmp_pct"] = emp_mmp
        old_df = u["df"]
        keep_cols = [c for c in ("time_key", "deaths", "pi_deaths") if c in old_df.columns]
        m_df = agg_w.merge(old_df[keep_cols], on="time_key", how="inner").sort_values("date").reset_index(drop=True)
        iso3 = u.get("iso3", u.get("country", uid))
        us_uid = uid if uid.startswith("US-") else None
        m_df = _attach_multisource_pathogen(m_df, iso3, flunet_map, ecdc_map, nhsn_map, us_uid=us_uid)
        updated[uid] = {**u, "clim": clim, "df": m_df}
    return updated


def run_global_multiscale_pipeline(
    force_refresh: bool = False,
    cfg: Optional[EngineConfig] = None,
    save_outputs: bool = True,
    fetch_live_nwp: bool = True,
    run_replays: bool = True,
    preloaded_ctx: Optional[Dict[str, Any]] = None,
    run_auxiliary_strata: bool = True,
) -> Dict[str, Any]:
    """Execute full 100%-weekly continuously updated multi-continent Log-NB2 Cross-Basis DLNM-BLUP validation."""
    cfg = cfg or EngineConfig()
    ctx = preloaded_ctx if preloaded_ctx is not None else preload_continuous_global_context(force_refresh=force_refresh, fetch_live_nwp=fetch_live_nwp)

    wb_demo, eu_sub_demo, us_sub_demo, ca_sub_demo = ctx["wb_demo"], ctx["eu_sub_demo"], ctx["us_sub_demo"], ctx["ca_sub_demo"]
    anchors = ctx["anchors"]
    sov_df, cdc_df, statcan_df, n2_df, n3_df = ctx["sov_df"], ctx["cdc_df"], ctx["statcan_df"], ctx["n2_df"], ctx["n3_df"]
    flu_df, ecdc_df, nhsn_df = ctx["flu_df"], ctx["ecdc_df"], ctx["nhsn_df"]
    flunet_map, ecdc_map, nhsn_map = ctx["flunet_map"], ctx["ecdc_map"], ctx["nhsn_map"]
    fc_recent, ens_map, st_cache = ctx["fc_recent"], ctx["ens_map"], ctx["st_cache"]

    iso2_to_iso3 = {m["iso2"]: iso3 for iso3, m in anchors["world"].items() if m.get("iso2")}
    iso2_to_iso3.update({"EL": "GRC", "GR": "GRC", "UK": "GBR", "GB": "GBR"})

    # Tier 1: Active Sovereign Weekly Countries (n=39) + Unfiltered Stale-Feed Sensitivity (n=41 incl. ISR, NZL)
    sov_units_active, sov_units_all, sov_65p_units, eu_85p_units = {}, {}, {}, {}
    for iso3, grp in sov_df.groupby("iso3"):
        meta = anchors["world"].get(iso3)
        if not meta:
            continue
        anc_use = meta["anchors"] if cfg.use_population_weighted_urban else meta["anchors"][:1]
        agg_res = aggregate_multi_metro_exposure(anc_use, st_cache, meta["lat"], "2023-10-01")
        if agg_res is None:
            continue
        agg_w, clim = agg_res
        base_entry = {
            "name": meta["name"], "country": str(iso3), "lat": meta["lat"], "lon": meta["lon"],
            "elev_m": float(meta["anchors"][0].get("station_elev_m", 50.0)),
            "top_cities": meta["top_cities"], "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 18.0), "clim": clim,
        }
        is_act = bool(grp["is_active_feed"].iloc[0]) if "is_active_feed" in grp.columns else True
        g_tot = grp[["time_key", "deaths_total"]].rename(columns={"deaths_total": "deaths"})
        m_df = _attach_multisource_pathogen(agg_w.merge(g_tot, on="time_key", how="inner").sort_values("date").reset_index(drop=True), str(iso3), flunet_map, ecdc_map, nhsn_map)
        if int(m_df["deaths"].notna().sum()) >= 120:
            sov_units_all[str(iso3)] = {**base_entry, "df": m_df}
            if is_act:
                sov_units_active[str(iso3)] = {**base_entry, "df": m_df}
        if is_act:
            g_65 = grp[["time_key", "deaths_65p"]].rename(columns={"deaths_65p": "deaths"}).dropna()
            if len(g_65) >= 120:
                m65 = _attach_multisource_pathogen(agg_w.merge(g_65, on="time_key", how="inner").sort_values("date").reset_index(drop=True), str(iso3), flunet_map, ecdc_map, nhsn_map)
                if int(m65["deaths"].notna().sum()) >= 120:
                    sov_65p_units[str(iso3)] = {**base_entry, "df": m65}
            g_85 = grp[["time_key", "deaths_85p"]].rename(columns={"deaths_85p": "deaths"}).dropna()
            if len(g_85) >= 120:
                m85 = _attach_multisource_pathogen(agg_w.merge(g_85, on="time_key", how="inner").sort_values("date").reset_index(drop=True), str(iso3), flunet_map, ecdc_map, nhsn_map)
                if int(m85["deaths"].notna().sum()) >= 120:
                    eu_85p_units[str(iso3)] = {**base_entry, "df": m85}

    # Tier 2A: Continental North America Sub-National States & Provinces (53 US CDC + 10 Canada StatCan = 63)
    na_units, us_pi_units, ca_65p_units, ca_85p_units = {}, {}, {}, {}
    na_anchors = {**anchors["us_states"], **anchors["ca_provinces"]}
    for uid, grp in cdc_df.groupby("unit_id"):
        meta = anchors["us_states"].get(uid)
        if not meta:
            continue
        anc_use = meta["anchors"] if cfg.use_population_weighted_urban else meta["anchors"][:1]
        agg_res = aggregate_multi_metro_exposure(anc_use, st_cache, meta["lat"], "2023-10-01")
        if agg_res is None:
            continue
        agg_w, clim = agg_res
        m_df = _attach_multisource_pathogen(agg_w.merge(grp[["time_key", "deaths", "pi_deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True), "USA", flunet_map, ecdc_map, nhsn_map, us_uid=str(uid))
        if int(m_df["deaths"].notna().sum()) < 120:
            continue
        na_units[str(uid)] = {
            "name": meta["name"], "country": "USA", "lat": meta["lat"], "lon": meta["lon"],
            "elev_m": float(meta["anchors"][0].get("station_elev_m", 50.0)),
            "top_cities": meta["top_cities"], "elderly_pct": us_sub_demo.get(str(uid), wb_demo.get("USA", {}).get("elderly_pct", 17.6)), "clim": clim, "df": m_df,
        }
        pi_df = m_df.copy()
        pi_df["deaths"] = pi_df["pi_deaths"]
        if int((pi_df["deaths"].fillna(0) > 0).sum()) >= 120:
            us_pi_units[str(uid)] = {**na_units[str(uid)], "df": pi_df}

    for uid, grp in statcan_df[statcan_df["unit_id"].str.startswith("CA-")].groupby("unit_id"):
        meta = anchors["ca_provinces"].get(str(uid))
        if not meta:
            continue
        anc_use = meta["anchors"] if cfg.use_population_weighted_urban else meta["anchors"][:1]
        agg_res = aggregate_multi_metro_exposure(anc_use, st_cache, meta["lat"], "2023-10-01")
        if agg_res is None:
            continue
        agg_w, clim = agg_res
        base_ca = {
            "name": meta["name"], "country": "CAN", "lat": meta["lat"], "lon": meta["lon"],
            "elev_m": float(meta["anchors"][0].get("station_elev_m", 50.0)),
            "top_cities": meta["top_cities"], "elderly_pct": ca_sub_demo.get(str(uid), wb_demo.get("CAN", {}).get("elderly_pct", 19.3)), "clim": clim,
        }
        m_df = _attach_multisource_pathogen(agg_w.merge(grp[["time_key", "deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True), "CAN", flunet_map, ecdc_map, nhsn_map)
        if int(m_df["deaths"].notna().sum()) >= 120:
            na_units[str(uid)] = {**base_ca, "df": m_df}
        g65 = grp[["time_key", "deaths_65p"]].rename(columns={"deaths_65p": "deaths"}).dropna()
        if len(g65) >= 120:
            m65 = _attach_multisource_pathogen(agg_w.merge(g65, on="time_key", how="inner").sort_values("date").reset_index(drop=True), "CAN", flunet_map, ecdc_map, nhsn_map)
            if int(m65["deaths"].notna().sum()) >= 120:
                ca_65p_units[str(uid)] = {**base_ca, "df": m65}
        g85 = grp[["time_key", "deaths_85p"]].rename(columns={"deaths_85p": "deaths"}).dropna()
        if len(g85) >= 120:
            m85 = _attach_multisource_pathogen(agg_w.merge(g85, on="time_key", how="inner").sort_values("date").reset_index(drop=True), "CAN", flunet_map, ecdc_map, nhsn_map)
            if int(m85["deaths"].notna().sum()) >= 120:
                ca_85p_units[str(uid)] = {**base_ca, "df": m85}

    # Tier 2B & Tier 3: Pan-European NUTS-2 Provinces & Fine NUTS-3 Districts (true sub-national Eurostat demography!)
    nuts2_units, nuts3_units = {}, {}
    for df_eu, anc_eu, out_d in [(n2_df, anchors["nuts2"], nuts2_units), (n3_df, anchors["nuts3"], nuts3_units)]:
        for nid, grp in df_eu.groupby("geo"):
            meta = anc_eu.get(nid)
            if not meta:
                continue
            anc_use = meta["anchors"] if cfg.use_population_weighted_urban else meta["anchors"][:1]
            agg_res = aggregate_multi_metro_exposure(anc_use, st_cache, meta["lat"], "2023-10-01")
            if agg_res is None:
                continue
            agg_w, clim = agg_res
            iso3 = iso2_to_iso3.get(meta["country_iso2"], meta["country_iso2"])
            m_df = _attach_multisource_pathogen(agg_w.merge(grp.rename(columns={"time_str": "time_key"})[["time_key", "deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True), iso3, flunet_map, ecdc_map, nhsn_map)
            if int(m_df["deaths"].notna().sum()) < 120:
                continue
            el_pct = eu_sub_demo.get(str(nid), eu_sub_demo.get(str(nid)[:4], wb_demo.get(iso3, {}).get("elderly_pct", 20.5)))
            out_d[str(nid)] = {
                "name": meta["name"], "country": meta["country_iso2"], "iso3": iso3, "lat": meta["lat"], "lon": meta["lon"],
                "elev_m": float(meta["anchors"][0].get("station_elev_m", 50.0)),
                "top_cities": meta["top_cities"], "elderly_pct": float(el_pct), "clim": clim, "df": m_df,
            }

    # Estimate mortality-derived empirical MMT & MMP via 3-df B-spline + Matrix BLUP and re-center cold exposure
    sov_units_active = _recenter_cohort_to_empirical_mmt(sov_units_active, anchors["world"], st_cache, flunet_map, ecdc_map, nhsn_map, "2023-10-01", cfg)
    na_units = _recenter_cohort_to_empirical_mmt(na_units, na_anchors, st_cache, flunet_map, ecdc_map, nhsn_map, "2023-10-01", cfg)
    nuts2_units = _recenter_cohort_to_empirical_mmt(nuts2_units, anchors["nuts2"], st_cache, flunet_map, ecdc_map, nhsn_map, "2023-10-01", cfg)
    nuts3_units = _recenter_cohort_to_empirical_mmt(nuts3_units, anchors["nuts3"], st_cache, flunet_map, ecdc_map, nhsn_map, "2023-10-01", cfg)

    res_sov = _evaluate_cohort(sov_units_active, "2023-10-01", "2022-05-01", "2023-11-15", "Tier 1: Active Intercontinental Sovereign Weekly Countries (OECD + Eurostat + CDC + StatCan)", cfg, lag_pub_periods=4, lag_pathogen=2)
    res_na = _evaluate_cohort(na_units, "2023-10-01", "2022-05-01", "2023-11-15", "Tier 2A: Continental North America Sub-National States & Provinces (53 US CDC + 10 Canada StatCan)", cfg, lag_pub_periods=3, lag_pathogen=2)
    res_nuts2 = _evaluate_cohort(nuts2_units, "2023-10-01", "2022-05-01", "2023-11-15", "Tier 2B: Pan-European Sub-National NUTS-2 Provinces", cfg, lag_pub_periods=4, lag_pathogen=2)
    res_nuts3 = _evaluate_cohort(nuts3_units, "2023-10-01", "2022-05-01", "2023-11-15", "Tier 3: Pan-European Fine Sub-National NUTS-3 Districts", cfg, lag_pub_periods=4, lag_pathogen=2)

    cfg_nobench = EngineConfig(
        cfg.use_population_weighted_urban, cfg.use_loglink_nb2, cfg.use_biophysical_qv2m_shock,
        cfg.use_walkforward_preseason_anchor, cfg.use_multivariate_blup, cfg.use_nb2_conformal_calibration,
        cfg.use_multisource_pathogens, False,
    )
    if run_auxiliary_strata:
        res_sov_all = _evaluate_cohort(sov_units_all, "2023-10-01", "2022-05-01", "2023-11-15", "Unfiltered Sovereign Sensitivity (incl. Stalled Feeds)", cfg_nobench, lag_pub_periods=4, lag_pathogen=2)
        stale_ids = sorted(set(res_sov_all["per_unit"].keys()) - set(res_sov["per_unit"].keys()))
        res_sov["stale_feed_sensitivity"] = {
            "n_unfiltered": res_sov_all["n_units"],
            "stalled_countries": stale_ids,
            "unfiltered_mean_crpss_pct": res_sov_all["summary"].get("mean_crpss_pct"),
            "unfiltered_median_crpss_pct": res_sov_all["summary"].get("median_crpss_pct"),
            "stalled_per_unit": {k: res_sov_all["per_unit"][k] for k in stale_ids},
        }
        res_sov_65p = _evaluate_cohort(sov_65p_units, "2023-10-01", "2022-05-01", "2023-11-15", "Intercontinental Sovereign Elderly >= 65y", cfg_nobench, lag_pub_periods=4, lag_pathogen=2)
        res_ca_65p = _evaluate_cohort(ca_65p_units, "2023-10-01", "2022-05-01", "2023-11-15", "Canada Provincial Elderly >= 65y (StatCan)", cfg_nobench, lag_pub_periods=4, lag_pathogen=2)
        res_ca_85p = _evaluate_cohort(ca_85p_units, "2023-10-01", "2022-05-01", "2023-11-15", "Canada Provincial Oldest-Old >= 85y (StatCan)", cfg_nobench, lag_pub_periods=4, lag_pathogen=2)
        res_eu_85p = _evaluate_cohort(eu_85p_units, "2023-10-01", "2022-05-01", "2023-11-15", "European Oldest-Old >= 85y (Eurostat)", cfg_nobench, lag_pub_periods=4, lag_pathogen=2)
        res_us_pi = _evaluate_cohort(us_pi_units, "2023-10-01", "2022-05-01", "2023-11-15", "US Jurisdictions Pneumonia & Influenza (P&I)", cfg_nobench, lag_pub_periods=3, lag_pathogen=2)
        rr_curves = _compute_dlnm_rr_curves_by_zone({**sov_units_active, **na_units, **nuts2_units}, {**res_sov["_fitted_models"], **res_na["_fitted_models"], **res_nuts2["_fitted_models"]})
    else:
        empty_r = {"n_units": 0, "summary": {}, "per_unit": {}, "_fitted_models": {}}
        res_sov_all = res_sov_65p = res_ca_65p = res_ca_85p = res_eu_85p = res_us_pi = empty_r
        rr_curves = {}

    if run_replays:
        rt_sov = run_international_realtime_2week_replay(sov_units_active, res_sov["_fitted_models"], "2023-11-15", lag_pub_weeks=4, label="Sovereign Weekly", ens_map=ens_map)
        rt_na = run_international_realtime_2week_replay(na_units, res_na["_fitted_models"], "2023-11-15", lag_pub_weeks=3, label="North America (US + Canada)", ens_map=ens_map)
        rt_eu2 = run_international_realtime_2week_replay(nuts2_units, res_nuts2["_fitted_models"], "2023-11-15", lag_pub_weeks=4, label="Europe NUTS-2 Provinces", ens_map=ens_map)
        rt_eu3 = run_international_realtime_2week_replay(nuts3_units, res_nuts3["_fitted_models"], "2023-11-15", lag_pub_weeks=4, label="Europe NUTS-3 Districts", ens_map=ens_map)
        noaa_archived = run_noaa_gfsmex_archived_nwp_verification(na_units, res_na["_fitted_models"], ctx["gfsmex_df"], "2023-11-15")
        loco_transfer = run_zero_shot_loco_transfer(sov_units_active, "2023-10-01", "2023-11-15")
        cams_sens = run_cams_pm25_inversion_sensitivity(sov_units_active, na_units, ctx["cams_df"], "2023-10-01", "2023-11-15")
    else:
        rt_sov = rt_na = rt_eu2 = rt_eu3 = {"horizons": {}}
        noaa_archived, loco_transfer, cams_sens = {"horizons": {}}, {}, {}

    live_state: Dict[str, Any] = {"generated_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")}
    if fetch_live_nwp:
        live_state["world"] = _build_live_cards_ensemble(res_sov, res_sov["_fitted_models"], ens_map, fc_recent, "OECD/Eurostat/CDC/StatCan | ECDC/FluNet -2w")
        live_state["us_states"] = _build_live_cards_ensemble(res_na, res_na["_fitted_models"], ens_map, fc_recent, "CDC NCHS/StatCan -3w | NHSN/FluNet -2w")
        live_state["europe_nuts2"] = _build_live_cards_ensemble(res_nuts2, res_nuts2["_fitted_models"], ens_map, fc_recent, "Eurostat -4w | ECDC ERVISS -2w")
        live_state["sample_51m_plumes"] = {
            uid: live_state["us_states"].get(uid) or live_state["europe_nuts2"].get(uid) or live_state["world"].get(uid)
            for uid in ("US-NY", "CA-ON", "ES30", "SE11", "AUS", "CHL")
            if (uid in live_state["us_states"] or uid in live_state["europe_nuts2"] or uid in live_state["world"])
        }

    for r_obj in (res_sov, res_sov_all, res_na, res_nuts2, res_nuts3, res_sov_65p, res_ca_65p, res_ca_85p, res_eu_85p, res_us_pi):
        r_obj.pop("_fitted_models", None)

    val_payload = {
        "generated_at": live_state["generated_at"],
        "data_freshness": {
            "all_cohorts_weekly": True,
            "world_mortality_csv_removed": True,
            "n_unique_wmo_stations_fused": int(sum(1 for v in st_cache.values() if v is not None)),
            "n_nasa_power_merra2_cells": int(ctx.get("n_nasa_cells", 0)),
            "n_eurostat_subnational_demo_regions": len(eu_sub_demo),
            "n_us_state_elderly_indices": len(us_sub_demo),
            "n_canadian_provinces": int(sum(1 for k in res_na["per_unit"] if k.startswith("CA-"))),
            "oecd_eu_latest_week": str(sov_df["time_key"].max()),
            "statcan_latest_week": str(statcan_df.loc[~statcan_df["is_provisional"], "time_key"].max()) if not statcan_df.empty else "N/A",
            "us_cdc_mortality_range": f"{int(cdc_df['year'].min())} - {str(cdc_df.loc[~cdc_df['is_provisional'], 'end_date'].max().date())}",
            "us_cdc_nhsn_latest_week": str(nhsn_df["time_key"].max()) if not nhsn_df.empty else "N/A",
            "ecdc_erviss_latest_week": str(ecdc_df["time_key"].max()) if not ecdc_df.empty else "N/A",
            "who_flunet_countries": int(flu_df["COUNTRY_CODE"].nunique()),
            "who_flunet_latest_week": str(flu_df["time_key"].max()),
            "noaa_gfsmex_archived_nwp_hubs": int(ctx["gfsmex_df"]["unit_id"].nunique()) if not ctx["gfsmex_df"].empty else 0,
            "cams_pm25_urban_hubs": int(ctx["cams_df"]["unit_id"].nunique()) if not ctx["cams_df"].empty else 0,
        },
        "tier1_global_weekly": res_sov,
        "tier2a_us_states": res_na,
        "tier2b_europe_nuts2": res_nuts2,
        "tier3_europe_nuts3_districts": res_nuts3,
        "vulnerable_strata": {
            "sovereign_all_age": res_sov["summary"],
            "sovereign_age_65p": res_sov_65p["summary"],
            "canada_provinces_age_65p": res_ca_65p["summary"],
            "canada_provinces_age_85p": res_ca_85p["summary"],
            "europe_age_85p": res_eu_85p["summary"],
            "us_all_cause": res_na["summary"],
            "us_pneumonia_influenza": res_us_pi["summary"],
            "n_sovereign_65p": res_sov_65p["n_units"],
            "n_ca_65p": res_ca_65p["n_units"],
            "n_ca_85p": res_ca_85p["n_units"],
            "n_eu_85p": res_eu_85p["n_units"],
            "n_us_pi": res_us_pi["n_units"],
        },
        "zero_shot_loco_transfer": loco_transfer,
        "noaa_gfsmex_archived_nwp": noaa_archived,
        "cams_pm25_sensitivity": cams_sens,
        "realtime_2week_replays": {
            "sovereign_weekly": rt_sov,
            "us_states": rt_na,
            "europe_nuts2": rt_eu2,
            "europe_nuts3_districts": rt_eu3,
        },
        "dlnm_rr_curves_by_zone": rr_curves,
    }
    if save_outputs:
        GLOBAL_VAL_PATH.write_text(json.dumps(val_payload, ensure_ascii=False), encoding="utf-8")
        if fetch_live_nwp:
            GLOBAL_LIVE_PATH.write_text(json.dumps(live_state, ensure_ascii=False), encoding="utf-8")
    return val_payload
