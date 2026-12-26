"""Unified country-agnostic multi-resolution Log-NB2 Cross-Basis DLNM + Multivariate BLUP engine for ARTIC.

Implements:
- 100% continuously updated zero-key weekly data spine (OECD SDMX + Eurostat + US CDC/NCHS 2014 - 2026)
- GeoNames cities15000 population-weighted multi-metro exposure (zero geometric polygon centroids)
- Uninterrupted daily physical meteorology fused with NASA POWER MERRA-2 Specific Humidity (QV2M, g/kg)
- Daily-first causal smooth lag convolution (acute 0-6d, delayed 2-18d, extended 8-26d, harvesting 18-35d)
- Biophysical predictors: sub-MMT cold, 21d cold-snap acclimatization shock, Shaman-Kohn dry-cold QV2M deficit
- Multiplicative Log-Link Penalized Poisson/NB2 Newton-IRLS regression with exact clean-mean baseline alignment
- Second-stage Multivariate Empirical-Bayes BLUP meta-regression over continuous climate & demographic modifiers
- Multi-source causal respiratory surveillance (US CDC NHSN state hospitalizations, ECDC ERVISS, WHO FluNet)
  plus Cold x Pathogen multiplicative synergy and automatic Stage-1 Pure-Biophysical failover
- Cold-season NB2 quadratic variance + lower-bounded finite-sample split-conformal PIs (native NB2 tail probs)
- 5-model head-to-head benchmark (EuroMOMO-Serfling, Causal State-Space, Forecaster.health-style Pure-Temp
  DLNM-BLUP, Gradient-Boosted Trees ML, ARTIC v1.0.0) with 1,000x unit-bootstrap 95% CIs & paired p-values
- 51-member ECMWF IFS 0.25 deg 14-day ensemble (Tmean, Tmin, Tdew -> QV2M) Law-of-Total-Variance propagation
"""

from dataclasses import dataclass
import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from scipy.special import erf
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.data_sources import (
    build_population_weighted_urban_anchors,
    dewpoint_to_qv2m_gkg,
    fetch_ecdc_erviss_weekly,
    fetch_eurostat_nuts2,
    fetch_eurostat_nuts3,
    fetch_geonames_cities15000,
    fetch_gisco_boundaries,
    fetch_meteostat_station_catalog,
    fetch_oecd_eu_sovereign_weekly,
    fetch_openmeteo_ecmwf_ensemble_batch,
    fetch_openmeteo_recent_and_forecast_batch,
    fetch_us_cdc_nhsn_respiratory_weekly,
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


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score (Gneiting & Raftery, JASA 2007) for N(mu, sigma^2)."""
    sig = np.maximum(np.asarray(sigma, dtype=float), 1e-4)
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sig
    return sig * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - 1.0 / math.sqrt(math.pi))


def crpss_score(
    y: np.ndarray,
    mu_model: np.ndarray,
    sig_model: np.ndarray,
    mu_base: np.ndarray,
    sig_base: np.ndarray,
) -> float:
    """Continuous Ranked Probability Skill Score (%) vs seasonal Serfling predictive density."""
    c_mod = float(np.mean(crps_gaussian(y, mu_model, sig_model)))
    c_bas = float(np.mean(crps_gaussian(y, mu_base, sig_base)))
    if c_bas <= 1e-9:
        return 0.0
    return float(100.0 * (1.0 - c_mod / c_bas))


def brier_skill_score(y_bin: np.ndarray, prob: np.ndarray) -> Tuple[float, float]:
    """Return (Brier Score, Brier Skill Score) against sample climatology base rate."""
    yb = np.asarray(y_bin, dtype=float)
    pr = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    bs = float(np.mean((pr - yb) ** 2))
    p_bar = float(np.mean(yb))
    bs_clim = p_bar * (1.0 - p_bar)
    bss = 1.0 - bs / bs_clim if bs_clim > 1e-6 else 0.0
    return bs, float(bss)


def _bootstrap_paired_ci_p(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Non-parametric unit bootstrap 95% CI and two-sided p-value testing H0: mean(vals) == 0."""
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        m = float(np.mean(arr)) if n else 0.0
        return {"mean": round(m, 2), "ci95": [round(m, 2), round(m, 2)], "p_value": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_two = 2.0 * min(float(np.mean(means <= 0.0)), float(np.mean(means >= 0.0)))
    return {
        "mean": round(float(np.mean(arr)), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "p_value": float(max(p_two, 1.0 / n_boot)),
    }


def bioclimatic_zone(
    lat: float,
    winter_tmean_c: float,
    annual_prcp_mm: float = 700.0,
    mmt_c: Optional[float] = None,
) -> str:
    """Classify any global/US/European region into 6 objective bioclimatic regimes (with maritime oceanity rule)."""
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
    """Assign each date to a discrete winter season year (NH: Oct Y .. Sep Y+1 -> Y+1; SH: Y -> Y)."""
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


def aggregate_multi_metro_exposure(
    anchor_list: List[Dict[str, Any]],
    st_cache: Dict[str, Optional[pd.DataFrame]],
    lat: float,
    train_cutoff_str: str,
) -> Optional[Tuple[pd.DataFrame, Dict[str, float]]]:
    """Compute daily biophysical cold + humidity + 21d shock features AT EACH URBAN STATION first,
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
    ]
    per_metro_dfs = []
    mmt_acc, p25_acc, p08_acc, win_acc, prcp_acc, q35_acc, t_iqr_acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    cutoff_ts = pd.Timestamp(train_cutoff_str)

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

        mmt_c = float(np.nanpercentile(tavg[tr_w], 68))
        p25_tmin = float(np.nanpercentile(tmin[tr_w], 25))
        p08_tmin = float(np.nanpercentile(tmin[tr_w], 8))
        if p08_tmin >= p25_tmin - 0.5:
            p08_tmin = p25_tmin - 1.5
        t_iqr = float(np.nanpercentile(tavg[tr_w], 75) - np.nanpercentile(tavg[tr_w], 25))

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

        # Daily biophysical stress components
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
        "p25_tmin_c": round(p25_acc, 2),
        "p08_tmin_c": round(p08_acc, 2),
        "winter_tmean_c": round(win_acc, 2),
        "t_iqr_c": round(t_iqr_acc, 2),
        "q35_gkg": round(q35_acc, 2),
        "annual_prcp_mm": round(prcp_acc, 1),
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
    """Estimate Negative Binomial (NB2) variance params Var(Y) = phi*mu + alpha*mu^2 (or legacy clipped QP)."""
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
        # log1p damping absorbs post-2024 mandatory hospital testing volume jumps without muting acute wave timing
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
        # Exact Poisson weighted mean alignment eliminates E[exp(log y)] Jensen downward bias in small districts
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


def _fit_unit_lognb2_dlnm(
    df_p: pd.DataFrame,
    lat: float,
    train_mask: np.ndarray,
    cfg: EngineConfig,
    ridge_lambda: float = 4.5,
    ar_alpha: float = 0.0,
    blup_shrink_w: Optional[np.ndarray] = None,
    blup_prior_std: Optional[np.ndarray] = None,
    season_start_ts: Optional[pd.Timestamp] = None,
    lag_pub_periods: int = 2,
    use_bio_override: Optional[bool] = None,
    use_pathogen_override: Optional[bool] = None,
    use_blup_override: Optional[bool] = None,
    lag_pathogen: int = 2,
) -> Dict[str, Any]:
    """Fit single-unit multiplicative Log-Link Penalized Poisson/NB2 DLNM (or legacy additive mode for Cycle 0)."""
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
        # 4-iteration Joint Penalized Log-Link Poisson/NB2 IRLS:
        # Unconstrained seasonal harmonics H + Non-negative biophysical/pathogen cross-basis X_std
        # Eliminates winter-peak double counting that occurs when nnls(X >= 0) is stacked atop a full harmonic!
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

        # Center X_tr_std inside the unit so harmonics capture average level while X captures cold/pathogen deviations
        # Keep non-negative X_std for interpretable counterfactual RR(T >= MMT) = 1.0, evaluated jointly with H!
        x_sc_mat = X_tr_std
        # Properly scaled dimensionless L2 penalty relative to O(N_weeks) Poisson deviance (prevents 1.5x peak overshoot)
        lam_x = max(float(ridge_lambda) * 4.0, 24.0)
        pen_diag = np.concatenate([[0.0, 2.5, 0.15, 0.15, 0.15, 0.15], np.full(p, lam_x, dtype=float)])
        log_b_init = np.log(np.maximum(b_tr, 0.5))
        bh_init, *_ = np.linalg.lstsq(H_tr * np.sqrt(w_rec)[:, None], log_b_init * np.sqrt(w_rec), rcond=None)
        z0 = np.concatenate([bh_init, np.zeros(p, dtype=float)])
        bounds = [(None, None)] * 6 + [(0.0, 0.25)] * p

        Z_tr = np.hstack([H_tr, x_sc_mat])
        # Poisson deviance normalized by sum(w_rec * b_tr) -> scale-invariant across 30-death districts & 60k-death USA
        w_dev = w_rec / max(b_mean_tr, 1.0)

        def _obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = np.clip(Z_tr @ params, -0.7, 13.0)
            mu = np.exp(eta)
            # Normalized Poisson negative log-likelihood + ridge penalty
            nll = float(np.sum(w_dev * (mu - y_tr * eta)))
            pen = 0.5 * float(np.sum(pen_diag * (params ** 2)))
            grad = Z_tr.T @ (w_dev * (mu - y_tr)) + pen_diag * params
            return nll + pen, grad

        res_opt = minimize(_obj_and_grad, z0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40, "ftol": 1e-6})
        bh_joint = res_opt.x[:6]
        theta_std = np.maximum(0.0, res_opt.x[6:])

        # Align joint model baseline cleanly to marginal training distribution, THEN apply pre-season anchor gamma_pre identically to baseline!
        mu_tr_raw = np.exp(np.clip(Z_tr @ np.concatenate([bh_joint, theta_std]), -0.7, 13.0))
        num_jt = float(np.sum(w_rec * y_tr))
        den_jt = float(np.sum(w_rec * mu_tr_raw))
        al_jt = (num_jt / den_jt) if (den_jt > 1e-6 and num_jt > 0.0) else 1.0
        b_cf_unanc = np.exp(np.clip(H_all @ bh_joint, -0.7, 13.0)) * al_jt

        # Compute true NB2 Fisher sampling variance for Stage-2 Multivariate BLUP (strictly scales as 1 / N_deaths!)
        mu_p0 = np.maximum(0.5, b_cf_unanc[tr_base] * np.exp(np.clip(x_sc_mat @ theta_std, 0.0, 1.4)))
        phi0, alp0 = _estimate_nb2_params(y_tr, mu_p0, True)
        fish_eff = (mu_p0 / max(phi0, 1.0)) * w_rec
        info_diag = np.sum((x_sc_mat[:, :n_bio_cols] ** 2) * fish_eff[:, None], axis=0)
        var_beta_bio = 1.0 / np.maximum(info_diag, 0.5)

        theta_eff = theta_std.copy()
        if use_blup and blup_shrink_w is not None and blup_prior_std is not None and len(blup_prior_std) == n_bio_cols:
            bw_s = np.clip(blup_shrink_w[:n_bio_cols], 0.0, 0.72)
            theta_eff[:n_bio_cols] = (1.0 - bw_s) * theta_std[:n_bio_cols] + bw_s * np.maximum(0.0, blup_prior_std[:n_bio_cols])

        eta_bio = np.clip(X_std[:, :n_bio_cols] @ theta_eff[:n_bio_cols], 0.0, 1.2)
        eta_all_pos = np.clip(X_std @ theta_eff, 0.0, 1.4)
        eta_path = eta_all_pos - eta_bio

        # Wave-trimmed clean_m alignment eliminates Summer 2022 BA.5 intercept inflation, paired with joint pre-season median anchor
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

        # Orthogonal sign-constrained frailty harvesting & mild-winter relief (<= 0)
        W_tr = W[tr_base]
        w_sc = np.maximum(np.std(W_tr, axis=0), 1e-4)
        W_std = W / w_sc
        mu_pos_tr = b_cf_al[tr_base] * np.exp(eta_all_pos[tr_base])
        z_rem = (y_tr - mu_pos_tr) / np.maximum(mu_pos_tr, 0.5)
        sqw_h = np.sqrt(np.maximum(w_rec * (mu_pos_tr / b_mean_tr), 1e-4))
        bw_std, _ = nnls(
            np.vstack([W_std[tr_base] * sqw_h[:, None], math.sqrt(max(18.0, 3.0 * lam_x)) * np.eye(W.shape[1])]),
            np.concatenate([z_rem * sqw_h, np.zeros(W.shape[1])]),
        )
        eta_harv = np.clip(W_std @ bw_std, -0.35, 0.0)
        eta_dlnm = np.clip(eta_all_pos + eta_harv, -0.6, 1.4)
        pred_dlnm = np.maximum(0.5, b_cf_al * np.exp(eta_dlnm))

        # Strictly causal state-space log-innovation xi_{r,t} using only consolidated lags <= t - lag_pub_periods
        xi_off = np.zeros(n, dtype=float)
        if ar_alpha > 0.0:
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
        # Legacy additive clipped-QP baseline (Cycle 0 ablation anchor only)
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
        var_beta_bio = np.full(n_bio_cols, 1.0, dtype=float)
        mode_log = False

    tr_var_m = (tr_base & is_cold) if (cfg.use_nb2_conformal_calibration and int((tr_base & is_cold).sum()) >= 12) else tr_base
    phi_base, alpha_base = _estimate_nb2_params(y[tr_var_m], baseline[tr_var_m], cfg.use_nb2_conformal_calibration)
    phi_mod, alpha_mod = _estimate_nb2_params(y[tr_var_m], pred[tr_var_m], cfg.use_nb2_conformal_calibration)
    sig_base = np.sqrt(phi_base * np.maximum(baseline, 1.0) + alpha_base * (np.maximum(baseline, 1.0) ** 2))
    sig_mod = np.sqrt(phi_mod * np.maximum(pred, 1.0) + alpha_mod * (np.maximum(pred, 1.0) ** 2))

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
        "is_cold": is_cold,
        "tr_base": tr_base,
        "tr_cold": tr_cold,
        "phi_mod": phi_mod,
        "alpha_mod": alpha_mod,
        "p_base_tr": p_base_tr,
        "n_tr_cold": int(tr_cold.sum()),
        "theta_bio_std": theta_eff[:n_bio_cols],
        "var_beta_bio": var_beta_bio,
        "col_sc": col_sc,
        "coef_raw": coef_raw,
        "n_bio_cols": n_bio_cols,
        "bw_raw": bw_raw,
        "gamma_pre": gamma_pre,
    }


def _fit_multivariate_blup_meta(
    uids: List[str],
    meta_feats: np.ndarray,
    betas_mat: np.ndarray,
    vars_mat: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    """Second-stage Multivariate Empirical-Bayes BLUP meta-regression over continuous climate & demographic modifiers."""
    R, p_c = betas_mat.shape
    if R < 4:
        return {}
    # Standardize continuous meta-predictors [1, z(T_win), z(T_iqr), z(%65+)]
    m_raw = np.nan_to_num(meta_feats, nan=0.0)
    mu_m = np.mean(m_raw, axis=0)
    sd_m = np.maximum(np.std(m_raw, axis=0), 1e-4)
    M = np.column_stack([np.ones(R), (m_raw - mu_m) / sd_m])
    q_m = M.shape[1]
    reg_m = 0.5 * np.eye(q_m)
    reg_m[0, 0] = 1e-4

    prior_mat = np.zeros((R, p_c), dtype=float)
    shrink_mat = np.zeros((R, p_c), dtype=float)
    gamma_meta = np.zeros((q_m, p_c), dtype=float)
    tau2_vec = np.zeros(p_c, dtype=float)

    for j in range(p_c):
        bj = np.maximum(0.0, betas_mat[:, j])
        vj = np.maximum(vars_mat[:, j], 1e-4)
        tau2 = float(max(1e-4, np.var(bj) - np.median(vj)))
        gamma_j = np.zeros(q_m, dtype=float)
        for _ in range(3):
            wj = 1.0 / (vj + tau2)
            MW = M.T * wj[None, :]
            gamma_j = np.linalg.solve(MW @ M + reg_m, MW @ bj)
            res = bj - (M @ gamma_j)
            w_var = float(np.sum(wj * (res ** 2)) / max(np.sum(wj), 1e-6))
            # Floor between-region heterogeneity at 0.0005 so massive nations (var ~ 1e-5) get ~0.02 shrinkage while tiny districts (var ~ 0.002) get ~0.72!
            tau2 = float(np.clip(w_var - float(np.median(vj)), 5e-4, 0.25))
        pred_j = np.maximum(0.0, M @ gamma_j)
        prior_mat[:, j] = pred_j
        shrink_mat[:, j] = np.clip(vj / (vj + tau2), 0.0, 0.72)
        gamma_meta[:, j] = gamma_j
        tau2_vec[j] = tau2

    return {
        uid: {
            "blup_prior_std": prior_mat[i],
            "blup_shrink_w": shrink_mat[i],
        }
        for i, uid in enumerate(uids)
    }


def _compute_prob_and_pit(
    y: np.ndarray,
    baseline: np.ndarray,
    pred: np.ndarray,
    sig_mod: np.ndarray,
    p_base_tr: float,
    n_tr_cold: int,
    use_eb_prob: bool,
    thresh_rel: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    thresh = (1.0 + thresh_rel) * baseline
    # Gauss-Markov conditional mean shrinkage toward baseline avoids plug-in tail overconfidence
    mu_post = baseline + 0.68 * (pred - baseline)
    p_raw = 1.0 - _norm_cdf((thresh - mu_post) / np.maximum(sig_mod, 1e-4))
    if use_eb_prob:
        eta = 0.8 / (max(n_tr_cold, 1) + 0.8)
        prob = (1.0 - eta) * p_raw + eta * p_base_tr
    else:
        prob = p_raw
    pit = _norm_cdf((y - pred) / np.maximum(sig_mod, 1e-4))
    return np.clip(prob, 0.0, 1.0), np.clip(pit, 0.0, 1.0)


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
    """Chronological Training -> Blocked Inner-CV -> Multivariate BLUP -> Blind Holdout + 5-Model Benchmark + 1,000x Bootstrap."""
    # Pass 1: First-stage fits strictly on < train_cutoff to build continuous Multivariate BLUP meta-regression
    p1_uids, p1_meta, p1_betas, p1_vars = [], [], [], []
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
        p1_vars.append(fit0["var_beta_bio"])

    blup_map = (
        _fit_multivariate_blup_meta(p1_uids, np.asarray(p1_meta), np.vstack(p1_betas), np.vstack(p1_vars))
        if (cfg.use_multivariate_blup and cfg.use_loglink_nb2 and len(p1_uids) >= 4)
        else {}
    )

    # Also build pure-temperature BLUP map (Forecaster.health analogue: Temp-only cross-basis + BLUP, zero QV2M/shock/pathogens/AR)
    pt_blup_map: Dict[str, Dict[str, Any]] = {}
    if cfg.run_competing_benchmarks:
        pt_uids, pt_meta, pt_betas, pt_vars = [], [], [], []
        cfg_pt = EngineConfig(
            use_population_weighted_urban=True,
            use_loglink_nb2=True,
            use_biophysical_qv2m_shock=False,
            use_walkforward_preseason_anchor=True,
            use_multivariate_blup=True,
            use_nb2_conformal_calibration=True,
            use_multisource_pathogens=False,
        )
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
            pt_vars.append(f_pt0["var_beta_bio"])
        pt_blup_map = _fit_multivariate_blup_meta(pt_uids, np.asarray(pt_meta), np.vstack(pt_betas), np.vstack(pt_vars)) if len(pt_uids) >= 4 else {}

    lam_grid = [8.0, 20.0, 48.0] if cfg.use_loglink_nb2 else [2.5, 7.5, 22.0]
    ar_grid = [0.0, 0.25, 0.40]

    per_unit: Dict[str, Dict[str, Any]] = {}
    all_y_bin, all_prob, all_prob_s1, all_pit = [], [], [], []
    rep_examples: Dict[str, Dict[str, Any]] = {}
    fitted_models: Dict[str, Dict[str, Any]] = {}

    n_train_obs_total, n_inner_obs_total, n_test_obs_total = 0, 0, 0
    tr_rmse_artic, inner_rmse_artic, te_rmse_artic = [], [], []
    te_rmse_ar, te_crpss_ar = [], []
    te_rmse_ptblup, te_crpss_ptblup = [], []
    te_rmse_gbr, tr_rmse_gbr, te_crpss_gbr = [], [], []
    expl_var_list = []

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
        b_sw = b_info["blup_shrink_w"] if b_info else None
        b_pr = b_info["blup_prior_std"] if b_info else None
        mean_cnt = float(np.nanmean(y[outer_tr0]))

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
        kappa_mod = 1.08
        kappa_base = 1.08
        in_skill_best = 0.0

        if int(in_tr.sum()) >= 28 and int(in_va.sum()) >= 5:
            best_sc = float("inf")
            best_in_fit = None
            in_s_start = pd.Timestamp(dt[in_va][0])
            for lam in lam_grid:
                for ar_a in ar_grid:
                    f_in = _fit_unit_lognb2_dlnm(
                        df_p, u["lat"], in_tr, cfg,
                        ridge_lambda=lam, ar_alpha=ar_a,
                        blup_shrink_w=b_sw, blup_prior_std=b_pr,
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
                    kappa_mod = float(np.clip((n_oof * k_m_raw + 6.0 * 1.02) / (n_oof + 6.0), 0.92, 2.40))
                    kappa_base = float(np.clip((n_oof * k_b_raw + 6.0 * 1.02) / (n_oof + 6.0), 0.92, 2.40))

        lam_b, ar_b = best_cfg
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
        pit_out = np.zeros(n, dtype=float)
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
                    blup_shrink_w=b_sw, blup_prior_std=b_pr,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
                )
                f_unp = _fit_unit_lognb2_dlnm(
                    df_p, u["lat"], s_tr, cfg, ridge_lambda=lam_b, ar_alpha=ar_b,
                    use_blup_override=False,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
                )
                f_s1 = _fit_unit_lognb2_dlnm(
                    df_p, u["lat"], s_tr, cfg, ridge_lambda=lam_b, ar_alpha=0.0,
                    blup_shrink_w=b_sw, blup_prior_std=b_pr,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_periods,
                    use_pathogen_override=False, lag_pathogen=lag_pathogen,
                )
                last_fit_eb = f_eb
                sm_eb, sb_eb = kappa_mod * f_eb["sig_mod"], kappa_base * f_eb["sig_base"]
                sm_unp, sm_s1 = kappa_mod * f_unp["sig_mod"], kappa_mod * f_s1["sig_mod"]
                p_eb, _ = _compute_prob_and_pit(y, f_eb["baseline"], f_eb["pred"], f_eb["sig_mod"], f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration)
                _, pit_eb = _compute_prob_and_pit(y, f_eb["baseline"], f_eb["pred"], sm_eb, f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration)
                p_s1, _ = _compute_prob_and_pit(y, f_s1["baseline"], f_s1["pred"], f_s1["sig_mod"], f_s1["p_base_tr"], f_s1["n_tr_cold"], cfg.use_nb2_conformal_calibration)

                base_out[s_mask], pred_out[s_mask] = f_eb["baseline"][s_mask], f_eb["pred"][s_mask]
                pred_unp_out[s_mask], pred_s1_out[s_mask] = f_unp["pred"][s_mask], f_s1["pred"][s_mask]
                sig_base_out[s_mask], sig_mod_out[s_mask] = sb_eb[s_mask], sm_eb[s_mask]
                sig_unp_out[s_mask], sig_s1_out[s_mask] = sm_unp[s_mask], sm_s1[s_mask]
                prob_out[s_mask], prob_s1_out[s_mask], pit_out[s_mask] = p_eb[s_mask], p_s1[s_mask], pit_eb[s_mask]
                exc_cold_out[s_mask], exc_viral_out[s_mask] = f_eb["exc_cold_only"][s_mask], f_eb["exc_viral"][s_mask]
                relief_out[s_mask], ar_out[s_mask] = f_eb["relief_harv"][s_mask], f_eb["ar_off"][s_mask]
        else:
            f_eb = _fit_unit_lognb2_dlnm(df_p, u["lat"], outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=ar_b, blup_shrink_w=b_sw, blup_prior_std=b_pr, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen)
            f_unp = _fit_unit_lognb2_dlnm(df_p, u["lat"], outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=ar_b, use_blup_override=False, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen)
            f_s1 = _fit_unit_lognb2_dlnm(df_p, u["lat"], outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=0.0, blup_shrink_w=b_sw, blup_prior_std=b_pr, use_pathogen_override=False, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen)
            last_fit_eb = f_eb
            base_out, pred_out, pred_unp_out, pred_s1_out = f_eb["baseline"], f_eb["pred"], f_unp["pred"], f_s1["pred"]
            sig_base_out, sig_mod_out = kappa_base * f_eb["sig_base"], kappa_mod * f_eb["sig_mod"]
            sig_unp_out, sig_s1_out = kappa_mod * f_unp["sig_mod"], kappa_mod * f_s1["sig_mod"]
            prob_out, _ = _compute_prob_and_pit(y, base_out, pred_out, f_eb["sig_mod"], f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration)
            _, pit_out = _compute_prob_and_pit(y, base_out, pred_out, sig_mod_out, f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration)
            prob_s1_out, _ = _compute_prob_and_pit(y, f_s1["baseline"], pred_s1_out, f_s1["sig_mod"], f_s1["p_base_tr"], f_s1["n_tr_cold"], cfg.use_nb2_conformal_calibration)
            exc_cold_out, exc_viral_out, relief_out, ar_out = f_eb["exc_cold_only"], f_eb["exc_viral"], f_eb["relief_harv"], f_eb["ar_off"]

        f_tr_ref = _fit_unit_lognb2_dlnm(
            df_p, u["lat"], outer_tr0, cfg, ridge_lambda=lam_b, ar_alpha=ar_b,
            blup_shrink_w=b_sw, blup_prior_std=b_pr, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
        )
        tr_c_m = f_tr_ref["tr_cold"]
        n_train_obs_total += int(f_tr_ref["tr_base"].sum())
        n_inner_obs_total += int(in_va.sum())
        n_test_obs_total += int(outer_te.sum())
        if int(tr_c_m.sum()) >= 8:
            rt_b = float(np.sqrt(np.mean((y[tr_c_m] - f_tr_ref["baseline"][tr_c_m]) ** 2)))
            rt_m = float(np.sqrt(np.mean((y[tr_c_m] - f_tr_ref["pred"][tr_c_m]) ** 2)))
            tr_rmse_artic.append(100.0 * (rt_b - rt_m) / max(rt_b, 1e-6))
        inner_rmse_artic.append(in_skill_best)

        y_te, b_te, p_te, pu_te, ps1_te = y[outer_te], base_out[outer_te], pred_out[outer_te], pred_unp_out[outer_te], pred_s1_out[outer_te]
        mse_b = float(np.mean((y_te - b_te) ** 2))
        mse_p = float(np.mean((y_te - p_te) ** 2))
        rmse_b, rmse_p = math.sqrt(mse_b), math.sqrt(mse_p)
        rmse_skill = 100.0 * (rmse_b - rmse_p) / max(rmse_b, 1e-6)
        rmse_skill_unp = 100.0 * (rmse_b - float(np.sqrt(np.mean((y_te - pu_te) ** 2)))) / max(rmse_b, 1e-6)
        rmse_skill_s1 = 100.0 * (rmse_b - float(np.sqrt(np.mean((y_te - ps1_te) ** 2)))) / max(rmse_b, 1e-6)
        te_rmse_artic.append(rmse_skill)

        poisson_var = float(np.mean(y_te))
        if mse_b > 1.25 * poisson_var:
            expl_var_list.append(float(np.clip(100.0 * (mse_b - mse_p) / (mse_b - poisson_var), -100.0, 100.0)))

        crpss_eb = crpss_score(y_te, p_te, sig_mod_out[outer_te], b_te, sig_base_out[outer_te])
        crpss_unp = crpss_score(y_te, pu_te, sig_unp_out[outer_te], b_te, sig_base_out[outer_te])
        crpss_s1 = crpss_score(y_te, ps1_te, sig_s1_out[outer_te], b_te, sig_base_out[outer_te])
        crpss_pt_unit = None

        if cfg.run_competing_benchmarks:
            # Competitor B: Causal State-Space / AR Persistence Only (zero weather/pathogens)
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
            te_crpss_ar.append(crpss_score(y_te, pred_ar[outer_te], sig_ar, b_te, sig_base_out[outer_te]))

            # Competitor C: Forecaster.health-Style Pure-Temperature Log-NB2 DLNM + BLUP (fair walk-forward seasonal loop!)
            pt_info = pt_blup_map.get(uid)
            cfg_pt = EngineConfig(True, True, False, True, True, True, False, False)
            pred_pt_all = np.zeros(n, dtype=float)
            sig_pt_all = np.ones(n, dtype=float)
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
                        df_p, u["lat"], s_tr, cfg_pt,
                        ridge_lambda=20.0, ar_alpha=0.0,
                        blup_shrink_w=pt_info["blup_shrink_w"] if pt_info else None,
                        blup_prior_std=pt_info["blup_prior_std"] if pt_info else None,
                        season_start_ts=s_start, lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
                    )
                    pred_pt_all[s_mask] = f_pt_s["pred"][s_mask]
                    sig_pt_all[s_mask] = kappa_mod * f_pt_s["sig_mod"][s_mask]
            else:
                f_pt_s = _fit_unit_lognb2_dlnm(
                    df_p, u["lat"], outer_tr0, cfg_pt,
                    ridge_lambda=20.0, ar_alpha=0.0,
                    blup_shrink_w=pt_info["blup_shrink_w"] if pt_info else None,
                    blup_prior_std=pt_info["blup_prior_std"] if pt_info else None,
                    lag_pub_periods=lag_pub_periods, lag_pathogen=lag_pathogen,
                )
                pred_pt_all = f_pt_s["pred"]
                sig_pt_all = kappa_mod * f_pt_s["sig_mod"]
            rm_pt = float(np.sqrt(np.mean((y_te - pred_pt_all[outer_te]) ** 2)))
            te_rmse_ptblup.append(100.0 * (rmse_b - rm_pt) / max(rmse_b, 1e-6))
            crpss_pt_unit = crpss_score(y_te, pred_pt_all[outer_te], sig_pt_all[outer_te], b_te, sig_base_out[outer_te])
            te_crpss_ptblup.append(crpss_pt_unit)

            # Competitor D: Gradient-Boosted Trees ML (unconstrained tabular ML challenger on identical covariates)
            X_ml, _, _, _ = _build_design_matrices(df_p, f_tr_ref["tr_base"], cfg.use_biophysical_qv2m_shock, cfg.use_multisource_pathogens, lag_pathogen=lag_pathogen)
            doy_a = dt.dayofyear.to_numpy(dtype=float)
            X_ml = np.column_stack([X_ml, np.sin(2.0 * np.pi * doy_a / 365.25), np.cos(2.0 * np.pi * doy_a / 365.25)])
            tr_m_ml = f_tr_ref["tr_base"]
            y_lres_tr = np.log(np.maximum(y[tr_m_ml], 0.5) / np.maximum(f_tr_ref["baseline"][tr_m_ml], 0.5))
            gbr = GradientBoostingRegressor(n_estimators=45, max_depth=3, learning_rate=0.08, random_state=42)
            gbr.fit(X_ml[tr_m_ml], y_lres_tr)
            pred_gbr_all = np.maximum(0.5, base_out * np.exp(np.clip(gbr.predict(X_ml), -0.8, 1.4)))
            if int(tr_c_m.sum()) >= 8:
                pred_gbr_tr = np.maximum(0.5, f_tr_ref["baseline"][tr_c_m] * np.exp(np.clip(gbr.predict(X_ml[tr_c_m]), -0.8, 1.4)))
                rt_b = float(np.sqrt(np.mean((y[tr_c_m] - f_tr_ref["baseline"][tr_c_m]) ** 2)))
                rt_g = float(np.sqrt(np.mean((y[tr_c_m] - pred_gbr_tr) ** 2)))
                tr_rmse_gbr.append(100.0 * (rt_b - rt_g) / max(rt_b, 1e-6))
            rm_g = float(np.sqrt(np.mean((y_te - pred_gbr_all[outer_te]) ** 2)))
            te_rmse_gbr.append(100.0 * (rmse_b - rm_g) / max(rmse_b, 1e-6))
            phi_g, alp_g = _estimate_nb2_params(y[tr_m_ml], f_tr_ref["baseline"][tr_m_ml] * np.exp(np.clip(gbr.predict(X_ml[tr_m_ml]), -0.8, 1.4)), True)
            sig_g = kappa_mod * np.sqrt(phi_g * pred_gbr_all[outer_te] + alp_g * (pred_gbr_all[outer_te] ** 2))
            te_crpss_gbr.append(crpss_score(y_te, pred_gbr_all[outer_te], sig_g, b_te, sig_base_out[outer_te]))

        lo_te = p_te - 1.96 * sig_mod_out[outer_te]
        hi_te = p_te + 1.96 * sig_mod_out[outer_te]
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
        all_pit.append(pit_out[outer_te])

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
                "blup_shrink_w": b_sw,
                "blup_prior_std": b_pr,
                "chosen_lambda": lam_b,
                "chosen_ar_alpha": ar_b,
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

        if uid in ("US-NY", "US-CA", "ES30", "SE11", "AUS", "CHL", "USA", "GBR", "DEU"):
            vis_start = pd.Timestamp(test_start) - pd.Timedelta(days=390)
            sub_m = (dt >= vis_start) & valid
            if int(sub_m.sum()) >= 16:
                b_vis = np.where(base_out > 0.0, base_out, f_tr_ref["baseline"])
                p_vis = np.where(base_out > 0.0, pred_out, f_tr_ref["pred"])
                s_vis = np.where(base_out > 0.0, sig_mod_out, kappa_mod * f_tr_ref["sig_mod"])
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
                    "lo": [round(float(max(0.0, v)), 1) for v in (p_vis[sub_m] - 1.96 * s_vis[sub_m])],
                    "hi": [round(float(v), 1) for v in (p_vis[sub_m] + 1.96 * s_vis[sub_m])],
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

    boot_crpss = _bootstrap_paired_ci_p(crpss_arr, n_boot=1000, seed=42)
    boot_delta_pt = {}
    if cfg.run_competing_benchmarks and te_crpss_ptblup:
        diff_pt = crpss_arr - np.asarray(te_crpss_ptblup, dtype=float)
        boot_delta_pt = _bootstrap_paired_ci_p(diff_pt, n_boot=1000, seed=43)

    dca_rows = []
    n_tot = max(len(yb_all), 1)
    prev = float(np.mean(yb_all))
    for pt in np.linspace(0.05, 0.45, 9):
        odds = pt / (1.0 - pt)
        nb_full = float(np.sum((pr_all >= pt) & (yb_all == 1))) / n_tot - (float(np.sum((pr_all >= pt) & (yb_all == 0))) / n_tot) * odds
        nb_s1 = float(np.sum((pr_s1_all >= pt) & (yb_all == 1))) / n_tot - (float(np.sum((pr_s1_all >= pt) & (yb_all == 0))) / n_tot) * odds
        nb_all = prev - (1.0 - prev) * odds
        dca_rows.append({"pt": round(float(pt), 2), "nb_artic": round(nb_full, 4), "nb_stage1": round(nb_s1, 4), "nb_all": round(nb_all, 4)})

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
            "artic_train_rmse_skill_pct": round(float(np.mean(tr_rmse_artic)), 2) if tr_rmse_artic else 0.0,
            "artic_inner_cv_rmse_skill_pct": round(float(np.mean(inner_rmse_artic)), 2) if inner_rmse_artic else 0.0,
            "artic_test_rmse_skill_pct": round(float(np.mean(te_rmse_artic)), 2) if te_rmse_artic else 0.0,
            "artic_test_crpss_pct": round(float(np.mean(crpss_arr)), 2),
            "artic_vs_pure_temp_blup_delta_crpss": boot_delta_pt,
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
            "median_crpss_pct": round(float(np.median(crpss_arr)), 2),
            "iqr_crpss_pct": [round(float(np.percentile(crpss_arr, 25)), 2), round(float(np.percentile(crpss_arr, 75)), 2)],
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
    """Compute multivariate multiplicative Log-NB2 DLNM cumulative exposure-response RR(T) curves."""
    regime_buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]] = {
        "Boreal / Nordic": [],
        "Temperate Continental": [],
        "Mediterranean / Warm Temperate": [],
        "Southern Hemisphere Temperate": [],
    }
    for uid, fm in fitted_models.items():
        u = units.get(uid)
        if not u:
            continue
        lat = float(fm["lat"])
        zone = fm["clim"]["zone"]
        if lat <= -15.0:
            reg = "Southern Hemisphere Temperate"
        elif zone == "Boreal / Nordic":
            reg = "Boreal / Nordic"
        elif zone == "Temperate Continental":
            reg = "Temperate Continental"
        elif zone == "Mediterranean / Warm Temperate":
            reg = "Mediterranean / Warm Temperate"
        else:
            continue

        tavg_hist = u["df"]["tavg"].dropna().to_numpy(dtype=float)
        if len(tavg_hist) < 52:
            continue
        mmt = float(fm["clim"]["mmt_c"])
        p25 = float(fm["clim"]["p25_tmin_c"])
        p08 = float(fm["clim"]["p08_tmin_c"])
        win_t = float(fm["clim"]["winter_tmean_c"])
        coef = np.asarray(fm["coef_raw"], dtype=float)
        bw = np.asarray(fm["bw_raw"], dtype=float)

        c_cm = float(np.sum(coef[0:3]))
        c_mod = float(np.sum(coef[3:5]))
        c_sev = float(np.sum(coef[5:7]))
        c_warm = float(np.sum(bw[0:2])) if len(bw) >= 2 else 0.0

        t_grid = np.linspace(float(np.percentile(tavg_hist, 1)), float(np.percentile(tavg_hist, 95)), 40)
        tmin_est = t_grid - 4.0
        eta = (
            c_cm * np.maximum(0.0, mmt - t_grid)
            + c_mod * np.maximum(0.0, p25 - tmin_est)
            + c_sev * np.maximum(0.0, p08 - tmin_est)
            - c_warm * np.maximum(0.0, t_grid - win_t)
        )
        rr_curve = np.clip(np.exp(eta) if fm.get("mode_log", True) else (1.0 + eta / max(float(fm["mean_winter_base"]), 1.0)), 0.85, 2.2)
        regime_buckets[reg].append((t_grid, rr_curve, mmt, tavg_hist))

    out: Dict[str, Dict[str, Any]] = {}
    for reg, items in regime_buckets.items():
        if not items:
            continue
        t_all_hist = np.concatenate([x[3] for x in items])
        mmt_med = float(np.median([x[2] for x in items]))
        p01 = float(np.percentile(t_all_hist, 1))
        p95 = float(np.percentile(t_all_hist, 95))
        grid = np.linspace(p01, min(p95, mmt_med + 6.0), 22)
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
            "p08_c": round(float(np.percentile(t_all_hist, 8)), 1),
            "temp_c": tx,
            "rr_mean": rrm,
            "rr_lo": rlo,
            "rr_hi": rhi,
            "counts": cnts,
        }
    return out


def run_international_realtime_2week_replay(
    cohort_units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
    test_start: str,
    lag_pub_weeks: int,
    label: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Strict +1w (D+1..7) and +2w (D+8..14) real-time operational replays with ECMWF-calibrated NWP spread."""
    rng = np.random.default_rng(seed)
    horizon_stats: Dict[str, Dict[str, Any]] = {}
    cfg = EngineConfig()

    for h_wks, h_label, nwp_t_sd in [(1, "W+1 (D+1..7)", 1.15), (2, "W+2 (D+8..14)", 2.15)]:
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
            base_arr = np.zeros(n, dtype=float)
            pred_arr = np.zeros(n, dtype=float)
            sig_b_arr = np.ones(n, dtype=float)
            coef_ref = np.zeros(14, dtype=float)
            phi_m_ref, alp_m_ref, p_base_ref, n_tr_cold_ref = 2.0, 0.002, 0.03, 50
            b_sw = fm.get("blup_shrink_w")
            b_pr = fm.get("blup_prior_std")
            lam_u = float(fm.get("chosen_lambda", 20.0))
            ar_u = float(fm.get("chosen_ar_alpha", 0.25))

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
                    df_p, u["lat"], s_tr, cfg,
                    ridge_lambda=lam_u, ar_alpha=ar_u,
                    blup_shrink_w=b_sw, blup_prior_std=b_pr,
                    season_start_ts=s_start,
                    lag_pub_periods=lag_pub_weeks + h_wks,
                    lag_pathogen=2 + h_wks - 1,
                )
                base_arr[s_mask] = f_s["baseline"][s_mask]
                pred_arr[s_mask] = f_s["pred"][s_mask]
                sig_b_arr[s_mask] = f_s["sig_base"][s_mask]
                coef_ref = f_s["coef_raw"]
                phi_m_ref, alp_m_ref = float(f_s["phi_mod"]), float(f_s["alpha_mod"])
                p_base_ref, n_tr_cold_ref = float(f_s["p_base_tr"]), int(f_s["n_tr_cold"])

            t_te_idx = np.where(te_m)[0]
            mmt, p25, p08 = float(fm["clim"]["mmt_c"]), float(fm["clim"]["p25_tmin_c"]), float(fm["clim"]["p08_tmin_c"])
            tavg_arr = df_p["tavg"].to_numpy(dtype=float)
            tmin_arr = df_p["tmin"].to_numpy(dtype=float)

            c_cm_ac, c_cm_del = float(coef_ref[0]), float(coef_ref[1])
            c_mod_ac, c_sev_ac = float(coef_ref[3]), float(coef_ref[5])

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

            crpss_list.append(crpss_score(y_te, mu_mean, sig_tot, base_te, sig_b))
            rm_b, rm_m = float(np.sqrt(np.mean((y_te - base_te) ** 2))), float(np.sqrt(np.mean((y_te - mu_mean) ** 2)))
            rmse_list.append(100.0 * (rm_b - rm_m) / max(rm_b, 1e-6))
            cov_list.append(100.0 * float(np.mean(np.abs(y_te - mu_mean) <= 1.96 * sig_tot)))
            yb_all.append(((y_te - base_te) / np.maximum(base_te, 1.0) >= 0.15).astype(int))
            pr, _ = _compute_prob_and_pit(y_te, base_te, mu_mean, sig_tot / max(kappa, 1.0), p_base_ref, n_tr_cold_ref, True)
            pr_all.append(pr)

        yb_cat = np.concatenate(yb_all) if yb_all else np.array([0, 1])
        pr_cat = np.concatenate(pr_all) if pr_all else np.array([0.5, 0.5])
        _, bss_h = brier_skill_score(yb_cat, pr_cat)
        auc_h = float(roc_auc_score(yb_cat, pr_cat)) if yb_cat.sum() >= 5 else None
        horizon_stats[h_label] = {
            "lead_weeks": h_wks,
            "n_units": len(crpss_list),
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
        phi_m, alp_m, kappa = (float(fm["phi_mod"]), float(fm["alpha_mod"]), float(fm["kappa_mod"])) if fm else (2.0, 0.002, 1.08)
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
                p15 = float(1.0 - _norm_cdf((1.15 * base_m - mu_bar) / max(s_tot, 1e-4)))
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
                p15 = float(1.0 - _norm_cdf((1.15 * base_m - mu_bar) / max(s_tot, 1e-4)))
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
            "mmt_c": v["mmt_c"], "q35_gkg": v.get("q35_gkg", 5.0), "elderly_pct": v["elderly_pct"],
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
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Build pre-holdout-normalized weekly pathogen surveillance dictionaries for WHO FluNet, ECDC ERVISS, and US CDC NHSN."""
    flunet_map: Dict[str, Dict[str, float]] = {}
    for iso3, grp in flu_df.groupby("COUNTRY_CODE"):
        tr = grp[grp["ISO_YEAR"] < 2023]
        ref = tr if len(tr) >= 30 else grp
        pr = grp["pos_rate"].to_numpy(dtype=float)
        ld = grp["log_det"].to_numpy(dtype=float)
        ld_p90 = float(np.nanpercentile(ref["log_det"].to_numpy(dtype=float), 90))
        ld_norm = np.clip(ld / max(ld_p90, 1.0), 0.0, 2.5)
        sig = np.where(np.isfinite(pr), 0.65 * np.clip(pr / 0.35, 0.0, 2.5) + 0.35 * ld_norm, ld_norm)
        flunet_map[str(iso3)] = {str(tk): float(v) for tk, v in zip(grp["time_key"], sig)}

    ecdc_map: Dict[str, Dict[str, float]] = {}
    if not ecdc_df.empty:
        for iso3, grp in ecdc_df.groupby("iso3"):
            yr = grp["time_key"].str.slice(0, 4).astype(int)
            ref = grp[yr < 2023] if int((yr < 2023).sum()) >= 20 else grp
            pos_s = grp["pos_comp"].to_numpy(dtype=float)
            pos_n = np.clip(pos_s / 0.35, 0.0, 2.5)
            ili_r = pd.to_numeric(grp["ili_rate"], errors="coerce").to_numpy(dtype=float)
            ari_r = pd.to_numeric(grp["ari_rate"], errors="coerce").to_numpy(dtype=float)
            ili_ref = pd.to_numeric(ref["ili_rate"], errors="coerce").to_numpy(dtype=float)
            ari_ref = pd.to_numeric(ref["ari_rate"], errors="coerce").to_numpy(dtype=float)
            ili_p90 = float(np.nanpercentile(ili_ref, 90)) if np.isfinite(ili_ref).sum() >= 10 else np.nan
            ari_p90 = float(np.nanpercentile(ari_ref, 90)) if np.isfinite(ari_ref).sum() >= 10 else np.nan
            clin = np.where(
                np.isfinite(ili_r) & np.isfinite(ili_p90) & (ili_p90 > 0),
                np.clip(ili_r / ili_p90, 0.0, 2.5),
                np.where(np.isfinite(ari_r) & np.isfinite(ari_p90) & (ari_p90 > 0), np.clip(ari_r / ari_p90, 0.0, 2.5), np.nan),
            )
            sig = np.where(np.isfinite(clin) & np.isfinite(pos_n), 0.60 * pos_n + 0.40 * clin, np.where(np.isfinite(pos_n), pos_n, np.nan_to_num(clin, nan=0.0)))
            ecdc_map[str(iso3)] = {str(tk): float(v) for tk, v in zip(grp["time_key"], sig) if np.isfinite(v)}

    nhsn_map: Dict[str, Dict[str, float]] = {}
    if not nhsn_df.empty:
        for uid, grp in nhsn_df.groupby("unit_id"):
            g = grp.sort_values("time_key")
            ra = g["resp_adm"].to_numpy(dtype=float)
            roll_p90 = pd.Series(ra).expanding(min_periods=20).quantile(0.90).bfill().to_numpy(dtype=float)
            roll_p90_2y = pd.Series(ra).rolling(104, min_periods=30).quantile(0.90).to_numpy(dtype=float)
            den = np.where(np.isfinite(roll_p90_2y) & (roll_p90_2y > 0.5), roll_p90_2y, np.maximum(roll_p90, 1.0))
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
    """Attach fused state-level US CDC NHSN / pan-European ECDC ERVISS / global WHO FluNet signal."""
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
    stations_df = fetch_meteostat_station_catalog(force=force_refresh)
    anchors = build_population_weighted_urban_anchors(gisco, cities_df, stations_df)

    sov_df = fetch_oecd_eu_sovereign_weekly(force=force_refresh)
    cdc_df = fetch_us_cdc_state_weekly(force=force_refresh)
    n2_df = fetch_eurostat_nuts2(force=force_refresh)
    n3_df = fetch_eurostat_nuts3(force=force_refresh)
    flu_df = fetch_who_flunet_global(force=force_refresh)
    ecdc_df = fetch_ecdc_erviss_weekly(force=force_refresh)
    nhsn_df = fetch_us_cdc_nhsn_respiratory_weekly(force=force_refresh)
    flunet_map, ecdc_map, nhsn_map = _build_pathogen_lookups(flu_df, ecdc_df, nhsn_df)

    # Filter anchor universe strictly to units with continuously updated weekly registries
    sov_isos = set(sov_df["iso3"].unique())
    n2_geos = set(n2_df["geo"].unique())
    n3_geos = set(n3_df["geo"].unique())

    needed_sids_elev: Dict[str, float] = {}
    sid_to_cell: Dict[str, Tuple[float, float]] = {}
    cells_needed = []
    for tk, allowed in [("world", sov_isos), ("us_states", set(cdc_df["unit_id"].unique())), ("nuts2", n2_geos), ("nuts3", n3_geos)]:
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

    live_coords_all = (
        [(uid, m["lat"], m["lon"]) for uid, m in anchors["us_states"].items() if uid in set(cdc_df["unit_id"].unique())]
        + [(uid, m["lat"], m["lon"]) for uid, m in anchors["world"].items() if uid in sov_isos]
        + [(uid, m["lat"], m["lon"]) for uid, m in anchors["nuts2"].items() if uid in n2_geos]
    )
    fc_recent = fetch_openmeteo_recent_and_forecast_batch(live_coords_all, past_days=92, forecast_days=14, chunk_size=45) if fetch_live_nwp else {}

    sid_recent_map: Dict[str, Dict[str, Any]] = {}
    for tk in ("us_states", "nuts2", "world"):
        for uid, m in anchors[tk].items():
            if uid in fc_recent and m["anchors"]:
                for a in m["anchors"]:
                    sid_recent_map.setdefault(a["station_id"], fc_recent[uid])

    logger.info("Fusing %d WMO stations + NASA POWER MERRA-2 (QV2M) + Open-Meteo dew-point stitch...", len(needed_sids_elev))
    st_cache: Dict[str, Optional[pd.DataFrame]] = {}
    for sid in sorted(needed_sids_elev.keys()):
        st_cache[sid] = load_station_daily_weather(
            sid,
            elev_m=needed_sids_elev[sid],
            nasa_df=nasa_grid.get(sid_to_cell[sid]),
            recent_stitch=sid_recent_map.get(sid),
        )

    return {
        "gisco": gisco,
        "wb_demo": wb_demo,
        "anchors": anchors,
        "sov_df": sov_df,
        "cdc_df": cdc_df,
        "n2_df": n2_df,
        "n3_df": n3_df,
        "flu_df": flu_df,
        "ecdc_df": ecdc_df,
        "nhsn_df": nhsn_df,
        "flunet_map": flunet_map,
        "ecdc_map": ecdc_map,
        "nhsn_map": nhsn_map,
        "fc_recent": fc_recent,
        "st_cache": st_cache,
        "n_nasa_cells": len(nasa_grid),
    }


def run_global_multiscale_pipeline(
    force_refresh: bool = False,
    cfg: Optional[EngineConfig] = None,
    save_outputs: bool = True,
    fetch_live_nwp: bool = True,
    run_replays: bool = True,
    preloaded_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute full 100%-weekly continuously updated multi-continent Log-NB2 Cross-Basis DLNM-BLUP validation."""
    cfg = cfg or EngineConfig()
    ctx = preloaded_ctx if preloaded_ctx is not None else preload_continuous_global_context(force_refresh=force_refresh, fetch_live_nwp=fetch_live_nwp)

    wb_demo, anchors = ctx["wb_demo"], ctx["anchors"]
    sov_df, cdc_df, n2_df, n3_df = ctx["sov_df"], ctx["cdc_df"], ctx["n2_df"], ctx["n3_df"]
    flu_df, ecdc_df, nhsn_df = ctx["flu_df"], ctx["ecdc_df"], ctx["nhsn_df"]
    flunet_map, ecdc_map, nhsn_map = ctx["flunet_map"], ctx["ecdc_map"], ctx["nhsn_map"]
    fc_recent, st_cache = ctx["fc_recent"], ctx["st_cache"]

    iso2_to_iso3 = {m["iso2"]: iso3 for iso3, m in anchors["world"].items() if m.get("iso2")}
    iso2_to_iso3.update({"EL": "GRC", "GR": "GRC", "UK": "GBR", "GB": "GBR"})

    # Tier 1: Intercontinental OECD + Eurostat + US CDC Sovereign Weekly Countries (all-age, >= 65y, >= 85y)
    sov_units, sov_65p_units, eu_85p_units = {}, {}, {}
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
        g_tot = grp[["time_key", "deaths_total"]].rename(columns={"deaths_total": "deaths"})
        m_df = _attach_multisource_pathogen(agg_w.merge(g_tot, on="time_key", how="inner").sort_values("date").reset_index(drop=True), str(iso3), flunet_map, ecdc_map, nhsn_map)
        if int(m_df["deaths"].notna().sum()) >= 120:
            sov_units[str(iso3)] = {**base_entry, "df": m_df}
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

    # Tier 2A: North America US 53 Jurisdictions (full 13-year 2014 - Dec 2026 + state CDC NHSN hospitalizations)
    us_units, us_pi_units = {}, {}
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
        us_units[str(uid)] = {
            "name": meta["name"], "country": "USA", "lat": meta["lat"], "lon": meta["lon"],
            "elev_m": float(meta["anchors"][0].get("station_elev_m", 50.0)),
            "top_cities": meta["top_cities"], "elderly_pct": wb_demo.get("USA", {}).get("elderly_pct", 17.6), "clim": clim, "df": m_df,
        }
        pi_df = m_df.copy()
        pi_df["deaths"] = pi_df["pi_deaths"]
        if int((pi_df["deaths"].fillna(0) > 0).sum()) >= 120:
            us_pi_units[str(uid)] = {**us_units[str(uid)], "df": pi_df}

    # Tier 2B & Tier 3: Pan-European NUTS-2 Provinces & Fine NUTS-3 Districts (ECDC ERVISS + WHO FluNet)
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
            out_d[str(nid)] = {
                "name": meta["name"], "country": meta["country_iso2"], "lat": meta["lat"], "lon": meta["lon"],
                "elev_m": float(meta["anchors"][0].get("station_elev_m", 50.0)),
                "top_cities": meta["top_cities"], "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 20.5), "clim": clim, "df": m_df,
            }

    res_sov = _evaluate_cohort(sov_units, "2023-10-01", "2022-05-01", "2023-11-15", "Tier 1: Intercontinental Sovereign Weekly Countries (OECD + Eurostat + CDC)", cfg, lag_pub_periods=4, lag_pathogen=2)
    res_us_st = _evaluate_cohort(us_units, "2023-10-01", "2022-05-01", "2023-11-15", "Tier 2A: North America US States (CDC/NCHS 2014 - 2026)", cfg, lag_pub_periods=3, lag_pathogen=2)
    res_nuts2 = _evaluate_cohort(nuts2_units, "2023-10-01", "2022-05-01", "2023-11-15", "Tier 2B: Pan-European Sub-National NUTS-2 Provinces", cfg, lag_pub_periods=4, lag_pathogen=2)
    res_nuts3 = _evaluate_cohort(nuts3_units, "2023-10-01", "2022-05-01", "2023-11-15", "Tier 3: Pan-European Fine Sub-National NUTS-3 Districts", cfg, lag_pub_periods=4, lag_pathogen=2)

    cfg_nobench = EngineConfig(
        cfg.use_population_weighted_urban, cfg.use_loglink_nb2, cfg.use_biophysical_qv2m_shock,
        cfg.use_walkforward_preseason_anchor, cfg.use_multivariate_blup, cfg.use_nb2_conformal_calibration,
        cfg.use_multisource_pathogens, False,
    )
    res_sov_65p = _evaluate_cohort(sov_65p_units, "2023-10-01", "2022-05-01", "2023-11-15", "Intercontinental Sovereign Elderly >= 65y (OECD + Eurostat)", cfg_nobench, lag_pub_periods=4, lag_pathogen=2)
    res_eu_85p = _evaluate_cohort(eu_85p_units, "2023-10-01", "2022-05-01", "2023-11-15", "European Oldest-Old >= 85y (Eurostat)", cfg_nobench, lag_pub_periods=4, lag_pathogen=2)
    res_us_pi = _evaluate_cohort(us_pi_units, "2023-10-01", "2022-05-01", "2023-11-15", "US Jurisdictions Pneumonia & Influenza (P&I)", cfg_nobench, lag_pub_periods=3, lag_pathogen=2)

    rr_curves = _compute_dlnm_rr_curves_by_zone({**sov_units, **us_units, **nuts2_units}, {**res_sov["_fitted_models"], **res_us_st["_fitted_models"], **res_nuts2["_fitted_models"]})

    if run_replays:
        rt_sov = run_international_realtime_2week_replay(sov_units, res_sov["_fitted_models"], "2023-11-15", lag_pub_weeks=4, label="Sovereign Weekly (OECD + EU)")
        rt_us = run_international_realtime_2week_replay(us_units, res_us_st["_fitted_models"], "2023-11-15", lag_pub_weeks=3, label="US 53 Jurisdictions (CDC NCHS)")
        rt_eu2 = run_international_realtime_2week_replay(nuts2_units, res_nuts2["_fitted_models"], "2023-11-15", lag_pub_weeks=4, label="Europe NUTS-2 Provinces")
        rt_eu3 = run_international_realtime_2week_replay(nuts3_units, res_nuts3["_fitted_models"], "2023-11-15", lag_pub_weeks=4, label="Europe NUTS-3 Districts")
    else:
        rt_sov = rt_us = rt_eu2 = rt_eu3 = {"horizons": {}}

    live_state: Dict[str, Any] = {"generated_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")}
    if fetch_live_nwp:
        ens_coords = (
            [(uid, m["lat"], m["lon"]) for uid, m in anchors["us_states"].items() if uid in us_units]
            + [(uid, m["lat"], m["lon"]) for uid, m in anchors["world"].items() if uid in sov_units]
            + [(uid, m["lat"], m["lon"]) for uid, m in anchors["nuts2"].items() if uid in ("ES30", "SE11", "ITC4", "DE21", "FR10", "PT17", "NL32", "PL91", "AT13", "BE10", "EL30", "DK01")]
        )
        ens_map = fetch_openmeteo_ecmwf_ensemble_batch(ens_coords, past_days=14, forecast_days=14, chunk_size=15)
        live_state["world"] = _build_live_cards_ensemble(res_sov, res_sov["_fitted_models"], ens_map, fc_recent, "OECD/Eurostat/CDC | ECDC/FluNet -2w")
        live_state["us_states"] = _build_live_cards_ensemble(res_us_st, res_us_st["_fitted_models"], ens_map, fc_recent, "CDC NCHS -3w | CDC NHSN -2w")
        live_state["europe_nuts2"] = _build_live_cards_ensemble(res_nuts2, res_nuts2["_fitted_models"], ens_map, fc_recent, "Eurostat -4w | ECDC ERVISS -2w")
        live_state["sample_51m_plumes"] = {
            uid: live_state["us_states"].get(uid) or live_state["europe_nuts2"].get(uid) or live_state["world"].get(uid)
            for uid in ("US-NY", "ES30", "SE11", "AUS", "CHL")
            if (uid in live_state["us_states"] or uid in live_state["europe_nuts2"] or uid in live_state["world"])
        }

    for r_obj in (res_sov, res_us_st, res_nuts2, res_nuts3, res_sov_65p, res_eu_85p, res_us_pi):
        r_obj.pop("_fitted_models", None)

    val_payload = {
        "generated_at": live_state["generated_at"],
        "data_freshness": {
            "all_cohorts_weekly": True,
            "world_mortality_csv_removed": True,
            "n_unique_wmo_stations_fused": int(sum(1 for v in st_cache.values() if v is not None)),
            "n_nasa_power_merra2_cells": int(ctx.get("n_nasa_cells", 0)),
            "oecd_eu_latest_week": str(sov_df["time_key"].max()),
            "us_cdc_mortality_range": f"{int(cdc_df['year'].min())} - {str(cdc_df.loc[~cdc_df['is_provisional'], 'end_date'].max().date())}",
            "us_cdc_nhsn_latest_week": str(nhsn_df["time_key"].max()) if not nhsn_df.empty else "N/A",
            "ecdc_erviss_latest_week": str(ecdc_df["time_key"].max()) if not ecdc_df.empty else "N/A",
            "who_flunet_countries": int(flu_df["COUNTRY_CODE"].nunique()),
            "who_flunet_latest_week": str(flu_df["time_key"].max()),
        },
        "tier1_global_weekly": res_sov,
        "tier2a_us_states": res_us_st,
        "tier2b_europe_nuts2": res_nuts2,
        "tier3_europe_nuts3_districts": res_nuts3,
        "vulnerable_strata": {
            "sovereign_all_age": res_sov["summary"],
            "sovereign_age_65p": res_sov_65p["summary"],
            "europe_age_85p": res_eu_85p["summary"],
            "us_all_cause": res_us_st["summary"],
            "us_pneumonia_influenza": res_us_pi["summary"],
            "n_sovereign_65p": res_sov_65p["n_units"],
            "n_eu_85p": res_eu_85p["n_units"],
            "n_us_pi": res_us_pi["n_units"],
        },
        "realtime_2week_replays": {
            "sovereign_weekly": rt_sov,
            "us_states": rt_us,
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
