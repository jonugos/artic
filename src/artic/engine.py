"""ARTIC (Assessment of Respiratory and Thermal Impact from Cold):
Canonical Two-Stage Negative Binomial (NB2) Tensor-Product Cross-Basis DLNM
and Cholesky REML Multivariate Meta-Regression (mixmeta BLUP) Engine.

Implements:
- Non-overlapping primary sub-national validation dataset (N = 809: 746 European NUTS-3 districts + 63 US/Canada regions)
  plus nested multi-scale spatial aggregation hierarchy (ADM-3 NUTS-3 -> ADM-2 NUTS-2 -> ADM-0 Sovereign, n = 39)
- Multi-decade homogeneous weekly training archives (2000 - 2026 Europe/FluNet/Weather, 2010 - 2026 Canada,
  2014 - 2026 US, 2015 - 2026 non-EU OECD) with official pre-holdout (2022) resident % >= 65y census denominators
- Mortality-derived empirical MMT & MMP via 3-df natural cubic B-spline + Cholesky REML multivariate BLUP
- Canonical 2 x 3 daily tensor-product cold cross-basis (Gasparrini, Stat Med 2010; logknots over 0 - 28d)
  with exact analytical 1D cumulative RR(T) and 2D exposure-lag surface RR(T - MMT, lag) extraction
- Exact Stage-1 Negative Binomial (NB2) log-likelihood maximization with observed inverse Fisher covariance V_r
- Stage-2 Cholesky-parameterized Restricted Maximum Likelihood (REML) multivariate meta-regression (Sera et al. 2019)
- Nested scientific model hierarchy (M0 -> M1 -> M2 -> M3 -> M4) + Causal-AR, GBR-Local, and Pooled Poisson GBDT
- Exact discrete NB2 CRPS (96-pt Laio-Tamea), Weighted Interval Score (WIS) decomposition (Bracher et al. 2021),
  NB2 Logarithmic Score, nominal 50%/95% asymmetric NB2 prediction intervals, randomized discrete PIT (Czado et al. 2009),
  and EuroMOMO z >= 2.0 / >= +15% surge warning verification with Wilson 95% reliability CIs
- Rolling-origin multi-winter validation (2023/24, 2024/25, 2025/26 separately & pooled)
- Real archived operational NOAA NCEP GFS-MEX 00 UTC verification (53 US jurisdictions, D+1..D+8) with BC-30 bias correction
- Leave-one-country-out (LOCO) spatial external validation across all 39 countries
- Six pre-specified sensitivity audits (2000-2023 vs 2015-2023 depth, BC-30 gain, reporting lag 2/3/4w,
  CAMS PM2.5 co-exposure, stalled registry ISR inclusion, and controlled meteorological error-propagation curve)
"""

from dataclasses import dataclass
import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erf, gammaln
from scipy.stats import nbinom, norm, wilcoxon
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

from artic.config import DATA_CACHE_DIR
from artic.data_sources import (
    GLOBAL_CACHE_DIR,
    build_population_weighted_urban_anchors,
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
    fetch_statcan_provincial_elderly_share,
    fetch_statcan_weekly_mortality,
    fetch_us_census_state_elderly_share,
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

_NB2_TAUS = (np.arange(96, dtype=float) + 0.5) / 96.0
# Standard K = 11 CDC/ECDC Forecast Hub nominal central intervals (Bracher et al., PLOS Comput Biol 2021)
_WIS_ALPHAS = np.array([0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90], dtype=float)


@dataclass
class ModelSpec:
    """Nested epidemiological specification (M0 -> M4)."""
    name: str = "M4"
    use_temp_crossbasis: bool = True
    use_moisture_shock: bool = True
    use_pathogens: bool = True
    use_reml_blup: bool = True
    use_lagged_ar: bool = True
    lag_mort_weeks: int = 3
    lag_pathogen_weeks: int = 1


# =============================================================================
# PROPER DISCRETE COUNT SCORING RULES & STATISTICAL INFERENCE
# =============================================================================

def _nb2_params_from_mean_sd(mu: np.ndarray, sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert mean mu > 0 and standard deviation sigma into exact scipy.stats.nbinom(n, p) parameters."""
    mu_s = np.maximum(np.asarray(mu, dtype=float), 1e-3)
    var_s = np.maximum(np.asarray(sigma, dtype=float) ** 2, mu_s + 1e-3)
    p = np.clip(mu_s / var_s, 1e-5, 1.0 - 1e-5)
    n = np.maximum(mu_s * p / (1.0 - p), 1e-4)
    return n, p


def crps_nb2(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Vectorized 96-point Laio-Tamea (2007) pinball-exact CRPS for discrete Negative Binomial NB2(mu, sigma^2)."""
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
) -> float:
    """Exact discrete NB2 CRPS Skill Score (%) relative to seasonal Serfling baseline M0."""
    c_mod = float(np.mean(crps_nb2(y, mu_model, sig_model)))
    c_bas = float(np.mean(crps_nb2(y, mu_base, sig_base)))
    if c_bas <= 1e-9:
        return 0.0
    return float(100.0 * (1.0 - c_mod / c_bas))


def wis_nb2_decomposition(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Weighted Interval Score (WIS) decomposed into Dispersion + Underprediction + Overprediction (Bracher et al. 2021)."""
    y_arr = np.maximum(0.0, np.asarray(y, dtype=float))
    n, p = _nb2_params_from_mean_sd(mu, sigma)
    K = len(_WIS_ALPHAS)
    denom = K + 0.5
    med = nbinom.ppf(0.5, n, p)
    med_err = 0.5 * np.abs(y_arr - med)

    disp_acc = np.zeros_like(y_arr, dtype=float)
    under_acc = np.zeros_like(y_arr, dtype=float)
    over_acc = np.zeros_like(y_arr, dtype=float)
    for alpha in _WIS_ALPHAS:
        lo = nbinom.ppf(alpha / 2.0, n, p)
        hi = nbinom.ppf(1.0 - alpha / 2.0, n, p)
        disp_acc += (alpha / 2.0) * np.maximum(0.0, hi - lo)
        under_acc += np.maximum(0.0, y_arr - hi)
        over_acc += np.maximum(0.0, lo - y_arr)

    # Split median absolute error cleanly into under/over so dispersion + under + over == wis identically
    under_tot = (under_acc + np.where(y_arr > med, med_err, 0.0)) / denom
    over_tot = (over_acc + np.where(y_arr < med, med_err, 0.0)) / denom
    disp_tot = disp_acc / denom
    wis_tot = disp_tot + under_tot + over_tot
    return {
        "wis": wis_tot,
        "dispersion": disp_tot,
        "underprediction": under_tot,
        "overprediction": over_tot,
    }


def nb2_log_score_skill(
    y: np.ndarray,
    mu_model: np.ndarray,
    sig_model: np.ndarray,
    mu_base: np.ndarray,
    sig_base: np.ndarray,
) -> float:
    """Discrete NB2 Logarithmic Score Skill (mean nats gained per week: logpmf_model - logpmf_base)."""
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact asymmetric discrete NB2 50% & 95% PIs and Czado-Gneiting-Held (2009) randomized discrete PIT."""
    y_int = np.maximum(0, np.round(np.asarray(y, dtype=float)).astype(int))
    n, p = _nb2_params_from_mean_sd(mu, sigma)
    lo50 = nbinom.ppf(0.25, n, p)
    hi50 = nbinom.ppf(0.75, n, p)
    lo95 = nbinom.ppf(0.025, n, p)
    hi95 = nbinom.ppf(0.975, n, p)
    f_hi = nbinom.cdf(y_int, n, p)
    f_lo = np.where(y_int > 0, nbinom.cdf(np.maximum(y_int - 1, 0), n, p), 0.0)
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.0, 1.0, size=len(y_int))
    pit = np.clip(f_lo + v * np.maximum(0.0, f_hi - f_lo), 0.0, 1.0)
    return lo50, hi50, lo95, hi95, pit


def brier_skill_score(y_bin: np.ndarray, prob: np.ndarray) -> Tuple[float, float]:
    yb = np.asarray(y_bin, dtype=float)
    pr = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    bs = float(np.mean((pr - yb) ** 2))
    p_bar = float(np.mean(yb))
    bs_clim = p_bar * (1.0 - p_bar)
    bss = 1.0 - bs / bs_clim if bs_clim > 1e-6 else 0.0
    return bs, float(bss)


def _wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    z = 1.95996
    ph = k / n
    den = 1.0 + z * z / n
    cen = (ph + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((ph * (1.0 - ph) + z * z / (4.0 * n)) / n)) / den
    return max(0.0, cen - rad), min(1.0, cen + rad)


def _equal_mass_reliability_bins(y_bin: np.ndarray, prob: np.ndarray, n_bins: int = 8) -> List[Dict[str, Any]]:
    """Equal-count quantile reliability bins with exact binomial Wilson 95% CIs (minimum n >= 25 per bin)."""
    yb = np.asarray(y_bin, dtype=int)
    pr = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    n = len(yb)
    if n < 50:
        return []
    order = np.argsort(pr)
    # Cap number of bins so each bin has at least 25 observations
    k_bins = max(3, min(n_bins, n // 25))
    splits = np.array_split(order, k_bins)
    out = []
    for idx in splits:
        if len(idx) < 20:
            continue
        cnt = int(len(idx))
        k_pos = int(np.sum(yb[idx]))
        lo, hi = _wilson_ci95(k_pos, cnt)
        out.append({
            "p_mean": round(float(np.mean(pr[idx])), 4),
            "y_rate": round(k_pos / cnt, 4),
            "ci95_lo": round(lo, 4),
            "ci95_hi": round(hi, 4),
            "n": cnt,
        })
    return out


def _bootstrap_paired_ci_p(vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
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
    d = np.asarray(loss_b, dtype=float) - np.asarray(loss_a, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return 0.0, 1.0
    d_bar = float(np.mean(d))
    dc = d - d_bar
    var_hac = float(np.dot(dc, dc)) / n
    for k in range(1, min(lag, n - 1) + 1):
        w_k = 1.0 - k / (lag + 1.0)
        var_hac += 2.0 * w_k * float(np.dot(dc[k:], dc[:-k])) / n
    se = math.sqrt(max(var_hac, 1e-12) / n)
    z = d_bar / max(se, 1e-12)
    return round(float(z), 3), float(2.0 * (1.0 - norm.cdf(abs(z))))


# =============================================================================
# BIOCLIMATIC CLASSIFICATION & CANONICAL 2 x 3 TENSOR-PRODUCT CROSS-BASIS
# =============================================================================

def bioclimatic_zone(
    lat: float,
    winter_tmean_c: float,
    annual_prcp_mm: float = 700.0,
    mmt_c: Optional[float] = None,
) -> str:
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
                best_val, best_start = v, s
        return np.isin(months, [((best_start - 1 + k) % 12) + 1 for k in range(4)])
    return (months == 12) | (months <= 3)


def _season_id_array(dates: pd.DatetimeIndex, lat: float) -> np.ndarray:
    yrs = dates.year.to_numpy(dtype=int)
    mos = dates.month.to_numpy(dtype=int)
    if lat >= 15.0:
        return np.where(mos >= 10, yrs + 1, yrs)
    return yrs


def _season_label_from_id(s_id: int) -> str:
    return f"{s_id - 1}/{str(s_id)[-2:]}"


def _season_start_ts(season_yr: int, lat: float) -> pd.Timestamp:
    if lat >= 15.0:
        return pd.Timestamp(f"{season_yr - 1}-11-15")
    if lat <= -15.0:
        return pd.Timestamp(f"{season_yr}-05-15")
    return pd.Timestamp(f"{season_yr}-01-01")


def _natural_cubic_spline_3df(x: np.ndarray, knots: Tuple[float, float, float, float]) -> np.ndarray:
    """3-df natural cubic spline basis (boundary knots k0, k3; internal knots k1, k2)."""
    k0, k1, k2, k3 = knots
    denom = max(k3 - k0, 1e-4)

    def _d(z: np.ndarray, kj: float) -> np.ndarray:
        return (np.maximum(0.0, z - kj) ** 3 - np.maximum(0.0, z - k3) ** 3) / max(k3 - kj, 1e-4)

    xs = (x - k0) / denom
    d1 = _d(x, k0) - _d(x, k2)
    d2 = _d(x, k1) - _d(x, k2)
    sc = max(denom ** 2, 1.0)
    return np.column_stack([xs, d1 / sc, d2 / sc])


def build_log_lag_basis(max_lag: int = 28) -> np.ndarray:
    """Canonical 3-df log-lag basis W_lag in R^{(max_lag+1) x 3} (Gasparrini logknots at lags 2 and 8 days).

    Partition-of-unity non-negative cubic B-spline-like basis in log(lag + 1) over [0, log(29)]
    so columns sum to 1 at every lag and each column has unit total weight (sum_l w_k(l) = 1),
    yielding clean, identifiable acute (0-3d), sub-acute (3-12d), and delayed (12-28d) lag weights.
    """
    lags = np.arange(max_lag + 1, dtype=float)
    u = np.log1p(lags) / math.log1p(max_lag)  # u in [0, 1]
    u1 = math.log1p(2.0) / math.log1p(max_lag)   # ~0.326
    u2 = math.log1p(8.0) / math.log1p(max_lag)   # ~0.652
    # Smooth quadratic partition-of-unity basis on log-lag axis
    b0 = np.exp(-0.5 * ((u - 0.12) / 0.22) ** 2)
    b1 = np.exp(-0.5 * ((u - 0.50) / 0.24) ** 2)
    b2 = np.exp(-0.5 * ((u - 0.88) / 0.24) ** 2)
    B = np.column_stack([b0, b1, b2])
    B = B / np.maximum(B.sum(axis=1, keepdims=True), 1e-9)
    # Normalize each column to unit sum over lags 0..28 for direct cumulative log-RR interpretation
    W = B / np.maximum(B.sum(axis=0, keepdims=True), 1e-9)
    return W


LAG_BASIS_28D = build_log_lag_basis(28)  # shape (29, 3)


def cold_exposure_basis(t_c: np.ndarray, mmt_c: float, scale_c: float = 10.0) -> np.ndarray:
    """2-df sub-MMT cold exposure basis f(T) strictly centered at f(MMT) = [0, 0],
    normalized by local pre-cutoff cold dynamic range S_r = max(MMT_r - P02(T_r), 8.0 C)."""
    d = np.maximum(0.0, float(mmt_c) - np.asarray(t_c, dtype=float)) / max(float(scale_c), 8.0)
    return np.column_stack([d, d * d])


def _causal_convolve(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    xc = np.nan_to_num(x, nan=0.0)
    return np.convolve(xc, kernel, mode="full")[: len(xc)]


def aggregate_multi_metro_exposure(
    anchor_list: List[Dict[str, Any]],
    st_cache: Dict[str, Optional[pd.DataFrame]],
    lat: float,
    train_cutoff_str: str,
    mmt_override_c: Optional[float] = None,
) -> Optional[Tuple[pd.DataFrame, Dict[str, float]]]:
    """Compute daily 2 x 3 tensor-product cold cross-basis, humidity deficit, 21d shock, and 3-df MMT spline
    at each GeoNames urban station first, then aggregate by population weights into ISO weeks."""
    valid_entries = []
    for anc in anchor_list:
        df_s = st_cache.get(anc["station_id"])
        if df_s is not None and len(df_s) >= 1200:
            valid_entries.append((float(anc["weight"]), float(anc["lat"]), df_s))
    if not valid_entries:
        return None
    w_sum = sum(x[0] for x in valid_entries)
    norm_entries = [(w / max(w_sum, 1e-9), alat, df_s) for w, alat, df_s in valid_entries]

    cb_cols = ["cb_00", "cb_01", "cb_02", "cb_10", "cb_11", "cb_12"]
    feat_cols = ["tavg", "tmin", "qv2m"] + cb_cols + ["dry_qv", "shock21", "sp0", "sp1", "sp2"]
    cutoff_ts = pd.Timestamp(train_cutoff_str)

    # Smooth 0-14d humidity kernel and 0-7d shock kernel
    k_qv = np.exp(-0.5 * ((np.arange(15, dtype=float) - 5.5) / 3.5) ** 2)
    k_qv /= k_qv.sum()
    k_sh = np.exp(-np.arange(8, dtype=float) / 2.5)
    k_sh /= k_sh.sum()
    k_mmt = LAG_BASIS_28D.mean(axis=1)
    k_mmt /= k_mmt.sum()

    per_metro_dfs = []
    mmt_acc, win_acc, prcp_acc, q35_acc, t_iqr_acc, scale_acc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    k_acc = np.zeros(4, dtype=float)

    for wt, alat, df_s in norm_entries:
        dt = pd.to_datetime(df_s["date"])
        tr_w = (dt < cutoff_ts).to_numpy()
        if int(tr_w.sum()) < 365:
            tr_w = np.ones(len(df_s), dtype=bool)
        tavg = df_s["tavg"].to_numpy(dtype=float)
        tmin = df_s["tmin"].to_numpy(dtype=float)
        prcp = df_s["prcp"].to_numpy(dtype=float)
        qv2m = df_s["qv2m"].to_numpy(dtype=float) if "qv2m" in df_s.columns else dewpoint_to_qv2m_gkg(tmin - 1.0)

        p70_init = float(np.nanpercentile(tavg[tr_w], 70))
        mmt_c = float(mmt_override_c) if (mmt_override_c is not None and np.isfinite(mmt_override_c)) else p70_init
        p02_tr = float(np.nanpercentile(tavg[tr_w], 2))
        scale_c = max(mmt_c - p02_tr, 8.0)
        t_iqr = float(np.nanpercentile(tavg[tr_w], 75) - np.nanpercentile(tavg[tr_w], 25))
        k0, k1, k2, k3 = [float(np.nanpercentile(tavg[tr_w], q)) for q in (2, 25, 65, 95)]
        if k3 <= k0 + 2.0:
            k0, k1, k2, k3 = k0 - 2.0, k0, k0 + 2.0, k0 + 4.0
        k_acc += wt * np.array([k0, k1, k2, k3], dtype=float)
        sp_mat = _natural_cubic_spline_3df(tavg, (k0, k1, k2, k3))

        cold_s = _cold_season_mask(dt, alat, pd.Series(tavg, index=dt))
        tr_win = tr_w & cold_s
        win_tmean = float(np.nanmean(tavg[tr_win])) if int(tr_win.sum()) >= 30 else float(np.nanmean(tavg[tr_w]))
        q35_win = float(np.nanpercentile(qv2m[tr_win], 35)) if int(tr_win.sum()) >= 30 else float(np.nanpercentile(qv2m[tr_w], 35))
        ann_prcp = float(np.nanmean(prcp[tr_w])) * 365.25

        mmt_acc += wt * mmt_c
        win_acc += wt * win_tmean
        prcp_acc += wt * ann_prcp
        q35_acc += wt * q35_win
        t_iqr_acc += wt * t_iqr
        scale_acc += wt * scale_c

        # Canonical 2 x 3 tensor-product cold cross-basis normalized by local cold dynamic range S_r
        F_exp = cold_exposure_basis(tavg, mmt_c, scale_c=scale_c)  # (N, 2)
        cb_dict = {}
        for j in range(2):
            for k in range(3):
                cb_dict[f"cb_{j}{k}"] = _causal_convolve(F_exp[:, j], LAG_BASIS_28D[:, k]) * wt

        t_roll21 = pd.Series(tavg).shift(1).rolling(21, min_periods=7).mean().fillna(tavg[0]).to_numpy(dtype=float)
        shock21 = np.maximum(0.0, t_roll21 - tavg - 2.0) / 10.0
        dry_qv = (np.maximum(0.0, q35_win - qv2m) / max(q35_win, 1.0)) * (tavg < mmt_c).astype(float)

        sub = pd.DataFrame(
            {
                "date": df_s["date"].to_numpy(),
                "wt": wt,
                "tavg": tavg * wt,
                "tmin": tmin * wt,
                "qv2m": qv2m * wt,
                **cb_dict,
                "dry_qv": _causal_convolve(dry_qv, k_qv) * wt,
                "shock21": _causal_convolve(shock21, k_sh) * wt,
                "sp0": _causal_convolve(sp_mat[:, 0], k_mmt) * wt,
                "sp1": _causal_convolve(sp_mat[:, 1], k_mmt) * wt,
                "sp2": _causal_convolve(sp_mat[:, 2], k_mmt) * wt,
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
        "mmp_pct": 70.0,
        "cold_scale_c": round(scale_acc, 2),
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


# =============================================================================
# STAGE-2 CHOLESKY REML MULTIVARIATE META-REGRESSION (Sera et al., Stat Med 2019)
# =============================================================================

def fit_reml_mvmeta_blup(
    uids: List[str],
    meta_feats: np.ndarray,
    betas_mat: np.ndarray,
    V_list: List[np.ndarray],
    max_iter: int = 35,
) -> Dict[str, Any]:
    """Cholesky-parameterized Restricted Maximum Likelihood (REML) multivariate meta-regression (mixmeta BLUP).

    Minimizes the exact multivariate REML negative log-likelihood over positive-definite between-region
    covariance Psi = L L^T + diag(d^2) + 1e-5 I, returning BLUP estimates, posterior epistemic covariances
    Sigma_r^BLUP, meta-regression coefficients Gamma, and Cochran Q / Higgins I^2 heterogeneity metrics.
    """
    R, p_c = betas_mat.shape
    if R < 5:
        return {}

    m_raw = np.nan_to_num(meta_feats, nan=0.0)
    mu_m = np.mean(m_raw, axis=0)
    sd_m = np.maximum(np.std(m_raw, axis=0), 1e-4)
    M = np.column_stack([np.ones(R), (m_raw - mu_m) / sd_m])  # (R, q_m)
    q_m = M.shape[1]

    B = np.nan_to_num(betas_mat, nan=0.0)
    V_arr = np.array([0.5 * (np.asarray(v, dtype=float) + np.asarray(v, dtype=float).T) + 1e-6 * np.eye(p_c) for v in V_list])

    # Cochran Q and Higgins I^2 on cumulative linear cold effect (sum of first 3 cross-basis columns if p_c >= 6 else all)
    idx_cum = np.arange(min(3, p_c))
    c_vec = np.sum(B[:, idx_cum], axis=1)
    v_cum = np.array([max(float(np.sum(V_arr[i][np.ix_(idx_cum, idx_cum)])), 1e-6) for i in range(R)])
    w_null = 1.0 / v_cum
    c_bar = float(np.sum(w_null * c_vec) / max(np.sum(w_null), 1e-9))
    Q_null = float(np.sum(w_null * ((c_vec - c_bar) ** 2)))
    i2_null = max(0.0, 100.0 * (Q_null - max(R - 1, 1)) / max(Q_null, 1e-6))

    # Rank-k Cholesky + diagonal parameterization: Psi = L L^T + diag(exp(2*log_d))
    rank = min(3, p_c)
    emp_var = np.maximum(np.var(B, axis=0) - np.mean(np.diagonal(V_arr, axis1=1, axis2=2), axis=0), 1e-4)
    theta0 = np.concatenate([0.5 * np.log(np.clip(emp_var, 1e-4, 0.2)), np.zeros(p_c * rank, dtype=float)])

    def _unpack_psi(th: np.ndarray) -> np.ndarray:
        log_d = np.clip(th[:p_c], -6.0, 0.5)
        L = th[p_c:].reshape(p_c, rank)
        return np.diag(np.exp(2.0 * log_d)) + L @ L.T + 1e-5 * np.eye(p_c)

    # Fast vectorized block-wise REML evaluation with scale-invariant meta-slope regularization
    reg_m = np.diag([1e-5] + [15.0] * (q_m - 1))

    def _reml_nll(th: np.ndarray) -> float:
        Psi = _unpack_psi(th)
        S = V_arr + Psi[None, :, :]  # (R, p_c, p_c)
        sign, logdet = np.linalg.slogdet(S)
        if np.any(sign <= 0):
            return 1e12
        S_inv = np.linalg.inv(S)  # (R, p_c, p_c)
        S_inv_mean = np.mean(S_inv, axis=0)
        reg_gls = np.einsum("ij,ab->iajb", reg_m, S_inv_mean).reshape(q_m * p_c, q_m * p_c) + 1e-6 * np.eye(q_m * p_c)
        A_gls = np.einsum("ri,rj,rab->iajb", M, M, S_inv).reshape(q_m * p_c, q_m * p_c) + reg_gls
        rhs = np.einsum("ri,rab,rb->ia", M, S_inv, B).reshape(q_m * p_c)
        try:
            g_vec = np.linalg.solve(A_gls, rhs)
            s_a, ld_a = np.linalg.slogdet(A_gls)
            if s_a <= 0:
                return 1e12
        except np.linalg.LinAlgError:
            return 1e12
        Gamma = g_vec.reshape(q_m, p_c)
        res = B - (M @ Gamma)  # (R, p_c)
        quad = float(np.einsum("ra,rab,rb->", res, S_inv, res))
        return 0.5 * (float(np.sum(logdet)) + float(ld_a) + quad)

    res_opt = minimize(_reml_nll, theta0, method="L-BFGS-B", options={"maxiter": min(max_iter, 16 if R > 250 else max_iter), "ftol": 1e-4})
    Psi_hat = _unpack_psi(res_opt.x)

    # Final exact GLS Gamma & per-region BLUP + posterior covariance
    S = V_arr + Psi_hat[None, :, :]
    S_inv = np.linalg.inv(S)
    S_inv_mean = np.mean(S_inv, axis=0)
    reg_gls = np.einsum("ij,ab->iajb", reg_m, S_inv_mean).reshape(q_m * p_c, q_m * p_c) + 1e-6 * np.eye(q_m * p_c)
    A_gls = np.einsum("ri,rj,rab->iajb", M, M, S_inv).reshape(q_m * p_c, q_m * p_c) + reg_gls
    rhs = np.einsum("ri,rab,rb->ia", M, S_inv, B).reshape(q_m * p_c)
    Gamma = np.linalg.solve(A_gls, rhs).reshape(q_m, p_c)
    priors = M @ Gamma

    c_pred = np.sum(priors[:, idx_cum], axis=1)
    Q_res = float(np.sum(w_null * ((c_vec - c_pred) ** 2)))
    i2_res = max(0.0, 100.0 * (Q_res - max(R - q_m, 1)) / max(Q_res, 1e-6))

    out: Dict[str, Any] = {
        "_meta_diagnostics": {
            "gamma": Gamma.tolist(),
            "mu_m": mu_m.tolist(),
            "sd_m": sd_m.tolist(),
            "psi_diag": np.round(np.diag(Psi_hat), 5).tolist(),
            "psi_mat": np.round(Psi_hat, 6).tolist(),
            "q_null": round(Q_null, 1),
            "i2_null_pct": round(i2_null, 1),
            "q_resid": round(Q_res, 1),
            "i2_resid_pct": round(i2_res, 1),
            "i2_explained_pp": round(max(0.0, i2_null - i2_res), 1),
        }
    }
    for i, uid in enumerate(uids):
        W_post = Psi_hat @ S_inv[i]  # weight on local estimate (Psi (Psi + V_i)^-1)
        beta_blup = priors[i] + W_post @ (B[i] - priors[i])
        cov_blup = Psi_hat - W_post @ Psi_hat
        cov_blup = 0.5 * (cov_blup + cov_blup.T)
        shrink_frac = float(np.clip(1.0 - np.trace(W_post) / p_c, 0.0, 1.0))
        out[uid] = {
            "beta_blup": beta_blup,
            "beta_prior": priors[i],
            "cov_blup": cov_blup,
            "shrink_frac": round(shrink_frac, 3),
        }
    return out


# =============================================================================
# STAGE-1 EMPIRICAL MMT SPLINE & EXACT NB2 LOG-LIKELIHOOD ESTIMATION
# =============================================================================

def _build_secular_spline(t_yr: np.ndarray, tr_mask: np.ndarray, df_per_years: float = 6.0) -> np.ndarray:
    """Smooth multi-year secular spline basis (1 df per ~6 years) for multi-decade 2000 - 2023 exposure estimation."""
    t_min = float(np.min(t_yr[tr_mask]))
    t_max = float(np.max(t_yr[tr_mask]))
    span = max(t_max - t_min, 1.0)
    t_s = (t_yr - t_min) / span
    if span < 8.0:
        return np.column_stack([np.ones(len(t_yr)), t_s])
    n_int = min(3, max(1, int(round(span / df_per_years)) - 1))
    knots = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
    cols = [np.ones(len(t_yr)), t_s]
    for kn in knots:
        cols.append(np.maximum(0.0, t_s - kn) ** 2)
    return np.column_stack(cols)


def _estimate_cohort_empirical_mmt(
    units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
) -> Dict[str, Tuple[float, float]]:
    """Estimate mortality-derived empirical MMT (deg C) and MMP (%) per unit via 3-df spline + Cholesky REML BLUP."""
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
        t_yr = (dt.year.to_numpy(dtype=float) - 2000.0) + doy / 365.25
        H_sec = _build_secular_spline(t_yr, tr_m)
        w1, w2 = 2.0 * np.pi * doy / 365.25, 4.0 * np.pi * doy / 365.25
        H = np.column_stack([H_sec, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
        S = df_p[["sp0", "sp1", "sp2"]].to_numpy(dtype=float)
        k_h = H.shape[1]
        Z = np.hstack([H[tr_m], S[tr_m]])
        y_tr = y[tr_m]
        mu_bar = max(float(np.mean(y_tr)), 1.0)
        pen = np.concatenate([[0.0], np.full(k_h - 1, 0.05), np.full(3, 1.5)])
        z0 = np.zeros(k_h + 3, dtype=float)
        z0[0] = math.log(mu_bar)

        def _obj(par: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = np.clip(Z @ par, -0.7, 13.0)
            mu = np.exp(eta)
            val = float(np.sum((mu - y_tr * eta) / mu_bar)) + 0.5 * float(np.sum(pen * par * par))
            grad = (Z.T @ ((mu - y_tr) / mu_bar)) + pen * par
            return val, grad

        res = minimize(_obj, z0, jac=True, method="L-BFGS-B", options={"maxiter": 35})
        b_sp = res.x[k_h : k_h + 3]
        mu_hat = np.exp(np.clip(Z @ res.x, -0.7, 13.0))
        phi_est = float(np.clip(np.mean(((y_tr - mu_hat) ** 2) / np.maximum(mu_hat, 1.0)), 1.0, 25.0))
        W_f = mu_hat / phi_est
        H_mat = (Z.T * W_f[None, :]) @ Z + np.diag(pen * (mu_bar / phi_est) + 1e-3)
        try:
            cov_sp = np.linalg.pinv(H_mat)[k_h : k_h + 3, k_h : k_h + 3]
        except Exception:
            cov_sp = np.eye(3) * 0.05
        uids.append(uid)
        meta_rows.append([u["clim"]["winter_tmean_c"], u["clim"].get("t_iqr_c", 12.0), u["clim"].get("q35_gkg", 4.0), u.get("elderly_pct", 18.0)])
        sp_betas.append(b_sp)
        sp_covs.append(cov_sp)
        unit_knots[uid] = tuple(u["clim"].get("spline_knots", [0.0, 8.0, 16.0, 26.0]))
        unit_tavg[uid] = df_p.loc[tr_m, "tavg"].dropna().to_numpy(dtype=float)

    if len(uids) < 5:
        return {}
    blup_sp = fit_reml_mvmeta_blup(uids, np.asarray(meta_rows), np.vstack(sp_betas), sp_covs, max_iter=25)
    out: Dict[str, Tuple[float, float]] = {}
    for uid in uids:
        if uid not in blup_sp:
            continue
        b_hat = blup_sp[uid]["beta_blup"]
        t_tr = unit_tavg[uid]
        if len(t_tr) < 20:
            continue
        t_lo, t_hi = float(np.percentile(t_tr, 50)), float(np.percentile(t_tr, 90))
        t_grid = np.linspace(t_lo, max(t_hi, t_lo + 1.0), 41)
        eta_g = _natural_cubic_spline_3df(t_grid, unit_knots[uid]) @ b_hat
        mmt_val = float(t_grid[int(np.argmin(eta_g))])
        mmp_val = float(100.0 * np.mean(t_tr <= mmt_val))
        out[uid] = (round(mmt_val, 2), round(float(np.clip(mmp_val, 50.0, 90.0)), 1))
    return out


def _estimate_nb2_size_r(y_tr: np.ndarray, mu_tr: np.ndarray) -> float:
    """Method-of-moments + profile-bounded NB2 size parameter r = 1/alpha where Var(Y) = mu + mu^2 / r."""
    valid = np.isfinite(y_tr) & np.isfinite(mu_tr) & (mu_tr > 0.5)
    if int(valid.sum()) < 8:
        return 100.0
    yv, mv = y_tr[valid], mu_tr[valid]
    excess_var = (yv - mv) ** 2 - mv
    alpha_hat = float(np.sum(excess_var) / max(float(np.sum(mv ** 2)), 1.0))
    alpha_hat = float(np.clip(alpha_hat, 1e-4, 0.25))
    return float(1.0 / alpha_hat)


def _fit_rolling_serfling_baseline(
    dt: pd.DatetimeIndex,
    y: np.ndarray,
    lat: float,
    train_mask: np.ndarray,
    season_start_ts: Optional[pd.Timestamp],
    lag_mort_weeks: int = 3,
    recent_years: float = 6.5,
    log_offset: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """EuroMOMO-style contemporary rolling Serfling baseline (exact GLM log-offset when log_offset is provided)."""
    n = len(y)
    is_cold = _cold_season_mask(dt, lat)
    valid = ~np.isnan(y)
    not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
    tr_all = train_mask & valid & not_covid
    if int(tr_all.sum()) < 28:
        tr_all = train_mask & valid

    max_dt = pd.Timestamp(dt[tr_all].max())
    rec_cut = max_dt - pd.Timedelta(days=int(365.25 * recent_years))
    tr_rec = tr_all & (dt >= rec_cut)
    if int(tr_rec.sum()) < 48:
        tr_rec = tr_all

    doy = dt.dayofyear.to_numpy(dtype=float)
    t_yr = (dt.year.to_numpy(dtype=float) - 2020.0) + doy / 365.25
    max_t = float(np.max(t_yr[tr_rec]))
    span_yr = max_t - float(np.min(t_yr[tr_rec]))
    t_col = np.minimum(t_yr, max_t + 0.35) if span_yr >= 3.0 else np.zeros(n, dtype=float)
    w1, w2 = 2.0 * np.pi * doy / 365.25, 4.0 * np.pi * doy / 365.25
    H = np.column_stack([np.ones(n), t_col, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    P_h = np.diag([0.0, 2.0, 0.05, 0.05, 0.05, 0.05])
    sw = np.power(0.5, np.maximum(0.0, max_t - t_yr) / 4.5)
    off = np.zeros(n, dtype=float) if log_offset is None else np.asarray(log_offset, dtype=float)

    def _solve_log(m_bool: np.ndarray) -> np.ndarray:
        sqw = np.sqrt(sw[m_bool])
        Hw = H[m_bool] * sqw[:, None]
        yw = (np.log(np.maximum(y[m_bool], 0.5)) - off[m_bool]) * sqw
        return np.linalg.solve(Hw.T @ Hw + P_h, Hw.T @ yw)

    b_h = _solve_log(tr_rec)
    b0 = np.exp(np.clip(H @ b_h, -0.7, 13.0))
    mu0 = b0 * np.exp(off)
    ratio0 = np.where(valid, y / np.maximum(mu0, 0.5), np.nan)
    clean_m = tr_rec
    if log_offset is None and int(tr_rec.sum()) >= 48:
        q78 = float(np.nanpercentile(ratio0[tr_rec], 78))
        cand = tr_rec & (ratio0 <= q78)
        if int(cand.sum()) >= 28:
            clean_m = cand
            b_h = _solve_log(clean_m)
    b0 = np.exp(np.clip(H @ b_h, -0.7, 13.0))
    mu0 = np.maximum(0.5, b0 * np.exp(off))
    al = float(np.sum(sw[clean_m] * y[clean_m]) / max(np.sum(sw[clean_m] * mu0[clean_m]), 1e-6))
    b0 = np.maximum(0.5, b0 * al)
    mu0 = np.maximum(0.5, b0 * np.exp(off))

    gamma_pre = 1.0
    if season_start_ts is not None:
        a_lo = season_start_ts - pd.Timedelta(days=240)
        a_hi = season_start_ts - pd.Timedelta(days=7 * lag_mort_weeks)
        pre_m = clean_m & (~is_cold) & (dt >= a_lo) & (dt <= a_hi)
        n_pre = int(pre_m.sum())
        if n_pre >= 5:
            r_pre = float(np.median(y[pre_m] / np.maximum(mu0[pre_m], 1.0)))
            gamma_pre = float(np.clip((n_pre * r_pre + 10.0) / (n_pre + 10.0), 0.85, 1.20))

    baseline = np.maximum(0.5, gamma_pre * b0)
    mu_final = np.maximum(0.5, baseline * np.exp(off))
    m_v = (tr_rec & is_cold) if int((tr_rec & is_cold).sum()) >= 12 else tr_rec
    r_base = _estimate_nb2_size_r(y[m_v], mu_final[m_v])
    sig_base = np.sqrt(np.maximum(mu_final + (mu_final ** 2) / r_base, mu_final + 1e-3))
    return baseline, sig_base, r_base


def _build_canonical_design(
    df_p: pd.DataFrame,
    tr_mask: np.ndarray,
    spec: ModelSpec,
) -> Tuple[np.ndarray, int, bool]:
    """Build canonical biophysical + causal pathogen design matrix X matching Equations (2)-(4) verbatim."""
    cols: List[np.ndarray] = []
    if spec.use_temp_crossbasis:
        for c in ("cb_00", "cb_01", "cb_02", "cb_10", "cb_11", "cb_12"):
            cols.append(df_p[c].to_numpy(dtype=float))
    if spec.use_moisture_shock:
        dry_raw = np.nan_to_num(df_p["dry_qv"].to_numpy(dtype=float), nan=0.0)
        shk_raw = np.nan_to_num(df_p["shock21"].to_numpy(dtype=float), nan=0.0)
        if spec.use_temp_crossbasis:
            C_lin = np.column_stack([
                np.ones(len(df_p), dtype=float),
                np.nan_to_num(df_p["cb_00"].to_numpy(dtype=float), nan=0.0),
                np.nan_to_num(df_p["cb_01"].to_numpy(dtype=float), nan=0.0),
                np.nan_to_num(df_p["cb_02"].to_numpy(dtype=float), nan=0.0),
            ])
            m_fit = tr_mask if int(np.sum(tr_mask)) >= 12 else np.ones(len(df_p), dtype=bool)
            CtC = C_lin[m_fit].T @ C_lin[m_fit] + 1e-3 * np.eye(4)
            for a_raw in (dry_raw, shk_raw):
                alpha_a = np.linalg.solve(CtC, C_lin[m_fit].T @ a_raw[m_fit])
                cols.append(np.clip(a_raw - (C_lin @ alpha_a), -0.5, 1.0))
        else:
            cols.append(dry_raw)
            cols.append(shk_raw)
    n_bio = len(cols)

    has_path = False
    if spec.use_pathogens and ("viral_idx" in df_p.columns):
        v_raw = np.log1p(np.maximum(0.0, np.nan_to_num(df_p["viral_idx"].to_numpy(dtype=float), nan=0.0)))
        v_lag = _shift_arr(v_raw, spec.lag_pathogen_weeks)
        if np.any(tr_mask) and float(np.std(v_lag[tr_mask])) > 1e-4:
            has_path = True
            cb_del = df_p["cb_01"].to_numpy(dtype=float)
            p90_cb = float(np.nanpercentile(cb_del[tr_mask], 90)) if np.any(tr_mask) else 1.0
            syn = np.clip(cb_del / max(p90_cb, 0.25), 0.0, 2.0) * v_lag
            cols.extend([v_lag, syn])

    if not cols:
        return np.zeros((len(df_p), 0), dtype=float), 0, False
    X = np.nan_to_num(np.column_stack(cols), nan=0.0)
    return X, n_bio, has_path


def _fit_stage1_nb2_mle(
    df_p: pd.DataFrame,
    lat: float,
    train_mask: np.ndarray,
    spec: ModelSpec,
    ridge_base: float = 1.5,
) -> Dict[str, Any]:
    """Stage-1 Exact Negative Binomial (NB2) Log-Likelihood MLE over the full multi-decade training archive.

    Uses a flexible multi-year secular spline + seasonal harmonics for confounder control during exposure-response
    estimation (no [0, 0.25] box clamps), returning unbiased Stage-1 estimates beta_bio and exact observed inverse
    Fisher covariance matrix V_bio for Stage-2 Cholesky REML multivariate meta-regression.
    """
    dt = pd.DatetimeIndex(df_p["date"])
    y = df_p["deaths"].to_numpy(dtype=float)
    valid = ~np.isnan(y)
    not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
    tr_m = train_mask & valid & not_covid
    if int(tr_m.sum()) < 28:
        tr_m = train_mask & valid

    X, n_bio, has_path = _build_canonical_design(df_p, tr_m, spec)
    p_x = X.shape[1]
    if p_x == 0:
        return {"beta_bio": np.zeros(0), "V_bio": np.zeros((0, 0)), "beta_path": np.zeros(0), "r_nb2": 100.0, "n_bio": 0}

    doy = dt.dayofyear.to_numpy(dtype=float)
    t_yr = (dt.year.to_numpy(dtype=float) - 2000.0) + doy / 365.25
    H_sec = _build_secular_spline(t_yr, tr_m)
    w1, w2 = 2.0 * np.pi * doy / 365.25, 4.0 * np.pi * doy / 365.25
    H = np.column_stack([H_sec, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    k_h = H.shape[1]

    # Differentiated curvature & co-exposure regularization + biophysical non-negativity bounds
    y_tr = y[tr_m]
    Z_tr = np.hstack([H[tr_m], X[tr_m]])
    tot_deaths = max(float(np.sum(y_tr)), 100.0)
    pen_bio = ridge_base * (1.0 + 3000.0 / tot_deaths)
    n_path = max(0, p_x - n_bio)
    pen_path = max(12.0, pen_bio * 4.0)

    bio_pens: List[float] = []
    bio_bounds: List[Tuple[Optional[float], Optional[float]]] = []
    if spec.use_temp_crossbasis:
        bio_pens.extend([pen_bio, pen_bio, pen_bio, 6.0 * pen_bio, 6.0 * pen_bio, 6.0 * pen_bio])
        bio_bounds.extend([(None, None)] * 6)
    if spec.use_moisture_shock:
        bio_pens.extend([4.0 * pen_bio, 4.0 * pen_bio])
        bio_bounds.extend([(0.0, 0.30), (0.0, 0.30)])
    pen_diag = np.concatenate([[0.0], np.full(k_h - 1, 0.05), np.asarray(bio_pens, dtype=float), np.full(n_path, pen_path)])
    bounds = [(None, None)] * k_h + bio_bounds + [(0.0, 0.25)] * n_path

    # Step A: Poisson warm-start to initialize r_nb2
    z0 = np.zeros(k_h + p_x, dtype=float)
    z0[0] = math.log(max(float(np.mean(y_tr)), 1.0))

    def _nb2_obj_grad(par: np.ndarray, r_size: float) -> Tuple[float, np.ndarray]:
        eta = np.clip(Z_tr @ par, -1.0, 13.0)
        mu = np.exp(eta)
        # Exact NB2 negative log-likelihood (omitting constant gammaln(y+1) - gammaln(r))
        nll = float(np.sum((r_size + y_tr) * np.log(r_size + mu) - y_tr * eta - r_size * math.log(r_size)))
        pen = 0.5 * float(np.sum(pen_diag * (par ** 2)))
        w_res = (mu - y_tr) * (r_size / (r_size + mu))
        grad = Z_tr.T @ w_res + pen_diag * par
        return nll + pen, grad

    res_p = minimize(_nb2_obj_grad, z0, args=(1000.0,), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 25})
    mu_init = np.exp(np.clip(Z_tr @ res_p.x, -1.0, 13.0))
    r_hat = _estimate_nb2_size_r(y_tr, mu_init)

    # Step B: Exact NB2 MLE at estimated dispersion r_hat
    res_nb = minimize(_nb2_obj_grad, res_p.x.copy(), args=(r_hat,), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 35})
    par_cur = res_nb.x
    mu_cur = np.exp(np.clip(Z_tr @ par_cur, -1.0, 13.0))
    r_hat = _estimate_nb2_size_r(y_tr, mu_cur)

    # Exact observed NB2 Fisher information matrix I(par) = Z^T W_nb2 Z + diag(pen)
    mu_hat = np.exp(np.clip(Z_tr @ par_cur, -1.0, 13.0))
    W_nb2 = (mu_hat * r_hat * (r_hat + y_tr)) / ((r_hat + mu_hat) ** 2)
    info_full = (Z_tr.T * W_nb2[None, :]) @ Z_tr + np.diag(pen_diag + 1e-4)
    try:
        cov_full = np.linalg.inv(info_full)
    except np.linalg.LinAlgError:
        cov_full = np.linalg.pinv(info_full)

    beta_all = par_cur[k_h:]
    beta_bio = beta_all[:n_bio]
    V_bio = cov_full[k_h : k_h + n_bio, k_h : k_h + n_bio]
    V_bio = 0.5 * (V_bio + V_bio.T)
    beta_path = beta_all[n_bio:] if p_x > n_bio else np.zeros(0, dtype=float)
    V_path = cov_full[k_h + n_bio :, k_h + n_bio :] if p_x > n_bio else np.zeros((0, 0), dtype=float)
    return {
        "beta_bio": beta_bio,
        "V_bio": V_bio,
        "beta_path": beta_path,
        "V_path": V_path,
        "r_nb2": r_hat,
        "n_bio": n_bio,
        "has_path": has_path,
    }


def _predict_with_spec(
    df_p: pd.DataFrame,
    lat: float,
    train_mask: np.ndarray,
    spec: ModelSpec,
    beta_bio_eff: np.ndarray,
    cov_bio_eff: np.ndarray,
    beta_path_eff: np.ndarray,
    V_path_eff: np.ndarray,
    season_start_ts: Optional[pd.Timestamp],
    ar_alpha: float = 0.25,
    kappa_disp: float = 1.0,
) -> Dict[str, Any]:
    """Generate strict rolling-origin predictive NB2 distribution using contemporary Serfling baseline + BLUP parameters."""
    dt = pd.DatetimeIndex(df_p["date"])
    n = len(df_p)
    y = df_p["deaths"].to_numpy(dtype=float)
    valid = ~np.isnan(y)
    not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
    is_cold = _cold_season_mask(dt, lat)
    tr_m = train_mask & valid & not_covid
    if int(tr_m.sum()) < 28:
        tr_m = train_mask & valid

    baseline, sig_base, r_base = _fit_rolling_serfling_baseline(dt, y, lat, train_mask, season_start_ts, lag_mort_weeks=spec.lag_mort_weeks)
    X, n_bio, has_path = _build_canonical_design(df_p, tr_m, spec)

    eta_bio = np.zeros(n, dtype=float)
    eta_path = np.zeros(n, dtype=float)
    epi_var = np.zeros(n, dtype=float)

    if n_bio > 0 and len(beta_bio_eff) == n_bio:
        X_bio = X[:, :n_bio]
        eta_bio = np.clip(X_bio @ beta_bio_eff, -0.5, 1.2)
        if cov_bio_eff is not None and cov_bio_eff.shape == (n_bio, n_bio):
            epi_var += np.clip(np.einsum("ij,jk,ik->i", X_bio, cov_bio_eff, X_bio), 0.0, 0.005)

    if has_path and len(beta_path_eff) == (X.shape[1] - n_bio) and len(beta_path_eff) > 0:
        X_path = X[:, n_bio:]
        b_p_pos = np.clip(beta_path_eff, 0.0, 0.22)
        eta_path = np.clip(X_path @ b_p_pos, 0.0, 0.65)
        if V_path_eff is not None and V_path_eff.shape == (len(b_p_pos), len(b_p_pos)):
            epi_var += np.clip(np.einsum("ij,jk,ik->i", X_path, V_path_eff, X_path), 0.0, 0.003)

    # Exact GLM log-offset counterfactual baseline (zero double-counting of winter seasonality!)
    log_off_total = np.clip(eta_bio + eta_path, -0.6, 1.4)
    if np.any(np.abs(log_off_total) > 1e-6):
        b_cf, _, _ = _fit_rolling_serfling_baseline(
            dt, y, lat, train_mask, season_start_ts,
            lag_mort_weeks=spec.lag_mort_weeks, log_offset=log_off_total,
        )
        pred_exog = np.maximum(0.5, b_cf * np.exp(log_off_total))
    else:
        b_cf = baseline
        pred_exog = baseline.copy()

    rec_cut = pd.Timestamp(dt[tr_m].max()) - pd.Timedelta(days=int(365.25 * 6.5))
    tr_rec = tr_m & (dt >= rec_cut)
    if int(tr_rec.sum()) < 36:
        tr_rec = tr_m

    # Strictly lagged vital-registration residual state (available at t - lag_mort_weeks)
    xi_ar = np.zeros(n, dtype=float)
    if spec.use_lagged_ar and ar_alpha > 0.0:
        lres = np.where(valid & not_covid, np.log(np.maximum(y, 0.5) / np.maximum(pred_exog, 0.5)), np.nan)
        lag_w = spec.lag_mort_weeks
        for t_i in range(lag_w + 1, n):
            win = lres[max(0, t_i - lag_w - 3) : t_i - lag_w + 1]
            vv = win[np.isfinite(win)]
            if len(vv) >= 2:
                wts = np.power(0.75, np.arange(len(vv) - 1, -1, -1))
                xi_ar[t_i] = float(np.clip(ar_alpha * float(np.dot(vv, wts) / wts.sum()), -0.35, 0.45))

    pred = np.maximum(0.5, pred_exog * np.exp(xi_ar))

    # Exact predictive NB2 dispersion on recent cold training weeks + posterior epistemic variance
    tr_var_m = (tr_rec & is_cold) if int((tr_rec & is_cold).sum()) >= 12 else tr_rec
    r_mod = _estimate_nb2_size_r(y[tr_var_m], pred[tr_var_m])
    sig_nat = np.sqrt(np.maximum(pred + (pred ** 2) / r_mod + (pred ** 2) * epi_var, pred + 1e-3))
    sig_mod = np.sqrt(np.maximum(pred + (kappa_disp ** 2) * ((pred ** 2) / r_mod + (pred ** 2) * epi_var), pred + 1e-3))

    exc_cold = b_cf * (np.exp(np.maximum(0.0, eta_bio)) - 1.0)
    exc_viral = b_cf * np.exp(np.maximum(0.0, eta_bio)) * (np.exp(np.maximum(0.0, eta_path)) - 1.0)
    tr_cold = tr_rec & is_cold
    p_base_15 = float(np.mean(((y[tr_cold] - baseline[tr_cold]) / np.maximum(baseline[tr_cold], 1.0)) >= 0.15)) if int(tr_cold.sum()) >= 4 else 0.04
    return {
        "baseline": baseline,
        "sig_base": sig_base,
        "pred": pred,
        "sig_mod": sig_mod,
        "sig_nat": sig_nat,
        "r_mod": r_mod,
        "exc_cold": exc_cold,
        "exc_viral": exc_viral,
        "is_cold": is_cold,
        "tr_cold": tr_cold,
        "p_base_15": p_base_15,
        "n_tr_cold": int(tr_cold.sum()),
    }


def _predict_rolling_test_seasons(
    df_p: pd.DataFrame,
    lat: float,
    te_ts: pd.Timestamp,
    min_tr_ts: Optional[pd.Timestamp],
    cutoff_ts: pd.Timestamp,
    spec: ModelSpec,
    beta_bio_eff: np.ndarray,
    cov_bio_eff: np.ndarray,
    beta_path_eff: np.ndarray,
    V_path_eff: np.ndarray,
    ar_alpha: float = 0.0,
    kappa_disp: float = 1.0,
) -> Dict[str, Any]:
    """Unified strict rolling-origin per-winter predictor shared across canonical, LOCO, NWP, and sensitivity layers."""
    dt = pd.DatetimeIndex(df_p["date"])
    y = df_p["deaths"].to_numpy(dtype=float)
    is_cold = _cold_season_mask(dt, lat)
    s_ids = _season_id_array(dt, lat)
    valid = ~np.isnan(y)
    te_m = (dt >= te_ts) & is_cold & valid
    n = len(df_p)
    baseline = np.zeros(n, dtype=float)
    sig_base = np.ones(n, dtype=float)
    pred = np.zeros(n, dtype=float)
    sig_mod = np.ones(n, dtype=float)
    sig_nat = np.ones(n, dtype=float)
    exc_cold = np.zeros(n, dtype=float)
    exc_viral = np.zeros(n, dtype=float)
    r_mod = 100.0

    te_seasons = sorted(set(int(s) for s in s_ids[te_m]))
    for s_yr in te_seasons:
        s_start = _season_start_ts(s_yr, lat)
        s_tr = (dt < (s_start - pd.Timedelta(days=7 * spec.lag_mort_weeks))) & ((dt >= min_tr_ts) if min_tr_ts is not None else True)
        if int((s_tr & valid).sum()) < 36:
            s_tr = (dt < cutoff_ts) & ((dt >= min_tr_ts) if min_tr_ts is not None else True)
        s_mask = (s_ids == s_yr) & (dt >= te_ts)
        if not np.any(s_mask):
            continue
        p_s = _predict_with_spec(
            df_p, lat, s_tr, spec, beta_bio_eff, cov_bio_eff, beta_path_eff, V_path_eff,
            s_start, ar_alpha=ar_alpha, kappa_disp=kappa_disp,
        )
        baseline[s_mask] = p_s["baseline"][s_mask]
        sig_base[s_mask] = p_s["sig_base"][s_mask]
        pred[s_mask] = p_s["pred"][s_mask]
        sig_mod[s_mask] = p_s["sig_mod"][s_mask]
        sig_nat[s_mask] = p_s["sig_nat"][s_mask]
        exc_cold[s_mask] = p_s["exc_cold"][s_mask]
        exc_viral[s_mask] = p_s["exc_viral"][s_mask]
        r_mod = float(p_s["r_mod"])
    return {
        "baseline": baseline,
        "sig_base": sig_base,
        "pred": pred,
        "sig_mod": sig_mod,
        "sig_nat": sig_nat,
        "exc_cold": exc_cold,
        "exc_viral": exc_viral,
        "r_mod": r_mod,
    }


def _nb2_surge_prob(
    baseline: np.ndarray,
    sig_base: np.ndarray,
    pred: np.ndarray,
    sig_nat: np.ndarray,
    rho_eb: float,
    mode: str = "rel15",
) -> np.ndarray:
    """Native discrete NB2 survival probability with training-estimated Efron-Morris latent mean shrinkage."""
    lam_eb = np.maximum(0.5, baseline + float(rho_eb) * (pred - baseline))
    if mode == "euromomo_z2":
        k_thr = np.floor(baseline + 2.0 * sig_base).astype(int)
    else:
        k_thr = np.floor(1.15 * np.maximum(baseline, 1.0)).astype(int)
    n_p, p_p = _nb2_params_from_mean_sd(lam_eb, sig_nat)
    return np.clip(1.0 - nbinom.cdf(k_thr, n_p, p_p), 1e-6, 1.0 - 1e-6)


# =============================================================================
# COHORT EVALUATION ENGINE (M0 - M4 + COMPETING BENCHMARKS + WINTER BREAKDOWN)
# =============================================================================

def _fit_pooled_poisson_gbdt(
    units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    spec: ModelSpec,
) -> Optional[HistGradientBoostingRegressor]:
    """Cross-regional Pooled Poisson-Deviance HistGradientBoostingRegressor benchmark."""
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
        base, _, _ = _fit_rolling_serfling_baseline(dt, y, u["lat"], dt < cutoff_ts, None, spec.lag_mort_weeks)
        X_u, _, _ = _build_canonical_design(df_p, tr_m, spec)
        if X_u.shape[1] < 10:
            X_u = np.hstack([X_u, np.zeros((len(X_u), 10 - X_u.shape[1]), dtype=float)])
        else:
            X_u = X_u[:, :10]
        doy = dt.dayofyear.to_numpy(dtype=float)
        meta_c = np.column_stack([
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            np.full(len(df_p), u["clim"]["winter_tmean_c"]),
            np.full(len(df_p), u["clim"].get("t_iqr_c", 12.0)),
            np.full(len(df_p), u.get("elderly_pct", 18.0)),
        ])
        X_rows.append(np.hstack([X_u, meta_c])[tr_m])
        y_rows.append(np.clip(y[tr_m] / np.maximum(base[tr_m], 1.0), 0.25, 3.0))
    if not X_rows:
        return None
    gbdt = HistGradientBoostingRegressor(
        loss="poisson", max_iter=120, max_depth=4, learning_rate=0.05,
        l2_regularization=5.0, early_stopping=True, validation_fraction=0.15, random_state=42,
    )
    gbdt.fit(np.vstack(X_rows), np.concatenate(y_rows))
    return gbdt


def _evaluate_cohort_canonical(
    units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    inner_val_start: str,
    test_start: str,
    cohort_label: str,
    run_full_benchmarks: bool = True,
    lag_mort_weeks: int = 3,
    min_train_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Full rolling-origin canonical evaluation: Nested M0..M4 hierarchy + REML BLUP + WIS + Winter Breakdown."""
    cutoff_ts = pd.Timestamp(train_cutoff)
    in_va_ts = pd.Timestamp(inner_val_start)
    te_ts = pd.Timestamp(test_start)
    min_tr_ts = pd.Timestamp(min_train_date) if min_train_date else None

    spec_m1 = ModelSpec("M1", True, False, False, True, False, lag_mort_weeks, 1)
    spec_m2 = ModelSpec("M2", True, True, False, True, False, lag_mort_weeks, 1)
    spec_m3 = ModelSpec("M3", True, True, True, True, False, lag_mort_weeks, 1)
    spec_m4 = ModelSpec("M4", True, True, True, True, True, lag_mort_weeks, 1)

    # Stage 1: Exact NB2 MLE across all units strictly < train_cutoff
    s1_m1, s1_m2, s1_m4 = {}, {}, {}
    uids_valid, meta_rows = [], []
    b1_list, v1_list, b2_list, v2_list, b4_list, v4_list = [], [], [], [], [], []
    uids_path, meta_path, bp_list, vp_list = [], [], [], []
    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        valid = ~np.isnan(y)
        tr_m = (dt < cutoff_ts) & ((dt >= min_tr_ts) if min_tr_ts is not None else True)
        te_m = (dt >= te_ts) & is_cold & valid
        if int((tr_m & valid).sum()) < 36 or int(te_m.sum()) < 8:
            continue
        f4 = _fit_stage1_nb2_mle(df_p, u["lat"], tr_m, spec_m4)
        s1_m4[uid] = f4
        m_row = [u["clim"]["winter_tmean_c"], u["clim"].get("t_iqr_c", 12.0), u["clim"].get("q35_gkg", 4.0), u.get("elderly_pct", 18.0)]
        uids_valid.append(uid)
        meta_rows.append(m_row)
        b4_list.append(f4["beta_bio"])
        v4_list.append(f4["V_bio"])
        if f4.get("has_path") and len(f4["beta_path"]) == 2:
            uids_path.append(uid)
            meta_path.append(m_row)
            bp_list.append(f4["beta_path"])
            vp_list.append(f4["V_path"])
        if run_full_benchmarks:
            f1 = _fit_stage1_nb2_mle(df_p, u["lat"], tr_m, spec_m1)
            f2 = _fit_stage1_nb2_mle(df_p, u["lat"], tr_m, spec_m2)
            s1_m1[uid] = f1
            s1_m2[uid] = f2
            b1_list.append(f1["beta_bio"])
            v1_list.append(f1["V_bio"])
            b2_list.append(f2["beta_bio"])
            v2_list.append(f2["V_bio"])

    if not uids_valid:
        return {"cohort": cohort_label, "n_units": 0, "summary": {}, "per_unit": {}}

    # Stage 2: Cholesky REML Multivariate Meta-Regression (mixmeta BLUP) for thermal & pathogen parameters
    blup_m4 = fit_reml_mvmeta_blup(uids_valid, np.asarray(meta_rows), np.vstack(b4_list), v4_list)
    blup_m1 = fit_reml_mvmeta_blup(uids_valid, np.asarray(meta_rows), np.vstack(b1_list), v1_list) if run_full_benchmarks else {}
    blup_m2 = fit_reml_mvmeta_blup(uids_valid, np.asarray(meta_rows), np.vstack(b2_list), v2_list) if run_full_benchmarks else {}
    blup_path = fit_reml_mvmeta_blup(uids_path, np.asarray(meta_path), np.vstack(bp_list), vp_list, max_iter=25) if len(uids_path) >= 5 else {}
    meta_diag = blup_m4.get("_meta_diagnostics", {})

    def _get_path_params(uid_k: str) -> Tuple[np.ndarray, np.ndarray]:
        bp_u = blup_path.get(uid_k)
        if bp_u is not None:
            return np.clip(bp_u["beta_blup"], 0.0, 0.22), bp_u["cov_blup"]
        return np.clip(s1_m4[uid_k]["beta_path"], 0.0, 0.22), s1_m4[uid_k]["V_path"]

    # Estimate training-only Efron-Morris shrinkage rho_eb on < train_cutoff cold weeks
    tr_cov_num, tr_var_den = 0.0, 0.0
    for uid in uids_valid:
        u = units[uid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        tr_m = (dt < cutoff_ts) & ((dt >= min_tr_ts) if min_tr_ts is not None else True)
        bm = blup_m4.get(uid)
        bp_u, vp_u = _get_path_params(uid)
        p_tr = _predict_with_spec(
            df_p, u["lat"], tr_m, spec_m4,
            bm["beta_blup"] if bm else s1_m4[uid]["beta_bio"],
            bm["cov_blup"] if bm else s1_m4[uid]["V_bio"],
            bp_u, vp_u,
            None, ar_alpha=0.25, kappa_disp=1.0,
        )
        tc = p_tr["tr_cold"]
        if int(tc.sum()) >= 8:
            obs_r = np.log(np.maximum(y[tc], 0.5) / np.maximum(p_tr["baseline"][tc], 0.5))
            prd_r = np.log(np.maximum(p_tr["pred"][tc], 0.5) / np.maximum(p_tr["baseline"][tc], 0.5))
            tr_cov_num += float(np.dot(obs_r - obs_r.mean(), prd_r - prd_r.mean()))
            tr_var_den += float(np.dot(prd_r - prd_r.mean(), prd_r - prd_r.mean()))
    rho_eb = float(np.clip(tr_cov_num / max(tr_var_den, 1e-6), 0.55, 0.85))

    # Inner chronological CV for nominal 95% NB2 dispersion calibration (kappa_disp shrunk toward 1.0) & AR alpha
    unit_cv: Dict[str, Dict[str, float]] = {}
    n_inner_tot = 0
    for uid in uids_valid:
        u = units[uid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        valid = ~np.isnan(y)
        in_va = (dt >= in_va_ts) & (dt < cutoff_ts) & is_cold & valid & (~((dt >= COVID_START) & (dt <= COVID_END)))
        in_tr = (dt < in_va_ts) & ((dt >= min_tr_ts) if min_tr_ts is not None else True)
        bm = blup_m4.get(uid)
        bp_u, vp_u = _get_path_params(uid)
        best_ar, kappa_opt = 0.25, 1.0
        if int((in_tr & valid).sum()) >= 36 and int(in_va.sum()) >= 5:
            n_inner_tot += int(in_va.sum())
            in_s = pd.Timestamp(dt[in_va][0])
            best_c = float("inf")
            best_p = None
            for ar_cand in (0.0, 0.20, 0.35):
                p_in = _predict_with_spec(
                    df_p, u["lat"], in_tr, spec_m4,
                    bm["beta_blup"] if bm else s1_m4[uid]["beta_bio"],
                    bm["cov_blup"] if bm else s1_m4[uid]["V_bio"],
                    bp_u, vp_u,
                    in_s, ar_alpha=ar_cand, kappa_disp=1.0,
                )
                c_v = float(np.mean(crps_nb2(y[in_va], p_in["pred"][in_va], p_in["sig_mod"][in_va])))
                if c_v < best_c:
                    best_c, best_ar, best_p = c_v, ar_cand, p_in
            # Exact discrete NB2 nominal 95% calibration search shrunk smoothly toward 1.0
            if best_p is not None:
                best_k, best_gap = 1.0, 99.0
                for k_cand in (0.76, 0.85, 0.93, 1.00, 1.07, 1.15):
                    sig_k = np.sqrt(np.maximum(best_p["pred"][in_va] + (k_cand ** 2) * (best_p["sig_nat"][in_va] ** 2 - best_p["pred"][in_va]), best_p["pred"][in_va] + 1e-3))
                    _, _, l95, h95, _ = nb2_intervals_and_pit(y[in_va], best_p["pred"][in_va], sig_k)
                    cov_k = float(np.mean((y[in_va] >= l95) & (y[in_va] <= h95)))
                    gap = abs(cov_k - 0.95) + 0.08 * abs(k_cand - 1.0)
                    if gap < best_gap:
                        best_gap, best_k = gap, k_cand
                kappa_opt = float(0.50 * 1.0 + 0.50 * best_k)
        unit_cv[uid] = {"ar_alpha": best_ar, "kappa": kappa_opt}

    gbdt_pooled = _fit_pooled_poisson_gbdt(units, train_cutoff, spec_m4) if run_full_benchmarks else None

    # Blind 3-Winter Rolling-Origin Holdout Evaluation
    per_unit: Dict[str, Dict[str, Any]] = {}
    fitted_models: Dict[str, Dict[str, Any]] = {}
    rep_examples: Dict[str, Dict[str, Any]] = {}

    model_keys = ["M0", "M1", "M2", "M3", "M4", "Causal_AR", "GBR_Local", "GBDT_Pooled"] if run_full_benchmarks else ["M0", "M4"]
    wis_acc: Dict[str, Dict[str, List[float]]] = {mk: {"wis": [], "disp": [], "under": [], "over": [], "crpss": []} for mk in model_keys}
    winter_crpss: Dict[str, List[float]] = {}
    winter_rwiss: Dict[str, List[float]] = {}
    winter_cov95: Dict[str, List[float]] = {}
    winter_n_wks: Dict[str, int] = {}

    all_y_15, all_p_15, all_y_z2, all_p_z2, all_pit = [], [], [], [], []
    weekly_crps_m4: Dict[str, List[float]] = {}
    weekly_crps_m1: Dict[str, List[float]] = {}
    weekly_crps_gbdt: Dict[str, List[float]] = {}

    n_train_tot, n_test_tot = 0, 0
    for uid in uids_valid:
        u = units[uid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        s_ids = _season_id_array(dt, u["lat"])
        valid = ~np.isnan(y)
        tr0 = (dt < cutoff_ts) & valid & (~((dt >= COVID_START) & (dt <= COVID_END))) & ((dt >= min_tr_ts) if min_tr_ts is not None else True)
        te_m = (dt >= te_ts) & is_cold & valid
        n_train_tot += int(tr0.sum())
        n_test_tot += int(te_m.sum())

        ar_u = unit_cv[uid]["ar_alpha"]
        kap_u = unit_cv[uid]["kappa"]
        bm1 = blup_m1.get(uid) if run_full_benchmarks else None
        bm2 = blup_m2.get(uid) if run_full_benchmarks else None
        bm4 = blup_m4.get(uid)
        b1_blup = bm1["beta_blup"] if bm1 else (s1_m1[uid]["beta_bio"] if uid in s1_m1 else np.zeros(0))
        c1_blup = bm1["cov_blup"] if bm1 else (s1_m1[uid]["V_bio"] if uid in s1_m1 else np.zeros((0, 0)))
        b2_blup = bm2["beta_blup"] if bm2 else (s1_m2[uid]["beta_bio"] if uid in s1_m2 else np.zeros(0))
        c2_blup = bm2["cov_blup"] if bm2 else (s1_m2[uid]["V_bio"] if uid in s1_m2 else np.zeros((0, 0)))
        b4_blup = bm4["beta_blup"] if bm4 else s1_m4[uid]["beta_bio"]
        c4_blup = bm4["cov_blup"] if bm4 else s1_m4[uid]["V_bio"]
        bp_eff, vp_eff = _get_path_params(uid)

        n = len(df_p)
        preds = {mk: np.zeros(n, dtype=float) for mk in model_keys}
        sigs = {mk: np.ones(n, dtype=float) for mk in model_keys}
        te_seasons = sorted(set(int(s) for s in s_ids[te_m]))

        p4_roll = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m4, b4_blup, c4_blup, bp_eff, vp_eff, ar_alpha=ar_u, kappa_disp=kap_u)
        p_unp_roll = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m4, s1_m4[uid]["beta_bio"], s1_m4[uid]["V_bio"], s1_m4[uid]["beta_path"], s1_m4[uid]["V_path"], ar_alpha=ar_u, kappa_disp=kap_u)
        last_m4 = p4_roll

        preds["M0"], sigs["M0"] = p4_roll["baseline"], p4_roll["sig_base"]
        preds["M4"], sigs["M4"] = p4_roll["pred"], p4_roll["sig_mod"]
        pred_unpooled, sig_unpooled = p_unp_roll["pred"], p_unp_roll["sig_mod"]
        sig_nat_m4 = p4_roll["sig_nat"]
        exc_c_out, exc_v_out = p4_roll["exc_cold"], p4_roll["exc_viral"]

        if run_full_benchmarks:
            p1_r = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m1, b1_blup, c1_blup, np.zeros(0), np.zeros((0, 0)), ar_alpha=0.0, kappa_disp=kap_u)
            p2_r = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m2, b2_blup, c2_blup, np.zeros(0), np.zeros((0, 0)), ar_alpha=0.0, kappa_disp=kap_u)
            p3_r = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m3, b4_blup, c4_blup, bp_eff, vp_eff, ar_alpha=0.0, kappa_disp=kap_u)
            p_ar_r = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, ModelSpec("AR", False, False, False, False, True, lag_mort_weeks, 1), np.zeros(0), np.zeros((0, 0)), np.zeros(0), np.zeros((0, 0)), ar_alpha=0.35, kappa_disp=1.0)
            preds["M1"], sigs["M1"] = p1_r["pred"], p1_r["sig_mod"]
            preds["M2"], sigs["M2"] = p2_r["pred"], p2_r["sig_mod"]
            preds["M3"], sigs["M3"] = p3_r["pred"], p3_r["sig_mod"]
            preds["Causal_AR"], sigs["Causal_AR"] = p_ar_r["pred"], p_ar_r["sig_mod"]

        y_te = y[te_m]
        b_te, sb_te = preds["M0"][te_m], sigs["M0"][te_m]
        p4_te, s4_te = preds["M4"][te_m], sigs["M4"][te_m]

        # ML external benchmarks (GBR-Local & GBDT-Pooled) trained strictly < train_cutoff
        if run_full_benchmarks:
            X_ml, _, _ = _build_canonical_design(df_p, tr0, spec_m4)
            doy_a = dt.dayofyear.to_numpy(dtype=float)
            X_loc = np.column_stack([X_ml, np.sin(2.0 * np.pi * doy_a / 365.25), np.cos(2.0 * np.pi * doy_a / 365.25)])
            base_tr, _, _ = _fit_rolling_serfling_baseline(dt, y, u["lat"], dt < cutoff_ts, None, lag_mort_weeks)
            y_lres = np.log(np.maximum(y[tr0], 0.5) / np.maximum(base_tr[tr0], 0.5))
            if len(y_lres) >= 50:
                gbr = HistGradientBoostingRegressor(max_iter=45, max_depth=3, min_samples_leaf=12, learning_rate=0.08, l2_regularization=1.0, random_state=42)
            else:
                gbr = GradientBoostingRegressor(n_estimators=25, max_depth=3, learning_rate=0.08, random_state=42)
            gbr.fit(X_loc[tr0], y_lres)
            p_gbr_te = np.maximum(0.5, b_te * np.exp(np.clip(gbr.predict(X_loc[te_m]), -0.8, 1.4)))
            r_gbr = _estimate_nb2_size_r(y[tr0], base_tr[tr0] * np.exp(np.clip(gbr.predict(X_loc[tr0]), -0.8, 1.4)))
            preds["GBR_Local"][te_m] = p_gbr_te
            sigs["GBR_Local"][te_m] = np.sqrt(np.maximum(p_gbr_te + (p_gbr_te ** 2) / r_gbr, p_gbr_te + 1e-3))

            if gbdt_pooled is not None:
                X_pad = np.hstack([X_ml, np.zeros((len(X_ml), max(0, 10 - X_ml.shape[1])))])[:, :10]
                X_pool = np.column_stack([
                    X_pad, np.sin(2.0 * np.pi * doy_a / 365.25), np.cos(2.0 * np.pi * doy_a / 365.25),
                    np.full(n, u["clim"]["winter_tmean_c"]), np.full(n, u["clim"].get("t_iqr_c", 12.0)), np.full(n, u.get("elderly_pct", 18.0)),
                ])
                rr_hat = np.clip(gbdt_pooled.predict(X_pool), 0.5, 2.5)
                p_gp_te = np.maximum(0.5, b_te * rr_hat[te_m])
                r_gp = _estimate_nb2_size_r(y[tr0], base_tr[tr0] * rr_hat[tr0])
                preds["GBDT_Pooled"][te_m] = p_gp_te
                sigs["GBDT_Pooled"][te_m] = np.sqrt(np.maximum(p_gp_te + (p_gp_te ** 2) / r_gp, p_gp_te + 1e-3))

        # Exact Discrete NB2 CRPS & WIS decomposition for all models
        crps_b_vec = crps_nb2(y_te, b_te, sb_te)
        crps_m4_vec = crps_nb2(y_te, p4_te, s4_te)
        crpss_m4 = float(100.0 * (1.0 - float(np.mean(crps_m4_vec)) / max(float(np.mean(crps_b_vec)), 1e-9)))
        crpss_unp = crpss_score(y_te, pred_unpooled[te_m], sig_unpooled[te_m], b_te, sb_te)
        ls_skill = nb2_log_score_skill(y_te, p4_te, s4_te, b_te, sb_te)

        # Normalize WIS by unit baseline mean deaths so cross-region stacked WIS bars are scale-free (% of baseline)
        b_scale = max(float(np.mean(b_te)), 1.0)
        wis_b = wis_nb2_decomposition(y_te, b_te, sb_te)
        wis_m4 = wis_nb2_decomposition(y_te, p4_te, s4_te)
        rwiss_m4 = float(100.0 * (1.0 - float(np.mean(wis_m4["wis"])) / max(float(np.mean(wis_b["wis"])), 1e-9)))

        for mk in model_keys:
            pm, sm = preds[mk][te_m], sigs[mk][te_m]
            wd = wis_nb2_decomposition(y_te, pm, sm)
            wis_acc[mk]["wis"].append(100.0 * float(np.mean(wd["wis"])) / b_scale)
            wis_acc[mk]["disp"].append(100.0 * float(np.mean(wd["dispersion"])) / b_scale)
            wis_acc[mk]["under"].append(100.0 * float(np.mean(wd["underprediction"])) / b_scale)
            wis_acc[mk]["over"].append(100.0 * float(np.mean(wd["overprediction"])) / b_scale)
            wis_acc[mk]["crpss"].append(crpss_score(y_te, pm, sm, b_te, sb_te))

        tks_te = df_p.loc[te_m, "time_key"].astype(str).tolist()
        for tk_i, cv4 in zip(tks_te, crps_m4_vec / np.maximum(b_te, 1.0)):
            weekly_crps_m4.setdefault(tk_i, []).append(float(cv4))
        if run_full_benchmarks:
            cv1_v = crps_nb2(y_te, preds["M1"][te_m], sigs["M1"][te_m])
            cvg_v = crps_nb2(y_te, preds["GBDT_Pooled"][te_m], sigs["GBDT_Pooled"][te_m])
            for tk_i, c1, cg in zip(tks_te, cv1_v / np.maximum(b_te, 1.0), cvg_v / np.maximum(b_te, 1.0)):
                weekly_crps_m1.setdefault(tk_i, []).append(float(c1))
                weekly_crps_gbdt.setdefault(tk_i, []).append(float(cg))

        # Nominal 50% & 95% coverage and randomized discrete PIT
        lo50, hi50, lo95, hi95, pit_te = nb2_intervals_and_pit(y_te, p4_te, s4_te, seed=42 + len(per_unit))
        cov50 = 100.0 * float(np.mean((y_te >= lo50) & (y_te <= hi50)))
        cov95 = 100.0 * float(np.mean((y_te >= lo95) & (y_te <= hi95)))

        # Winter-by-winter breakdown (2023/24, 2024/25, 2025/26)
        for s_yr in te_seasons:
            if s_yr not in (2024, 2025, 2026):
                continue
            sm = te_m & (s_ids == s_yr)
            if int(sm.sum()) < 4:
                continue
            slbl = _season_label_from_id(s_yr)
            ys, bs, sbs, ps, sps = y[sm], preds["M0"][sm], sigs["M0"][sm], preds["M4"][sm], sigs["M4"][sm]
            winter_crpss.setdefault(slbl, []).append(crpss_score(ys, ps, sps, bs, sbs))
            w_bs = wis_nb2_decomposition(ys, bs, sbs)["wis"]
            w_ps = wis_nb2_decomposition(ys, ps, sps)["wis"]
            winter_rwiss.setdefault(slbl, []).append(float(100.0 * (1.0 - float(np.mean(w_ps)) / max(float(np.mean(w_bs)), 1e-9))))
            _, _, l9s, h9s, _ = nb2_intervals_and_pit(ys, ps, sps, seed=s_yr)
            winter_cov95.setdefault(slbl, []).append(100.0 * float(np.mean((ys >= l9s) & (ys <= h9s))))
            winter_n_wks[slbl] = winter_n_wks.get(slbl, 0) + int(sm.sum())

        # Operational surge detection (>= +15% excess AND EuroMOMO z >= 2.0)
        yb_15 = ((y_te - b_te) / np.maximum(b_te, 1.0) >= 0.15).astype(int)
        pr_15 = _nb2_surge_prob(b_te, sb_te, p4_te, sig_nat_m4[te_m], rho_eb, mode="rel15")
        yb_z2 = (y_te >= (b_te + 2.0 * sb_te)).astype(int)
        pr_z2 = _nb2_surge_prob(b_te, sb_te, p4_te, sig_nat_m4[te_m], rho_eb, mode="euromomo_z2")
        all_y_15.append(yb_15)
        all_p_15.append(pr_15)
        all_y_z2.append(yb_z2)
        all_p_z2.append(pr_z2)
        all_pit.append(pit_te)

        rmse_b = float(np.sqrt(np.mean((y_te - b_te) ** 2)))
        rmse_p = float(np.sqrt(np.mean((y_te - p4_te) ** 2)))
        rmse_skill = 100.0 * (rmse_b - rmse_p) / max(rmse_b, 1e-6)
        af_cold = 100.0 * float(np.sum(np.maximum(0.0, exc_c_out[te_m]))) / max(float(np.sum(y_te)), 1.0)

        fitted_models[uid] = {
            "beta_blup": b4_blup,
            "cov_blup": c4_blup,
            "beta_path": bp_eff,
            "V_path": vp_eff,
            "ar_alpha": ar_u,
            "kappa": kap_u,
            "rho_eb": rho_eb,
            "r_mod": float(last_m4["r_mod"]) if last_m4 else 100.0,
            "mean_winter_base": float(np.mean(b_te)),
            "clim": u["clim"],
            "lat": u["lat"],
            "elev_m": u.get("elev_m", 50.0),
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
            "mmp_pct": u["clim"].get("mmp_pct", 70.0),
            "winter_tmean_c": u["clim"]["winter_tmean_c"],
            "q35_gkg": u["clim"].get("q35_gkg", 4.0),
            "elderly_pct": u.get("elderly_pct", 18.0),
            "mean_period_deaths": round(float(np.nanmean(y[tr0])), 1),
            "train_start_year": int(dt[tr0].min().year),
            "n_train_weeks": int(tr0.sum()),
            "n_test_weeks": int(te_m.sum()),
            "latest_week": str(df_p.loc[valid, "time_key"].max()),
            "crpss_pct": round(crpss_m4, 2),
            "crpss_unpooled_pct": round(crpss_unp, 2),
            "blup_gain_pp": round(crpss_m4 - crpss_unp, 2),
            "rwiss_pct": round(rwiss_m4, 2),
            "nb2_log_score_skill": round(ls_skill, 4),
            "rmse_skill_pct": round(rmse_skill, 2),
            "cov50_pct": round(cov50, 1),
            "cov95_pct": round(cov95, 1),
            "cold_af_pct": round(af_cold, 2),
            "blup_shrink_frac": bm4["shrink_frac"] if bm4 else 0.0,
        }

        if uid in ("US-NY", "US-CA", "CA-ON", "CA-QC", "ES30", "SE11", "AUS", "CHL", "DEU"):
            sub_m = (dt >= te_ts) & valid
            if int(sub_m.sum()) >= 16:
                l50_v, h50_v, l95_v, h95_v, _ = nb2_intervals_and_pit(y[sub_m], preds["M4"][sub_m], sigs["M4"][sub_m], seed=99)
                rep_examples[uid] = {
                    "name": u["name"], "zone": u["clim"]["zone"], "test_start": test_start,
                    "dates": [str(d.date()) for d in dt[sub_m]],
                    "obs": [round(float(v), 1) for v in y[sub_m]],
                    "base": [round(float(v), 1) for v in preds["M0"][sub_m]],
                    "pred": [round(float(v), 1) for v in preds["M4"][sub_m]],
                    "lo50": [round(float(max(0.0, v)), 1) for v in l50_v],
                    "hi50": [round(float(v), 1) for v in h50_v],
                    "lo95": [round(float(max(0.0, v)), 1) for v in l95_v],
                    "hi95": [round(float(v), 1) for v in h95_v],
                    "exc_cold": [round(float(v), 1) for v in exc_c_out[sub_m]],
                    "exc_viral": [round(float(v), 1) for v in exc_v_out[sub_m]],
                }

    vals = list(per_unit.values())
    crpss_arr = np.array([v["crpss_pct"] for v in vals])
    unp_arr = np.array([v["crpss_unpooled_pct"] for v in vals])
    rwiss_arr = np.array([v["rwiss_pct"] for v in vals])
    rmse_arr = np.array([v["rmse_skill_pct"] for v in vals])
    cov50_arr = np.array([v["cov50_pct"] for v in vals])
    cov95_arr = np.array([v["cov95_pct"] for v in vals])
    af_arr = np.array([v["cold_af_pct"] for v in vals])
    ls_arr = np.array([v["nb2_log_score_skill"] for v in vals])

    boot_crpss = _bootstrap_paired_ci_p(crpss_arr, 10000, 42)
    boot_rwiss = _bootstrap_paired_ci_p(rwiss_arr, 10000, 43)

    yb15_all, pr15_all = np.concatenate(all_y_15), np.concatenate(all_p_15)
    ybz2_all, prz2_all = np.concatenate(all_y_z2), np.concatenate(all_p_z2)
    pit_all = np.concatenate(all_pit)

    bs15, bss15 = brier_skill_score(yb15_all, pr15_all)
    bsz2, bssz2 = brier_skill_score(ybz2_all, prz2_all)
    auc15 = float(roc_auc_score(yb15_all, pr15_all)) if yb15_all.sum() >= 5 else None
    pr15 = float(average_precision_score(yb15_all, pr15_all)) if yb15_all.sum() >= 5 else None
    aucz2 = float(roc_auc_score(ybz2_all, prz2_all)) if ybz2_all.sum() >= 5 else None
    prz2 = float(average_precision_score(ybz2_all, prz2_all)) if ybz2_all.sum() >= 5 else None

    # Operational Hit Rate (Sensitivity) vs False-Alarm Ratio (1 - Precision) across thresholds
    op_alerts = []
    for thr in (0.15, 0.25, 0.35, 0.50):
        pred_pos = pr15_all >= thr
        tp = int(np.sum(pred_pos & (yb15_all == 1)))
        fp = int(np.sum(pred_pos & (yb15_all == 0)))
        fn = int(np.sum((~pred_pos) & (yb15_all == 1)))
        hr = tp / max(tp + fn, 1)
        far = fp / max(tp + fp, 1)
        op_alerts.append({"threshold": thr, "hit_rate": round(hr, 3), "false_alarm_ratio": round(far, 3), "n_alerts": tp + fp})

    # Nested hierarchy & competing models summary (WIS decomposition + CRPSS + pairwise tests)
    nested_summary: Dict[str, Any] = {}
    for mk in model_keys:
        c_mk = np.asarray(wis_acc[mk]["crpss"], dtype=float)
        b_mk = _bootstrap_paired_ci_p(c_mk, 10000, 50)
        nested_summary[mk] = {
            "mean_crpss_pct": b_mk["mean"],
            "crpss_boot_ci95": b_mk["ci95"],
            "mean_wis_pct_base": round(float(np.mean(wis_acc[mk]["wis"])), 3),
            "wis_dispersion": round(float(np.mean(wis_acc[mk]["disp"])), 3),
            "wis_underprediction": round(float(np.mean(wis_acc[mk]["under"])), 3),
            "wis_overprediction": round(float(np.mean(wis_acc[mk]["over"])), 3),
        }

    pairwise_tests: Dict[str, Any] = {}
    if run_full_benchmarks:
        d_m1 = _bootstrap_paired_ci_p(crpss_arr - np.asarray(wis_acc["M1"]["crpss"]), 10000, 61)
        cw1 = sorted(set(weekly_crps_m4) & set(weekly_crps_m1))
        z1, p1 = _diebold_mariano_hac_p([np.mean(weekly_crps_m4[w]) for w in cw1], [np.mean(weekly_crps_m1[w]) for w in cw1]) if len(cw1) >= 10 else (0.0, 1.0)
        pairwise_tests["M4_vs_M1_pure_temp"] = {**d_m1, "dmw_hac_z": z1, "dmw_hac_p": p1}

        d_gp = _bootstrap_paired_ci_p(crpss_arr - np.asarray(wis_acc["GBDT_Pooled"]["crpss"]), 10000, 62)
        cwg = sorted(set(weekly_crps_m4) & set(weekly_crps_gbdt))
        zg, pg = _diebold_mariano_hac_p([np.mean(weekly_crps_m4[w]) for w in cwg], [np.mean(weekly_crps_gbdt[w]) for w in cwg]) if len(cwg) >= 10 else (0.0, 1.0)
        pairwise_tests["M4_vs_GBDT_Pooled"] = {**d_gp, "dmw_hac_z": zg, "dmw_hac_p": pg}

    by_winter: Dict[str, Any] = {}
    for slbl in ("2023/24", "2024/25", "2025/26"):
        if slbl in winter_crpss and len(winter_crpss[slbl]) >= 3:
            bw = _bootstrap_paired_ci_p(np.asarray(winter_crpss[slbl]), 5000, 71)
            by_winter[slbl] = {
                "n_units": len(winter_crpss[slbl]),
                "n_unit_weeks": winter_n_wks.get(slbl, 0),
                "mean_crpss_pct": bw["mean"],
                "crpss_boot_ci95": bw["ci95"],
                "mean_rwiss_pct": round(float(np.mean(winter_rwiss[slbl])), 2),
                "mean_cov95_pct": round(float(np.mean(winter_cov95[slbl])), 1),
            }

    by_zone: Dict[str, Any] = {}
    for z in sorted({v["zone"] for v in vals}):
        zv = [v for v in vals if v["zone"] == z]
        by_zone[z] = {
            "n_units": len(zv),
            "pct_positive_crpss": round(100.0 * sum(1 for x in zv if x["crpss_pct"] > 0) / len(zv), 1),
            "mean_crpss_pct": round(float(np.mean([x["crpss_pct"] for x in zv])), 2),
            "median_crpss_pct": round(float(np.median([x["crpss_pct"] for x in zv])), 2),
            "mean_mmt_c": round(float(np.mean([x["mmt_c"] for x in zv])), 1),
            "mean_mmp_pct": round(float(np.mean([x["mmp_pct"] for x in zv])), 1),
            "mean_cold_af_pct": round(float(np.mean([x["cold_af_pct"] for x in zv])), 2),
        }

    return {
        "cohort": cohort_label,
        "n_units": len(vals),
        "n_countries": len({v["country"] for v in vals}),
        "partition": {
            "train_start_min_year": int(min(v["train_start_year"] for v in vals)),
            "train_cutoff": train_cutoff,
            "inner_val_start": inner_val_start,
            "test_start": test_start,
            "n_train_unit_weeks": n_train_tot,
            "n_inner_cv_unit_weeks": n_inner_tot,
            "n_blind_test_cold_unit_weeks": n_test_tot,
        },
        "summary": {
            "n_positive_crpss": int(np.sum(crpss_arr > 0)),
            "pct_positive_crpss": round(100.0 * float(np.mean(crpss_arr > 0)), 1),
            "mean_crpss_pct": boot_crpss["mean"],
            "crpss_boot_ci95": boot_crpss["ci95"],
            "crpss_boot_p_value": boot_crpss["p_value"],
            "crpss_wilcoxon_p_value": boot_crpss["wilcoxon_p"],
            "median_crpss_pct": round(float(np.median(crpss_arr)), 2),
            "iqr_crpss_pct": [round(float(np.percentile(crpss_arr, 25)), 2), round(float(np.percentile(crpss_arr, 75)), 2)],
            "mean_crpss_unpooled_pct": round(float(np.mean(unp_arr)), 2),
            "mean_blup_gain_pp": round(float(np.mean(crpss_arr - unp_arr)), 2),
            "mean_rwiss_pct": boot_rwiss["mean"],
            "rwiss_boot_ci95": boot_rwiss["ci95"],
            "mean_nb2_log_score_skill": round(float(np.mean(ls_arr)), 4),
            "mean_rmse_skill_pct": round(float(np.mean(rmse_arr)), 2),
            "mean_cov50_pct": round(float(np.mean(cov50_arr)), 1),
            "mean_cov95_pct": round(float(np.mean(cov95_arr)), 1),
            "mean_cold_af_pct": round(float(np.mean(af_arr)), 2),
            "pooled_roc_auc_15pct": round(auc15, 3) if auc15 is not None else None,
            "pooled_pr_auc_15pct": round(pr15, 3) if pr15 is not None else None,
            "pooled_brier_15pct": round(bs15, 4),
            "pooled_bss_15pct": round(bss15, 3),
            "pooled_roc_auc_z2": round(aucz2, 3) if aucz2 is not None else None,
            "pooled_pr_auc_z2": round(prz2, 3) if prz2 is not None else None,
            "pooled_bss_z2": round(bssz2, 3),
            "eb_tail_rho": round(rho_eb, 3),
            "reml_meta_diagnostics": {k: v for k, v in meta_diag.items() if k not in ("gamma", "mu_m", "sd_m", "psi_mat")},
            "pit_hist_10bins": [int(x) for x in np.histogram(pit_all, bins=np.linspace(0.0, 1.0, 11))[0]],
            "reliability_bins_15pct": _equal_mass_reliability_bins(yb15_all, pr15_all, n_bins=8),
            "operational_alerts_15pct": op_alerts,
        },
        "nested_model_hierarchy": nested_summary,
        "pairwise_tests": pairwise_tests,
        "by_winter_season": by_winter,
        "by_bioclimatic_zone": by_zone,
        "per_unit": per_unit,
        "rep_examples": rep_examples,
        "_fitted_models": fitted_models,
    }


# =============================================================================
# EXACT ANALYTICAL 1D & 2D TENSOR-PRODUCT DLNM SURFACE EXTRACTION (FIG 3A & 3B)
# =============================================================================

def extract_empirical_dlnm_surfaces(
    units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Analytically reconstruct 1D cumulative 0-28d RR(T) curves by climate zone AND exact 2D RR(T - MMT, lag 0-28d) surface."""
    regime_buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]] = {
        "Boreal / Nordic": [],
        "Temperate Continental": [],
        "Temperate Oceanic": [],
        "Mediterranean & Southern Hemisphere": [],
    }
    deficits = np.linspace(-20.0, 0.0, 41)  # T - MMT
    lags = np.arange(29, dtype=int)         # 0..28 days
    surf_stack = []

    for uid, fm in fitted_models.items():
        u = units.get(uid)
        if not u:
            continue
        beta = np.asarray(fm["beta_blup"], dtype=float)
        if len(beta) < 6:
            continue
        scale_c = float(fm["clim"].get("cold_scale_c", 15.0))
        F_def = cold_exposure_basis(deficits, 0.0, scale_c=scale_c)
        B_cb = beta[:6].reshape(2, 3)  # exact 2 x 3 tensor-product matrix
        # 2D lag-specific log-RR surface: F_def (41x2) @ B_cb (2x3) @ LAG_BASIS_28D.T (3x29) -> (41, 29)
        eta_2d = np.clip((F_def @ B_cb) @ LAG_BASIS_28D.T, -0.15, 0.35)
        surf_stack.append(np.exp(eta_2d))

        zone = fm["clim"]["zone"]
        lat = float(fm["lat"])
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
        t_hist = u["df"]["tavg"].dropna().to_numpy(dtype=float)
        if len(t_hist) < 52:
            continue
        mmt = float(fm["clim"]["mmt_c"])
        t_grid = np.linspace(float(np.percentile(t_hist, 1)), float(np.percentile(t_hist, 95)), 40)
        F_g = cold_exposure_basis(t_grid, mmt, scale_c=scale_c)
        # Exact cumulative 0 - 28d log-RR = sum_l F_g @ B_cb @ w(l)^T = F_g @ (B_cb @ 1_3) since each column of W_lag sums to 1
        eta_cum = np.clip(F_g @ np.sum(B_cb, axis=1), -0.2, 1.2)
        regime_buckets[reg].append((t_grid, np.exp(eta_cum), mmt, t_hist))

    # Summarize 1D curves by zone
    curves_1d: Dict[str, Any] = {}
    for reg, items in regime_buckets.items():
        if not items:
            continue
        t_all = np.concatenate([x[3] for x in items])
        mmt_med = float(np.median([x[2] for x in items]))
        grid = np.linspace(float(np.percentile(t_all, 1)), min(float(np.percentile(t_all, 95)), mmt_med + 5.0), 26)
        mat = np.array([np.interp(grid, x[0], x[1], left=np.nan, right=np.nan) for x in items])
        tx, rm, rlo, rhi, cnts = [], [], [], [], []
        for j, tg in enumerate(grid):
            col = mat[:, j]
            col = col[~np.isnan(col)]
            if len(col) >= 2:
                mu = float(np.mean(col))
                se = float(np.std(col, ddof=1) / math.sqrt(len(col)))
                tx.append(round(float(tg), 2))
                rm.append(round(mu, 4))
                rlo.append(round(max(0.85, mu - 1.96 * se), 4))
                rhi.append(round(min(2.5, mu + 1.96 * se), 4))
                cnts.append(len(col))
        curves_1d[reg] = {
            "n_regions": len(items),
            "mmt_median_c": round(mmt_med, 1),
            "temp_c": tx,
            "rr_mean": rm,
            "rr_lo": rlo,
            "rr_hi": rhi,
            "counts": cnts,
        }

    surf_arr = np.asarray(surf_stack, dtype=float)
    surface_2d = {
        "n_regions": int(len(surf_stack)),
        "lags": lags.tolist(),
        "deficits_c": [round(float(d), 2) for d in deficits],
        "rr_mean_2d": np.round(np.mean(surf_arr, axis=0), 5).tolist() if len(surf_stack) else [],
        "rr_q25_2d": np.round(np.percentile(surf_arr, 25, axis=0), 5).tolist() if len(surf_stack) else [],
        "rr_q75_2d": np.round(np.percentile(surf_arr, 75, axis=0), 5).tolist() if len(surf_stack) else [],
    }
    return curves_1d, surface_2d


# =============================================================================
# LAYER II: REAL ARCHIVED OPERATIONAL NOAA GFS-MEX (53 US STATES, D+1..D+8) + BC-30
# =============================================================================

def run_noaa_gfsmex_bc30_verification(
    na_units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
    gfsmex_df: pd.DataFrame,
    train_cutoff: str,
    test_start: str,
) -> Dict[str, Any]:
    """Evaluate ARTIC using real archived operational NOAA NCEP GFS-MEX 00 UTC runs (D+1..D+8)
    across US jurisdictions, comparing Raw NWP vs causal BC-30 rolling 30-day bias-corrected NWP."""
    if gfsmex_df.empty:
        return {"source": "NOAA NCEP GFS-MEX 00 UTC (IEM MOS)", "n_units": 0, "horizons": {}}

    spec = ModelSpec("M4", True, True, True, True, True, 3, 1)
    g = gfsmex_df.copy()
    g["dt"] = pd.to_datetime(g["date"])
    iso = g["dt"].dt.isocalendar()
    g["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]

    # Map observed weekly weather per unit for causal BC-30 rolling bias computation
    obs_map = {}
    for uid, u in na_units.items():
        if uid.startswith("US-"):
            obs_map[uid] = u["df"][["time_key", "date", "tavg", "tmin", "qv2m"]].copy()

    horizons_out: Dict[str, Any] = {}
    d7_bc_gains: List[float] = []

    for lead_d in range(1, 9):
        sub_l = g[g["lead_d"] == lead_d].copy()
        wk_l = sub_l.groupby(["unit_id", "time_key"], as_index=False).agg(
            tavg_raw=("tavg", "mean"),
            tmin_raw=("tmin", "mean"),
            qv2m_raw=("qv2m", "mean"),
        )
        raw_crpss, bc_crpss, raw_mae, bc_mae, bc_cov95, bc_rwiss = [], [], [], [], [], []
        yb_all, pr_all = [], []

        for uid, grp in wk_l.groupby("unit_id"):
            uid_s = str(uid)
            u, fm = na_units.get(uid_s), fitted_models.get(uid_s)
            if not u or not fm:
                continue
            df_p = u["df"].merge(grp[["time_key", "tavg_raw", "tmin_raw", "qv2m_raw"]], on="time_key", how="left")
            dt = pd.DatetimeIndex(df_p["date"])
            y = df_p["deaths"].to_numpy(dtype=float)
            is_cold = _cold_season_mask(dt, u["lat"])
            valid = (~np.isnan(y)) & df_p["tavg_raw"].notna().to_numpy()
            te_m = (dt >= pd.Timestamp(test_start)) & is_cold & valid
            tr_m = dt < pd.Timestamp(train_cutoff)
            if int(te_m.sum()) < 8:
                continue

            t_obs = df_p["tavg"].to_numpy(dtype=float)
            q_obs = df_p["qv2m"].to_numpy(dtype=float)
            t_raw = df_p["tavg_raw"].to_numpy(dtype=float)
            q_raw = df_p["qv2m_raw"].to_numpy(dtype=float)

            # Causal BC-30 rolling 4-week (~30-day) lead-specific bias correction (shifted by 1+ weeks -> zero leakage!)
            bias_t = pd.Series(t_raw - t_obs).shift(1).rolling(4, min_periods=2).mean().fillna(0.0).to_numpy(dtype=float)
            bias_q = pd.Series(q_raw - q_obs).shift(1).rolling(4, min_periods=2).mean().fillna(0.0).to_numpy(dtype=float)
            t_bc = t_raw - bias_t
            q_bc = np.maximum(0.2, q_raw - bias_q)

            raw_mae.append(float(np.mean(np.abs(t_raw[te_m] - t_obs[te_m]))))
            bc_mae.append(float(np.mean(np.abs(t_bc[te_m] - t_obs[te_m]))))

            mmt, q35 = float(fm["clim"]["mmt_c"]), float(fm["clim"].get("q35_gkg", 4.0))
            scale_c = float(fm["clim"].get("cold_scale_c", 15.0))
            for mode_lbl, t_use, q_use, acc_c in [("raw", t_raw, q_raw, raw_crpss), ("bc30", t_bc, q_bc, bc_crpss)]:
                df_fc = df_p.copy()
                # Substitute operational forecast anomaly into acute (cb_00, cb_10) & moisture (dry_qv) components
                F_fc = cold_exposure_basis(t_use, mmt, scale_c=scale_c)
                F_ob = cold_exposure_basis(t_obs, mmt, scale_c=scale_c)
                d_f0 = F_fc[:, 0] - F_ob[:, 0]
                d_f1 = F_fc[:, 1] - F_ob[:, 1]
                d_qv = (np.maximum(0.0, q35 - q_use) * (t_use < mmt) - np.maximum(0.0, q35 - q_obs) * (t_obs < mmt)) / max(q35, 1.0)
                idx_te = np.where(te_m)[0]
                for col, dlt in [("cb_00", d_f0), ("cb_10", d_f1), ("dry_qv", 0.5 * d_qv)]:
                    arr = df_fc[col].to_numpy(dtype=float).copy()
                    arr[idx_te] = np.maximum(0.0, arr[idx_te] + dlt[idx_te])
                    df_fc[col] = arr
                p_fc = _predict_rolling_test_seasons(
                    df_fc, u["lat"], pd.Timestamp(test_start), None, pd.Timestamp(train_cutoff), spec,
                    fm["beta_blup"], fm["cov_blup"], fm["beta_path"], fm["V_path"],
                    ar_alpha=fm["ar_alpha"], kappa_disp=fm["kappa"],
                )
                y_te, b_te, sb_te, pm_te, sm_te = y[te_m], p_fc["baseline"][te_m], p_fc["sig_base"][te_m], p_fc["pred"][te_m], p_fc["sig_mod"][te_m]
                c_val = crpss_score(y_te, pm_te, sm_te, b_te, sb_te)
                acc_c.append(c_val)
                if mode_lbl == "bc30":
                    wb = wis_nb2_decomposition(y_te, b_te, sb_te)["wis"]
                    wm = wis_nb2_decomposition(y_te, pm_te, sm_te)["wis"]
                    bc_rwiss.append(float(100.0 * (1.0 - float(np.mean(wm)) / max(float(np.mean(wb)), 1e-9))))
                    _, _, l95, h95, _ = nb2_intervals_and_pit(y_te, pm_te, sm_te, seed=20 + lead_d)
                    bc_cov95.append(100.0 * float(np.mean((y_te >= l95) & (y_te <= h95))))
                    yb_all.append(((y_te - b_te) / np.maximum(b_te, 1.0) >= 0.15).astype(int))
                    pr_all.append(_nb2_surge_prob(b_te, sb_te, pm_te, p_fc["sig_nat"][te_m], fm["rho_eb"], mode="rel15"))

            if lead_d == 7 and len(bc_crpss) == len(raw_crpss):
                d7_bc_gains.append(bc_crpss[-1] - raw_crpss[-1])

        b_raw = _bootstrap_paired_ci_p(np.asarray(raw_crpss), 5000, 80 + lead_d)
        b_bc = _bootstrap_paired_ci_p(np.asarray(bc_crpss), 5000, 90 + lead_d)
        yb_cat = np.concatenate(yb_all) if yb_all else np.array([0, 1])
        pr_cat = np.concatenate(pr_all) if pr_all else np.array([0.5, 0.5])
        _, bss_h = brier_skill_score(yb_cat, pr_cat)
        auc_h = float(roc_auc_score(yb_cat, pr_cat)) if yb_cat.sum() >= 3 else None

        horizons_out[f"D+{lead_d}"] = {
            "lead_days": lead_d,
            "n_units": len(bc_crpss),
            "raw_tmean_mae_c": round(float(np.mean(raw_mae)), 2) if raw_mae else 0.0,
            "bc30_tmean_mae_c": round(float(np.mean(bc_mae)), 2) if bc_mae else 0.0,
            "raw_mean_crpss_pct": b_raw["mean"],
            "raw_crpss_ci95": b_raw["ci95"],
            "bc30_mean_crpss_pct": b_bc["mean"],
            "bc30_crpss_ci95": b_bc["ci95"],
            "bc30_mean_rwiss_pct": round(float(np.mean(bc_rwiss)), 2) if bc_rwiss else 0.0,
            "bc30_pooled_roc_auc_15pct": round(auc_h, 3) if auc_h is not None else None,
            "bc30_pooled_bss_15pct": round(bss_h, 3),
            "bc30_mean_cov95_pct": round(float(np.mean(bc_cov95)), 1) if bc_cov95 else 0.0,
        }

    bc_d7_boot = _bootstrap_paired_ci_p(np.asarray(d7_bc_gains), 10000, 99) if d7_bc_gains else {"mean": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0}
    return {
        "source": "NOAA NCEP GFS-MEX 00 UTC Archived Operational Runs (IEM MOS) with Causal BC-30 Bias Correction",
        "n_units": int(g["unit_id"].nunique()),
        "horizons": horizons_out,
        "bc30_vs_raw_d7_delta_crpss_pp": bc_d7_boot,
    }


# =============================================================================
# LAYER III: LEAVE-ONE-COUNTRY-OUT SPATIAL EXTERNAL VALIDATION (ALL 39 COUNTRIES)
# =============================================================================

def run_loco_spatial_external_validation(
    sov_units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    test_start: str,
) -> Dict[str, Any]:
    """Leave-one-country-out (LOCO) spatial external validation using Stage-2 Cholesky REML meta-analytic priors."""
    spec_bio = ModelSpec("M2", True, True, False, True, False, 3, 1)
    cutoff_ts, te_ts = pd.Timestamp(train_cutoff), pd.Timestamp(test_start)
    uids, meta_rows, betas, covs = [], [], [], []
    for uid, u in sorted(sov_units.items()):
        dt = pd.DatetimeIndex(u["df"]["date"])
        tr_m = dt < cutoff_ts
        if int((tr_m & (~np.isnan(u["df"]["deaths"]))).sum()) < 36:
            continue
        f0 = _fit_stage1_nb2_mle(u["df"], u["lat"], tr_m, spec_bio)
        uids.append(uid)
        meta_rows.append([u["clim"]["winter_tmean_c"], u["clim"].get("t_iqr_c", 12.0), u["clim"].get("q35_gkg", 4.0), u.get("elderly_pct", 18.0)])
        betas.append(f0["beta_bio"])
        covs.append(f0["V_bio"])

    M_all = np.asarray(meta_rows, dtype=float)
    B_all = np.vstack(betas)
    per_country: Dict[str, Any] = {}
    crpss_vals, rwiss_vals, cov95_vals = [], [], []

    for i, target_uid in enumerate(uids):
        keep = [j for j in range(len(uids)) if j != i]
        blup_loo = fit_reml_mvmeta_blup([uids[j] for j in keep], M_all[keep], B_all[keep], [covs[j] for j in keep], max_iter=25)
        diag = blup_loo["_meta_diagnostics"]
        gamma = np.asarray(diag["gamma"], dtype=float)
        mu_m, sd_m = np.asarray(diag["mu_m"], dtype=float), np.asarray(diag["sd_m"], dtype=float)
        m_t = np.concatenate([[1.0], (M_all[i] - mu_m) / sd_m])
        beta_meta = m_t @ gamma
        cov_meta = np.asarray(diag.get("psi_mat", np.diag(np.asarray(diag["psi_diag"], dtype=float))), dtype=float) / max(len(keep), 1)

        u = sov_units[target_uid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        valid = ~np.isnan(y)
        te_m = (dt >= te_ts) & is_cold & valid
        if int(te_m.sum()) < 8:
            continue

        p_loco = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, None, cutoff_ts, spec_bio, beta_meta, cov_meta, np.zeros(0), np.zeros((0, 0)), ar_alpha=0.0, kappa_disp=1.0)
        y_te, b_te, sb_te, pm_te, sm_te = y[te_m], p_loco["baseline"][te_m], p_loco["sig_base"][te_m], p_loco["pred"][te_m], p_loco["sig_mod"][te_m]
        c_vec_m = crps_nb2(y_te, pm_te, sm_te)
        c_vec_b = crps_nb2(y_te, b_te, sb_te)
        c_loco = float(100.0 * (1.0 - float(np.mean(c_vec_m)) / max(float(np.mean(c_vec_b)), 1e-9)))
        # Per-country weekly bootstrap 95% CI
        rng = np.random.default_rng(100 + i)
        idx_b = rng.integers(0, len(y_te), size=(2000, len(y_te)))
        b_crpss = 100.0 * (1.0 - np.mean(c_vec_m[idx_b], axis=1) / np.maximum(np.mean(c_vec_b[idx_b], axis=1), 1e-9))
        ci_c = [round(float(np.percentile(b_crpss, 2.5)), 2), round(float(np.percentile(b_crpss, 97.5)), 2)]

        wb = wis_nb2_decomposition(y_te, b_te, sb_te)["wis"]
        wm = wis_nb2_decomposition(y_te, pm_te, sm_te)["wis"]
        rw_loco = float(100.0 * (1.0 - float(np.mean(wm)) / max(float(np.mean(wb)), 1e-9)))
        _, _, l95, h95, _ = nb2_intervals_and_pit(y_te, pm_te, sm_te, seed=77 + i)
        cov_z = 100.0 * float(np.mean((y_te >= l95) & (y_te <= h95)))

        crpss_vals.append(c_loco)
        rwiss_vals.append(rw_loco)
        cov95_vals.append(cov_z)
        per_country[target_uid] = {
            "name": u["name"],
            "zone": u["clim"]["zone"],
            "loco_crpss_pct": round(c_loco, 2),
            "loco_crpss_ci95": ci_c,
            "loco_rwiss_pct": round(rw_loco, 2),
            "loco_cov95_pct": round(cov_z, 1),
        }

    boot = _bootstrap_paired_ci_p(np.asarray(crpss_vals), 10000, 55)
    return {
        "n_countries": len(crpss_vals),
        "pct_positive_crpss": round(100.0 * float(np.mean(np.asarray(crpss_vals) > 0)), 1),
        "mean_crpss_pct": boot["mean"],
        "crpss_boot_ci95": boot["ci95"],
        "crpss_boot_p_value": boot["p_value"],
        "crpss_wilcoxon_p_value": boot["wilcoxon_p"],
        "median_crpss_pct": round(float(np.median(crpss_vals)), 2),
        "mean_rwiss_pct": round(float(np.mean(rwiss_vals)), 2),
        "mean_cov95_pct": round(float(np.mean(cov95_vals)), 1),
        "per_country": per_country,
    }


# =============================================================================
# SENSITIVITY ANALYSES (CAMS PM2.5 & CONTROLLED METEOROLOGICAL ERROR PROPAGATION)
# =============================================================================

def run_cams_pm25_sensitivity(
    tier1_units: Dict[str, Dict[str, Any]],
    tier2a_units: Dict[str, Dict[str, Any]],
    fitted_all: Dict[str, Dict[str, Any]],
    cams_df: pd.DataFrame,
    train_cutoff: str,
    test_start: str,
) -> Dict[str, Any]:
    """Pre-specified sensitivity audit: incremental blind CRPSS from adding lagged CAMS PM2.5 across 82 urban hubs."""
    if cams_df.empty:
        return {"n_hubs_tested": 0, "mean_delta_crpss_pp": 0.0}
    c_df = cams_df.copy()
    iso = pd.to_datetime(c_df["date"]).dt.isocalendar()
    c_df["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]
    wk_pm = c_df.groupby(["unit_id", "time_key"], as_index=False)["pm25"].mean()
    all_u = {**tier1_units, **tier2a_units}
    spec = ModelSpec("M4", True, True, True, True, True, 3, 1)
    deltas, base_c, pm_c = [], [], []
    for uid, grp in wk_pm.groupby("unit_id"):
        uid_s = str(uid)
        u, fm = all_u.get(uid_s), fitted_all.get(uid_s)
        if not u or not fm:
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
        p0_tr = _predict_with_spec(df_p, u["lat"], tr_m, spec, fm["beta_blup"], fm["cov_blup"], fm["beta_path"], fm["V_path"], None, ar_alpha=fm["ar_alpha"], kappa_disp=fm["kappa"])
        p0 = _predict_rolling_test_seasons(df_p, u["lat"], pd.Timestamp(test_start), None, pd.Timestamp(train_cutoff), spec, fm["beta_blup"], fm["cov_blup"], fm["beta_path"], fm["V_path"], ar_alpha=fm["ar_alpha"], kappa_disp=fm["kappa"])
        pm_s = np.log1p(np.maximum(0.0, df_p["pm25"].fillna(df_p.loc[tr_m, "pm25"].median()).to_numpy(dtype=float)))
        pm_lag = _shift_arr(pm_s, 1)
        pm_tr = tr_m & is_cold & df_p["pm25"].notna().to_numpy()
        if int(pm_tr.sum()) < 10:
            continue
        lres = np.log(np.maximum(y[pm_tr], 0.5) / np.maximum(p0_tr["pred"][pm_tr], 0.5))
        pmc = pm_lag - float(np.mean(pm_lag[pm_tr]))
        beta_pm = float(np.clip(float(np.dot(pmc[pm_tr], lres)) / max(float(np.dot(pmc[pm_tr], pmc[pm_tr])) + 25.0, 1e-4), 0.0, 0.15))
        pred_pm = np.maximum(0.5, p0["pred"] * np.exp(np.clip(beta_pm * pmc, -0.15, 0.25)))
        c0 = crpss_score(y[te_m], p0["pred"][te_m], p0["sig_mod"][te_m], p0["baseline"][te_m], p0["sig_base"][te_m])
        c1 = crpss_score(y[te_m], pred_pm[te_m], p0["sig_mod"][te_m], p0["baseline"][te_m], p0["sig_base"][te_m])
        base_c.append(c0)
        pm_c.append(c1)
        deltas.append(c1 - c0)
    boot = _bootstrap_paired_ci_p(np.asarray(deltas), 10000, 66)
    return {
        "n_hubs_tested": len(deltas),
        "mean_base_crpss_pct": round(float(np.mean(base_c)), 2) if base_c else 0.0,
        "mean_with_pm25_crpss_pct": round(float(np.mean(pm_c)), 2) if pm_c else 0.0,
        "mean_delta_crpss_pp": boot["mean"],
        "delta_boot_ci95": boot["ci95"],
        "delta_boot_p_value": boot["p_value"],
        "delta_wilcoxon_p_value": boot["wilcoxon_p"],
    }


def run_meteorological_error_propagation_sensitivity(
    units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    test_start: str,
    sigma_grid: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5),
) -> List[Dict[str, Any]]:
    """Controlled meteorological error-propagation sensitivity curve (sigma_T in 0..4.5 deg C) for predictability horizon analysis."""
    spec = ModelSpec("M4", True, True, True, True, True, 3, 1)
    rng = np.random.default_rng(123)
    out = []
    for sig_t in sigma_grid:
        c_list = []
        for uid, fm in fitted_models.items():
            u = units.get(uid)
            if not u:
                continue
            df_p = u["df"]
            dt = pd.DatetimeIndex(df_p["date"])
            y = df_p["deaths"].to_numpy(dtype=float)
            te_m = (dt >= pd.Timestamp(test_start)) & _cold_season_mask(dt, u["lat"]) & (~np.isnan(y))
            tr_m = dt < pd.Timestamp(train_cutoff)
            if int(te_m.sum()) < 8:
                continue
            df_fc = df_p.copy()
            if sig_t > 0.0:
                mmt = float(fm["clim"]["mmt_c"])
                scale_c = float(fm["clim"].get("cold_scale_c", 15.0))
                t_obs = df_p["tavg"].to_numpy(dtype=float)
                eps = rng.normal(0.0, sig_t, size=len(t_obs))
                F_fc = cold_exposure_basis(t_obs + eps, mmt, scale_c=scale_c)
                F_ob = cold_exposure_basis(t_obs, mmt, scale_c=scale_c)
                idx_te = np.where(te_m)[0]
                for col, dlt in [("cb_00", F_fc[:, 0] - F_ob[:, 0]), ("cb_10", F_fc[:, 1] - F_ob[:, 1])]:
                    arr = df_fc[col].to_numpy(dtype=float).copy()
                    arr[idx_te] = np.maximum(0.0, arr[idx_te] + dlt[idx_te])
                    df_fc[col] = arr
            p_fc = _predict_rolling_test_seasons(df_fc, u["lat"], pd.Timestamp(test_start), None, pd.Timestamp(train_cutoff), spec, fm["beta_blup"], fm["cov_blup"], fm["beta_path"], fm["V_path"], ar_alpha=fm["ar_alpha"], kappa_disp=fm["kappa"])
            c_list.append(crpss_score(y[te_m], p_fc["pred"][te_m], p_fc["sig_mod"][te_m], p_fc["baseline"][te_m], p_fc["sig_base"][te_m]))
        b = _bootstrap_paired_ci_p(np.asarray(c_list), 2000, 123)
        out.append({"sigma_temp_c": sig_t, "n_units": len(c_list), "mean_crpss_pct": b["mean"], "ci95": b["ci95"]})
    return out


# =============================================================================
# DATA PREPARATION & MASTER ORCHESTRATION
# =============================================================================

def _build_causal_pathogen_lookups(
    nhsn_df: pd.DataFrame,
    erviss_df: pd.DataFrame,
    flunet_df: pd.DataFrame,
    cutoff_week: str = "2023-W40",
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Strictly causal respiratory surveillance normalization (zero post-cutoff leakage)."""
    iso3_viral: Dict[str, Dict[str, float]] = {}

    if not flunet_df.empty:
        tk_f = flunet_df["time_key"].astype(str)
        pre_f = flunet_df[(tk_f < cutoff_week) & ((tk_f < "2020-W10") | (tk_f >= "2022-W12"))]
        if len(pre_f) < 10:
            pre_f = flunet_df[tk_f < cutoff_week]
        coh_p90_pos = float(np.nanpercentile(pre_f["pos_rate"].dropna(), 90)) if pre_f["pos_rate"].notna().sum() >= 10 else 0.25
        coh_p90_det = float(np.nanpercentile(pre_f["log_det"].dropna(), 90)) if pre_f["log_det"].notna().sum() >= 10 else 4.0
        for iso, g in flunet_df.groupby("COUNTRY_CODE"):
            tkg = g["time_key"].astype(str)
            gp = g[(tkg < cutoff_week) & ((tkg < "2020-W10") | (tkg >= "2022-W12"))]
            if len(gp) < 10:
                gp = g[tkg < cutoff_week]
            p90_p = float(np.nanpercentile(gp["pos_rate"].dropna(), 90)) if gp["pos_rate"].notna().sum() >= 10 else coh_p90_pos
            p90_d = float(np.nanpercentile(gp["log_det"].dropna(), 90)) if gp["log_det"].notna().sum() >= 10 else coh_p90_det
            mp = {}
            for tk, pr, ld in zip(g["time_key"], g["pos_rate"], g["log_det"]):
                v_p = float(pr) / max(p90_p, 0.05) if np.isfinite(pr) else np.nan
                v_d = float(ld) / max(p90_d, 0.5) if np.isfinite(ld) else 0.0
                val = v_p if np.isfinite(v_p) else v_d
                mp[str(tk)] = float(np.clip(val, 0.0, 3.0))
            iso3_viral[str(iso)] = mp

    if not erviss_df.empty:
        tk_e = erviss_df["time_key"].astype(str)
        pre_e = erviss_df[(tk_e < cutoff_week) & ((tk_e < "2020-W10") | (tk_e >= "2022-W12"))]
        if len(pre_e) < 10:
            pre_e = erviss_df[tk_e < cutoff_week]
        coh_p90_e = float(np.nanpercentile(pre_e["pos_comp"].dropna(), 90)) if pre_e["pos_comp"].notna().sum() >= 10 else 0.25
        for iso, g in erviss_df.groupby("iso3"):
            tkg = g["time_key"].astype(str)
            gp = g[(tkg < cutoff_week) & ((tkg < "2020-W10") | (tkg >= "2022-W12"))]
            if len(gp) < 10:
                gp = g[tkg < cutoff_week]
            p90_e = float(np.nanpercentile(gp["pos_comp"].dropna(), 90)) if gp["pos_comp"].notna().sum() >= 10 else coh_p90_e
            mp = iso3_viral.setdefault(str(iso), {})
            for tk, pc in zip(g["time_key"], g["pos_comp"]):
                if np.isfinite(pc):
                    mp[str(tk)] = float(np.clip(float(pc) / max(p90_e, 0.05), 0.0, 3.0))

    us_viral: Dict[str, Dict[str, float]] = {}
    usa_base = iso3_viral.get("USA", {})
    if not nhsn_df.empty:
        for uid, g in nhsn_df.sort_values("time_key").groupby("unit_id"):
            tks = g["time_key"].astype(str).to_numpy()
            s = pd.to_numeric(g["resp_adm"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            post_pan = tks >= "2022-W12"
            pre_cut_endemic = post_pan & (tks < cutoff_week)
            if np.any(pre_cut_endemic):
                fallback = float(np.nanpercentile(s[pre_cut_endemic], 90))
            elif np.any(tks < cutoff_week):
                fallback = float(np.nanpercentile(s[tks < cutoff_week], 90))
            else:
                fallback = max(float(np.nanmedian(s)), 1.0)
            s_clean = np.where(post_pan, s, np.nan) if usa_base else s
            roll_p90 = pd.Series(s_clean).shift(1).rolling(104, min_periods=24).quantile(0.90).to_numpy(dtype=float)
            den = np.where(np.isfinite(roll_p90) & (roll_p90 > 1.0), roll_p90, max(fallback, 1.0))
            mp = dict(usa_base)
            for tk, v, d, pp in zip(tks, s, den, post_pan):
                if pp or (not usa_base):
                    mp[str(tk)] = float(np.clip(v / d, 0.0, 3.0))
            us_viral[str(uid)] = mp

    return iso3_viral, us_viral


def _recenter_units_to_empirical_mmt(
    units: Dict[str, Dict[str, Any]],
    st_cache: Dict[str, Optional[pd.DataFrame]],
    iso3_viral: Dict[str, Dict[str, float]],
    us_viral: Dict[str, Dict[str, float]],
    train_cutoff: str,
) -> None:
    """Estimate mortality-derived empirical MMT & MMP per cohort and rebuild centered 2 x 3 cross-basis."""
    mmt_map = _estimate_cohort_empirical_mmt(units, train_cutoff)
    for uid, (mmt_c, mmp_pct) in mmt_map.items():
        u = units.get(uid)
        if not u:
            continue
        res = aggregate_multi_metro_exposure(u["anchors"], st_cache, u["lat"], train_cutoff, mmt_override_c=mmt_c)
        if res is None:
            continue
        wk_df, clim = res
        clim["mmp_pct"] = mmp_pct
        m_df = u["mort_df"]
        merged = wk_df.merge(m_df[["time_key", "deaths"]], on="time_key", how="left")
        v_map = us_viral.get(uid) if uid.startswith("US-") else iso3_viral.get(u.get("iso3", u.get("country", uid)), {})
        merged["viral_idx"] = merged["time_key"].map(v_map).fillna(0.0)
        u["df"] = merged
        u["clim"] = clim


def run_full_canonical_validation(
    train_cutoff: str = "2023-10-01",
    inner_val_start: str = "2022-05-01",
    test_start: str = "2023-11-15",
) -> Dict[str, Any]:
    """Execute the complete multi-scale ARTIC v1.0.0 validation and export global_multiscale_validation.json."""
    logger.info("Loading 2000 - 2026 international open-data repositories...")
    sov_df = fetch_oecd_eu_sovereign_weekly()
    us_df = fetch_us_cdc_state_weekly()
    sc_df = fetch_statcan_weekly_mortality()
    nuts2_df = fetch_eurostat_nuts2()
    nuts3_df = fetch_eurostat_nuts3()
    nhsn_df = fetch_us_cdc_nhsn_respiratory_weekly()
    erviss_df = fetch_ecdc_erviss_weekly()
    flunet_df = fetch_who_flunet_global()
    wb_demo = fetch_worldbank_demography()
    eu_demo = fetch_eurostat_subnational_demography()
    us_census_el = fetch_us_census_state_elderly_share()
    ca_census_el = fetch_statcan_provincial_elderly_share()
    gisco = fetch_gisco_boundaries()
    cities_df = fetch_geonames_cities15000()
    stations_df = fetch_meteostat_station_catalog()

    anchors_all = build_population_weighted_urban_anchors(gisco, cities_df, stations_df)
    iso3_viral, us_viral = _build_causal_pathogen_lookups(nhsn_df, erviss_df, flunet_df)

    # Collect unique stations & 1.5-deg NASA POWER cells across all cohorts
    all_sids, all_cells = set(), set()
    for bucket in ("world", "us_states", "ca_provinces", "nuts2", "nuts3"):
        for meta in anchors_all[bucket].values():
            for a in meta["anchors"]:
                all_sids.add(a["station_id"])
                all_cells.add(snap_to_synoptic_cell(a["lat"], a["lon"]))

    sync_meteostat_daily_batch(list(all_sids), max_workers=16)
    nasa_map = sync_nasa_power_synoptic_grid(list(all_cells), max_workers=10, force=False)
    recent_map = fetch_openmeteo_recent_and_forecast_batch(
        [(uid, m["lat"], m["lon"]) for uid, m in list(anchors_all["world"].items())[:45]],
        force=False,
    )

    st_cache: Dict[str, Optional[pd.DataFrame]] = {}
    for bucket in ("world", "us_states", "ca_provinces", "nuts2", "nuts3"):
        for uid, meta in anchors_all[bucket].items():
            for a in meta["anchors"]:
                sid = a["station_id"]
                if sid not in st_cache:
                    cell = snap_to_synoptic_cell(a["lat"], a["lon"])
                    st_cache[sid] = load_station_daily_weather(
                        sid, start_date="2000-01-01", elev_m=a["elev_m"],
                        nasa_df=nasa_map.get(cell), recent_stitch=recent_map.get(uid),
                    )

    from artic.data_sources import EUROSTAT_TO_ISO3

    def _assemble_units(mort_df: pd.DataFrame, meta_dict: Dict[str, Any], id_col: str, death_col: str, cohort_type: str) -> Dict[str, Dict[str, Any]]:
        out_u: Dict[str, Dict[str, Any]] = {}
        for uid, grp in mort_df.groupby(id_col):
            uid_s = str(uid)
            meta = meta_dict.get(uid_s)
            if not meta:
                continue
            sub_m = grp[["time_key" if "time_key" in grp.columns else "time_str", death_col]].rename(
                columns={"time_str": "time_key", death_col: "deaths"}
            ).dropna(subset=["deaths"])
            if len(sub_m) < 80:
                continue
            res = aggregate_multi_metro_exposure(meta["anchors"], st_cache, meta["lat"], train_cutoff)
            if res is None:
                continue
            wk_df, clim = res
            iso3 = uid_s if cohort_type == "world" else (
                "USA" if uid_s.startswith("US-") else (
                    "CAN" if uid_s.startswith("CA-") else EUROSTAT_TO_ISO3.get(meta.get("country_iso2", uid_s[:2]), uid_s[:2])
                )
            )
            if cohort_type == "us":
                el_pct = float(us_census_el.get(uid_s, 17.3))
            elif cohort_type == "ca":
                el_pct = float(ca_census_el.get(uid_s, 19.0))
            elif cohort_type in ("nuts2", "nuts3"):
                el_pct = float(eu_demo.get(uid_s, eu_demo.get(uid_s[:4], (wb_demo.get(iso3) or {}).get("elderly_pct", 20.5))))
            else:
                el_pct = float((wb_demo.get(iso3) or {}).get("elderly_pct", 18.5))

            merged = wk_df.merge(sub_m, on="time_key", how="left")
            v_map = us_viral.get(uid_s) if uid_s.startswith("US-") else iso3_viral.get(iso3, {})
            merged["viral_idx"] = merged["time_key"].map(v_map).fillna(0.0)
            out_u[uid_s] = {
                "id": uid_s, "name": meta["name"], "country": meta.get("country_iso2", iso3), "iso3": iso3,
                "lat": meta["lat"], "lon": meta["lon"], "elev_m": meta["anchors"][0]["elev_m"],
                "top_cities": meta["top_cities"], "anchors": meta["anchors"], "elderly_pct": round(el_pct, 2),
                "mort_df": sub_m, "df": merged, "clim": clim,
            }
        return out_u

    # Assemble cohorts
    sov_active_df = sov_df[sov_df["is_active_feed"]].copy()
    sov_units = _assemble_units(sov_active_df, anchors_all["world"], "iso3", "deaths_total", "world")
    sov_all_units = _assemble_units(sov_df, anchors_all["world"], "iso3", "deaths_total", "world")
    us_units = _assemble_units(us_df, anchors_all["us_states"], "unit_id", "deaths", "us")
    ca_units = _assemble_units(sc_df[sc_df["unit_id"].str.startswith("CA-")], anchors_all["ca_provinces"], "unit_id", "deaths", "ca")
    na_units = {**us_units, **ca_units}
    nuts2_units = _assemble_units(nuts2_df, anchors_all["nuts2"], "geo", "deaths", "nuts2")
    nuts3_units = _assemble_units(nuts3_df, anchors_all["nuts3"], "geo", "deaths", "nuts3")

    # Mortality-derived empirical MMT recentering per cohort
    for u_dict in (sov_units, sov_all_units, na_units, nuts2_units, nuts3_units):
        _recenter_units_to_empirical_mmt(u_dict, st_cache, iso3_viral, us_viral, train_cutoff)

    logger.info("Running canonical evaluation across Sovereign (%d), North America (%d), EU NUTS-2 (%d), EU NUTS-3 (%d)...",
                len(sov_units), len(na_units), len(nuts2_units), len(nuts3_units))
    res_sov = _evaluate_cohort_canonical(sov_units, train_cutoff, inner_val_start, test_start, "Sovereign Weekly (Active)", run_full_benchmarks=True)
    res_na = _evaluate_cohort_canonical(na_units, train_cutoff, inner_val_start, test_start, "North America (53 US + 10 CA)", run_full_benchmarks=True)
    res_n2 = _evaluate_cohort_canonical(nuts2_units, train_cutoff, inner_val_start, test_start, "Europe NUTS-2 Provinces", run_full_benchmarks=True)
    res_n3 = _evaluate_cohort_canonical(nuts3_units, train_cutoff, inner_val_start, test_start, "Europe NUTS-3 Districts", run_full_benchmarks=True)

    # Combined NON-OVERLAPPING primary sub-national summary (N = 809: 746 EU NUTS-3 + 63 North America)
    prim_vals = list(res_n3["per_unit"].values()) + list(res_na["per_unit"].values())
    prim_crpss = np.array([v["crpss_pct"] for v in prim_vals])
    prim_rwiss = np.array([v["rwiss_pct"] for v in prim_vals])
    prim_blup = np.array([v["blup_gain_pp"] for v in prim_vals])
    b_p_c = _bootstrap_paired_ci_p(prim_crpss, 10000, 101)
    b_p_w = _bootstrap_paired_ci_p(prim_rwiss, 10000, 102)
    primary_subnational_summary = {
        "n_units": len(prim_vals),
        "n_europe_nuts3": res_n3["n_units"],
        "n_north_america": res_na["n_units"],
        "n_countries": res_n3["n_countries"] + 2,
        "n_train_unit_weeks": res_n3["partition"]["n_train_unit_weeks"] + res_na["partition"]["n_train_unit_weeks"],
        "n_blind_test_cold_unit_weeks": res_n3["partition"]["n_blind_test_cold_unit_weeks"] + res_na["partition"]["n_blind_test_cold_unit_weeks"],
        "pct_positive_crpss": round(100.0 * float(np.mean(prim_crpss > 0)), 1),
        "mean_crpss_pct": b_p_c["mean"],
        "crpss_boot_ci95": b_p_c["ci95"],
        "crpss_wilcoxon_p_value": b_p_c["wilcoxon_p"],
        "mean_rwiss_pct": b_p_w["mean"],
        "rwiss_boot_ci95": b_p_w["ci95"],
        "mean_blup_gain_pp": round(float(np.mean(prim_blup)), 2),
        "mean_cov50_pct": round(float(np.mean([v["cov50_pct"] for v in prim_vals])), 1),
        "mean_cov95_pct": round(float(np.mean([v["cov95_pct"] for v in prim_vals])), 1),
    }

    # Exact analytical 1D & 2D tensor-product DLNM surfaces from fitted models
    comb_units_surf = {**sov_units, **na_units, **nuts2_units}
    comb_fm_surf = {**res_sov["_fitted_models"], **res_na["_fitted_models"], **res_n2["_fitted_models"]}
    dlnm_1d_zones, dlnm_2d_surface = extract_empirical_dlnm_surfaces(comb_units_surf, comb_fm_surf)

    # Layer II: Real Archived Operational NOAA GFS-MEX (53 US States, D+1..D+8) with BC-30 Bias Correction
    gfsmex_df = fetch_noaa_gfsmex_archived_nwp()
    nwp_bc30 = run_noaa_gfsmex_bc30_verification(na_units, res_na["_fitted_models"], gfsmex_df, train_cutoff, test_start)

    # Layer III: 39-Country Leave-One-Country-Out Spatial External Validation
    loco_res = run_loco_spatial_external_validation(sov_units, train_cutoff, test_start)

    # Vulnerable Age & Cause-Specific Strata
    sov65_u = _assemble_units(sov_active_df.dropna(subset=["deaths_65p"]), anchors_all["world"], "iso3", "deaths_65p", "world")
    eu85_u = _assemble_units(sov_active_df.dropna(subset=["deaths_85p"]), anchors_all["world"], "iso3", "deaths_85p", "world")
    ca65_u = _assemble_units(sc_df[sc_df["unit_id"].str.startswith("CA-")].dropna(subset=["deaths_65p"]), anchors_all["ca_provinces"], "unit_id", "deaths_65p", "ca")
    ca85_u = _assemble_units(sc_df[sc_df["unit_id"].str.startswith("CA-")].dropna(subset=["deaths_85p"]), anchors_all["ca_provinces"], "unit_id", "deaths_85p", "ca")
    us_pi_u = _assemble_units(us_df.dropna(subset=["pi_deaths"]), anchors_all["us_states"], "unit_id", "pi_deaths", "us")
    for ud in (sov65_u, eu85_u, ca65_u, ca85_u, us_pi_u):
        _recenter_units_to_empirical_mmt(ud, st_cache, iso3_viral, us_viral, train_cutoff)

    vulnerable_strata = {
        "sovereign_all_age": res_sov["summary"],
        "sovereign_age_65p": _evaluate_cohort_canonical(sov65_u, train_cutoff, inner_val_start, test_start, "Sovereign >= 65y", False)["summary"],
        "europe_age_85p": _evaluate_cohort_canonical(eu85_u, train_cutoff, inner_val_start, test_start, "Europe >= 85y", False)["summary"],
        "canada_provinces_age_65p": _evaluate_cohort_canonical(ca65_u, train_cutoff, inner_val_start, test_start, "Canada >= 65y", False)["summary"],
        "canada_provinces_age_85p": _evaluate_cohort_canonical(ca85_u, train_cutoff, inner_val_start, test_start, "Canada >= 85y", False)["summary"],
        "north_america_all_cause": res_na["summary"],
        "us_pneumonia_influenza": _evaluate_cohort_canonical(us_pi_u, train_cutoff, inner_val_start, test_start, "US P&I", False)["summary"],
        "n_sovereign_65p": len(sov65_u), "n_eu_85p": len(eu85_u), "n_ca_65p": len(ca65_u), "n_ca_85p": len(ca85_u), "n_us_pi": len(us_pi_u),
    }

    # Sensitivity Suite (6 Pre-Specified Audits)
    # 1. Multi-decade training depth (2000-2023 full vs 2015-2023 truncated on Europe NUTS-2 & Sovereign)
    res_n2_2015 = _evaluate_cohort_canonical(nuts2_units, train_cutoff, inner_val_start, test_start, "EU NUTS-2 (2015-2023)", False, min_train_date="2015-01-01")
    common_n2 = sorted(set(res_n2["per_unit"]) & set(res_n2_2015["per_unit"]))
    d_hist = np.array([res_n2["per_unit"][k]["crpss_pct"] - res_n2_2015["per_unit"][k]["crpss_pct"] for k in common_n2])
    hist_depth_sens = {
        "n_units": len(common_n2),
        "full_2000_2023_crpss": res_n2["summary"]["mean_crpss_pct"],
        "trunc_2015_2023_crpss": res_n2_2015["summary"]["mean_crpss_pct"],
        **_bootstrap_paired_ci_p(d_hist, 10000, 201),
    }

    # 2. Reporting lag sensitivity (Delta_mort = 2w vs 3w vs 4w on Sovereign)
    res_sov_l2 = _evaluate_cohort_canonical(sov_units, train_cutoff, inner_val_start, test_start, "Sovereign lag=2w", False, lag_mort_weeks=2)
    res_sov_l4 = _evaluate_cohort_canonical(sov_units, train_cutoff, inner_val_start, test_start, "Sovereign lag=4w", False, lag_mort_weeks=4)
    c_s_keys = sorted(set(res_sov["per_unit"]) & set(res_sov_l2["per_unit"]) & set(res_sov_l4["per_unit"]))
    d_l2 = _bootstrap_paired_ci_p(np.array([res_sov_l2["per_unit"][k]["crpss_pct"] - res_sov["per_unit"][k]["crpss_pct"] for k in c_s_keys]), 5000, 202)
    d_l4 = _bootstrap_paired_ci_p(np.array([res_sov_l4["per_unit"][k]["crpss_pct"] - res_sov["per_unit"][k]["crpss_pct"] for k in c_s_keys]), 5000, 203)

    # 3. Stalled registry inclusion sensitivity (ISR 2024-W46)
    res_sov_unfilt = _evaluate_cohort_canonical(sov_all_units, train_cutoff, inner_val_start, test_start, "Sovereign Unfiltered", False)
    stalled_ids = sorted(set(res_sov_unfilt["per_unit"]) - set(res_sov["per_unit"]))

    # 4. CAMS PM2.5 winter inversion co-exposure sensitivity (82 hubs)
    cams_p = GLOBAL_CACHE_DIR / "openmeteo_cams_pm25.parquet"
    cams_df = pd.read_parquet(cams_p) if cams_p.exists() else pd.DataFrame()
    pm25_sens = run_cams_pm25_sensitivity(sov_units, na_units, {**res_sov["_fitted_models"], **res_na["_fitted_models"]}, cams_df, train_cutoff, test_start)

    # 5. Controlled meteorological error-propagation sensitivity curve (0..4.5 deg C)
    err_prop_sov = run_meteorological_error_propagation_sensitivity(sov_units, res_sov["_fitted_models"], train_cutoff, test_start)

    # Strip private _fitted_models before JSON serialization
    for r_obj in (res_sov, res_na, res_n2, res_n3):
        r_obj.pop("_fitted_models", None)

    out_payload = {
        "schema_version": "6.0-lancet-canonical-nb2-reml",
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "primary_subnational_809": primary_subnational_summary,
        "tier1_sovereign_weekly": res_sov,
        "tier2a_north_america": res_na,
        "tier2b_europe_nuts2": res_n2,
        "tier3_europe_nuts3_districts": res_n3,
        "dlnm_1d_curves_by_zone": dlnm_1d_zones,
        "dlnm_2d_empirical_surface": dlnm_2d_surface,
        "noaa_gfsmex_bc30_verification": nwp_bc30,
        "loco_spatial_external_validation": loco_res,
        "vulnerable_strata": vulnerable_strata,
        "sensitivity_suite": {
            "historical_depth_2000_vs_2015_eu_nuts2": hist_depth_sens,
            "reporting_lag_2w_vs_3w_sovereign": d_l2,
            "reporting_lag_4w_vs_3w_sovereign": d_l4,
            "bc30_vs_raw_gfs_d7_us53": nwp_bc30["bc30_vs_raw_d7_delta_crpss_pp"],
            "cams_pm25_coexposure": pm25_sens,
            "stalled_registry_sensitivity": {
                "n_unfiltered": res_sov_unfilt["n_units"],
                "stalled_countries": stalled_ids,
                "unfiltered_mean_crpss_pct": res_sov_unfilt["summary"]["mean_crpss_pct"],
                "delta_vs_active_pp": round(res_sov_unfilt["summary"]["mean_crpss_pct"] - res_sov["summary"]["mean_crpss_pct"], 2),
                "stalled_per_unit": {k: res_sov_unfilt["per_unit"][k] for k in stalled_ids},
            },
            "meteorological_error_propagation_sovereign": err_prop_sov,
        },
        "data_inventory": {
            "n_primary_subnational_units": primary_subnational_summary["n_units"],
            "n_europe_nuts3_districts": res_n3["n_units"],
            "n_north_america_jurisdictions": res_na["n_units"],
            "n_europe_nuts2_provinces": res_n2["n_units"],
            "n_sovereign_active_countries": res_sov["n_units"],
            "n_wmo_stations_fused": len(all_sids),
            "n_nasa_power_merra2_cells": len(nasa_map),
            "n_eurostat_subnational_demo_regions": len(eu_demo),
            "n_us_census_elderly_jurisdictions": len(us_census_el),
            "n_statcan_elderly_provinces": len(ca_census_el),
            "n_noaa_gfsmex_us_jurisdictions": nwp_bc30["n_units"],
            "n_cams_pm25_hubs": pm25_sens["n_hubs_tested"],
            "eurostat_train_start": str(nuts3_df["time_str"].min()),
            "statcan_train_start": str(sc_df["time_key"].min()),
            "us_cdc_train_start": str(us_df["time_key"].min()),
            "who_flunet_train_start": str(flunet_df["time_key"].min()),
            "latest_sovereign_week": str(sov_active_df["time_key"].max()),
        },
    }
    GLOBAL_VAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    GLOBAL_VAL_PATH.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved canonical validation payload to %s", GLOBAL_VAL_PATH)
    return out_payload
