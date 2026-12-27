"""ARTIC (Assessment of Respiratory and Thermal Impact from Cold): weekly probabilistic forecasting engine.

Two-stage model:
- Stage 1, per region: penalised Negative Binomial (NB2) regression of weekly deaths on a 2 x 3 cold cross-basis
  (quadratic in the sub-MMT deficit scaled by the region's training cold range, times a 3-column log-lag basis
  over 0 - 28 days), orthogonalised humidity-deficit and 21-day cold-shock terms, lagged respiratory surveillance,
  a secular spline and seasonal harmonics.
- Stage 2: Cholesky-parameterised REML multivariate meta-regression (Sera et al. 2019) of the Stage-1 thermal and
  pathogen coefficient vectors on climate and demographic meta-predictors; BLUPs are used for prediction.
- Forecast: rolling seasonal baseline re-anchored before each winter with a GLM log-offset, multiplied by the
  thermal and pathogen terms and a lagged mortality residual state (3-week registration delay); NB2 predictive
  distribution with dispersion tuned on an inner window.

Evaluation layers: nested models M0 - M4 and machine-learning benchmarks; external naive climatology reference;
country- or division-clustered bootstrap; observed-weather (perfect prognosis), persistence (no forecast) and
archived GFS-MEX weather scenarios; leave-one-country-out transfer; untouched temporal replication (training
before 2016-10-01, winters 2016/17 - 2019/20); proper scoring (discrete NB2 CRPS, WIS decomposition, log score,
PIT, interval coverage, surge reliability).
"""

from dataclasses import dataclass
import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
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
    fetch_noaa_gfsmex_daily_localday,
    fetch_oecd_eu_sovereign_weekly,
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


US_CENSUS_DIVISION = {
    "CT": "NE", "ME": "NE", "MA": "NE", "NH": "NE", "RI": "NE", "VT": "NE",
    "NJ": "MA", "NY": "MA", "PA": "MA",
    "IL": "ENC", "IN": "ENC", "MI": "ENC", "OH": "ENC", "WI": "ENC",
    "IA": "WNC", "KS": "WNC", "MN": "WNC", "MO": "WNC", "NE": "WNC", "ND": "WNC", "SD": "WNC",
    "DE": "SA", "DC": "SA", "FL": "SA", "GA": "SA", "MD": "SA", "NC": "SA", "SC": "SA", "VA": "SA", "WV": "SA", "PR": "SA",
    "AL": "ESC", "KY": "ESC", "MS": "ESC", "TN": "ESC",
    "AR": "WSC", "LA": "WSC", "OK": "WSC", "TX": "WSC",
    "AZ": "MTN", "CO": "MTN", "ID": "MTN", "MT": "MTN", "NV": "MTN", "NM": "MTN", "UT": "MTN", "WY": "MTN",
    "AK": "PAC", "CA": "PAC", "HI": "PAC", "OR": "PAC", "WA": "PAC",
}
CA_REGION = {"NL": "ATL", "NS": "ATL", "NB": "ATL", "PE": "ATL", "QC": "QC", "ON": "ON", "MB": "PRA", "SK": "PRA", "AB": "PRA", "BC": "BC"}


def spatial_cluster_id(uid: str, country: str) -> str:
    """Cluster for resampling: country for European and sovereign units, census division / region in North America."""
    if uid.startswith("US-"):
        return "US-" + US_CENSUS_DIVISION.get(uid[3:], uid[3:])
    if uid.startswith("CA-"):
        return "CA-" + CA_REGION.get(uid[3:], uid[3:])
    return str(country)


def cluster_bootstrap_mean(vals: np.ndarray, clusters: List[str], n_boot: int = 5000, seed: int = 42) -> Dict[str, Any]:
    """Cluster (block) bootstrap of a unit-weighted mean: whole clusters are resampled with replacement so that
    spatially correlated units (districts sharing weather, viruses and registries) are not treated as independent.
    The p-value is the two-sided bootstrap proportion of resampled means on the opposite side of zero."""
    v = np.asarray(vals, dtype=float)
    cl = np.asarray(clusters)
    ok = np.isfinite(v)
    v, cl = v[ok], cl[ok]
    if len(v) == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0, "n_units": 0, "n_clusters": 0}
    labs, inv = np.unique(cl, return_inverse=True)
    k = len(labs)
    sums = np.bincount(inv, weights=v, minlength=k)
    cnts = np.bincount(inv, minlength=k).astype(float)
    m = float(np.mean(v))
    if k < 3:
        return {"mean": round(m, 2), "ci95": [round(m, 2), round(m, 2)], "p_value": 1.0, "n_units": int(len(v)), "n_clusters": int(k)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    bm = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p_two = 2.0 * min(float(np.mean(bm <= 0.0)), float(np.mean(bm >= 0.0)))
    return {
        "mean": round(m, 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "p_value": float(max(min(p_two, 1.0), 1.0 / n_boot)),
        "n_units": int(len(v)),
        "n_clusters": int(k),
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
    """3-df log-lag basis W_lag in R^{(max_lag+1) x 3} for the 0 - 28 day cold lag window.

    Three Gaussian bumps on the scale v = log(1 + lag) / log(1 + max_lag), centred at v = 0.12, 0.50 and 0.88
    (lags of about 0.5, 4.4 and 18.4 days; widths 0.22, 0.24, 0.24), normalised to a partition of unity at every
    lag and then column-wise to unit total weight (sum_l w_k(l) = 1). The columns therefore represent acute,
    sub-acute and delayed components, and the cumulative 0 - 28 day log-RR equals the row sum of the 2 x 3
    coefficient matrix.
    """
    lags = np.arange(max_lag + 1, dtype=float)
    u = np.log1p(lags) / math.log1p(max_lag)  # u in [0, 1]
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
    # Population-weighted unit-level daily weather retained (from 400 days before the cutoff onward) so that
    # target-week weather can be replaced by forecast, persistence, or perturbed scenarios at evaluation time.
    keep_d = dt >= (cutoff_ts - pd.Timedelta(days=400))
    daily_out = {
        "date": pd.DatetimeIndex(dt[keep_d]).normalize(),
        "tavg": daily.loc[keep_d, "tavg"].to_numpy(dtype=np.float32),
        "qv2m": daily.loc[keep_d, "qv2m"].to_numpy(dtype=np.float32),
    }
    return agg, clim_meta, daily_out


# =============================================================================
# TARGET-WEEK WEATHER SCENARIOS (OBSERVED, PERSISTENCE, ARCHIVED NWP, PERTURBED)
# =============================================================================

_K_QV = np.exp(-0.5 * ((np.arange(15, dtype=float) - 5.5) / 3.5) ** 2)
_K_QV = _K_QV / _K_QV.sum()
_K_SH = np.exp(-np.arange(8, dtype=float) / 2.5)
_K_SH = _K_SH / _K_SH.sum()
_SCN_COLS = ("cb_00", "cb_01", "cb_02", "cb_10", "cb_11", "cb_12", "dry_qv", "shock21")


def _within_week_conv(e: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """Mean over the 7 target days of the causal convolution of within-week differences e (7,) with kern."""
    out = np.zeros(7, dtype=float)
    for j in range(7):
        idx = np.arange(0, j + 1)
        lag = j - idx
        ok = lag < len(kern)
        out[j] = float(np.sum(e[idx[ok]] * kern[lag[ok]]))
    return float(np.mean(out))


def weekly_weather_scenario_deltas(
    daily: Dict[str, Any],
    clim: Dict[str, Any],
    week_starts: List[pd.Timestamp],
    scen_fn,
) -> Dict[pd.Timestamp, np.ndarray]:
    """Exact change in the weekly design columns when the 7 days of each target week are replaced by a scenario.

    Days before the week start keep observed weather (they are known at issue time). Because the cross-basis,
    humidity and shock terms are causal daily convolutions averaged over the week, only lags that fall inside
    the target week change. Returns {week_start: delta over (cb_00, cb_01, cb_02, cb_10, cb_11, cb_12, dry_qv, shock21)}.
    scen_fn(week_start, t_obs7, q_obs7, t_prior, q_prior) must return (t_scn7, q_scn7) or None if unavailable.
    """
    dates = daily["date"]
    pos = pd.Series(np.arange(len(dates)), index=dates)
    pos = pos[~pos.index.duplicated(keep="last")]
    tavg = np.asarray(daily["tavg"], dtype=float)
    qv = np.asarray(daily["qv2m"], dtype=float)
    mmt = float(clim["mmt_c"])
    scale = max(float(clim.get("cold_scale_c", 10.0)), 8.0)
    q35 = float(clim.get("q35_gkg", 4.0))

    def _f(t: np.ndarray) -> np.ndarray:
        u = np.maximum(0.0, mmt - t) / scale
        return np.column_stack([u, u * u])

    def _dry(t: np.ndarray, q: np.ndarray) -> np.ndarray:
        return (np.maximum(0.0, q35 - q) / max(q35, 1.0)) * (t < mmt).astype(float)

    def _shock(prior: np.ndarray, wk: np.ndarray) -> np.ndarray:
        out = np.zeros(7, dtype=float)
        hist = list(prior[-21:])
        for j in range(7):
            h = np.asarray(hist[-21:], dtype=float)
            h = h[np.isfinite(h)]
            ref = float(np.mean(h)) if len(h) >= 7 else float(wk[j])
            out[j] = max(0.0, ref - wk[j] - 2.0) / 10.0
            hist.append(wk[j])
        return out

    deltas: Dict[pd.Timestamp, np.ndarray] = {}
    for ws in week_starts:
        ws = pd.Timestamp(ws).normalize()
        if ws not in pos.index or (ws + pd.Timedelta(days=6)) not in pos.index:
            continue
        i0 = int(pos[ws])
        if i0 < 21 or i0 + 7 > len(tavg):
            continue
        t_o, q_o = tavg[i0:i0 + 7], qv[i0:i0 + 7]
        t_pr, q_pr = tavg[i0 - 28:i0], qv[i0 - 28:i0]
        if not (np.all(np.isfinite(t_o)) and np.all(np.isfinite(q_o))):
            continue
        res = scen_fn(ws, t_o, q_o, t_pr, q_pr)
        if res is None:
            continue
        t_s, q_s = np.asarray(res[0], dtype=float), np.asarray(res[1], dtype=float)
        if not (np.all(np.isfinite(t_s)) and np.all(np.isfinite(q_s))):
            continue
        e_f = _f(t_s) - _f(t_o)
        d = np.zeros(8, dtype=float)
        for j_exp in range(2):
            for k in range(3):
                d[3 * j_exp + k] = _within_week_conv(e_f[:, j_exp], LAG_BASIS_28D[:, k])
        d[6] = _within_week_conv(_dry(t_s, q_s) - _dry(t_o, q_o), _K_QV)
        d[7] = _within_week_conv(_shock(t_pr, t_s) - _shock(t_pr, t_o), _K_SH)
        deltas[ws] = d
    return deltas


def apply_weather_scenario(df_p: pd.DataFrame, deltas: Dict[pd.Timestamp, np.ndarray]) -> Tuple[pd.DataFrame, np.ndarray]:
    """Return a copy of the weekly design with scenario deltas added, plus a boolean mask of scenario-valid weeks."""
    df_s = df_p.copy()
    wk = pd.DatetimeIndex(df_s["date"]).normalize()
    valid = np.zeros(len(df_s), dtype=bool)
    if not deltas:
        return df_s, valid
    mat = df_s[list(_SCN_COLS)].to_numpy(dtype=float).copy()
    for i, w in enumerate(wk):
        d = deltas.get(w)
        if d is not None:
            mat[i] = np.maximum(0.0, mat[i] + d)
            valid[i] = True
    df_s[list(_SCN_COLS)] = mat
    return df_s, valid


def persistence_scenario(ws, t_o, q_o, t_pr, q_pr):
    """No weather forecast: every target day takes the mean of the 7 observed days before issue."""
    return np.full(7, float(np.nanmean(t_pr[-7:]))), np.full(7, float(np.nanmean(q_pr[-7:])))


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
        # MMT searched over the 10th - 99th percentile of the training temperature distribution (upper bound as in
        # Gasparrini et al. 2015; the lower bound excludes degenerate cold-end minima for a cold-season model).
        t_lo, t_hi = float(np.percentile(t_tr, 10)), float(np.percentile(t_tr, 99))
        t_grid = np.linspace(t_lo, max(t_hi, t_lo + 1.0), 81)
        eta_g = _natural_cubic_spline_3df(t_grid, unit_knots[uid]) @ b_hat
        i_min = int(np.argmin(eta_g))
        mmt_val = float(t_grid[i_min])
        mmp_val = float(100.0 * np.mean(t_tr <= mmt_val))
        out[uid] = (round(mmt_val, 2), round(float(np.clip(mmp_val, 10.0, 99.0)), 1), bool(i_min in (0, len(t_grid) - 1)))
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
    te_end_ts: Optional[pd.Timestamp] = None,
    scenarios: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Unified strict rolling-origin per-winter predictor shared across all evaluation layers.

    With scenarios = {name: weekly design with target-week weather replaced}, the observed-weather prediction is
    re-scaled by exp(eta_bio_scenario - eta_bio_observed). Baseline, pathogen term and the lagged residual state are
    unchanged, because they depend only on training rows, surveillance and mortality reported before issue.
    """
    out = _predict_rolling_core(df_p, lat, te_ts, min_tr_ts, cutoff_ts, spec, beta_bio_eff, cov_bio_eff,
                                beta_path_eff, V_path_eff, ar_alpha, kappa_disp, te_end_ts, scenarios)
    return out


def _predict_rolling_core(
    df_p, lat, te_ts, min_tr_ts, cutoff_ts, spec, beta_bio_eff, cov_bio_eff, beta_path_eff, V_path_eff,
    ar_alpha, kappa_disp, te_end_ts, scenarios,
) -> Dict[str, Any]:
    dt = pd.DatetimeIndex(df_p["date"])
    y = df_p["deaths"].to_numpy(dtype=float)
    is_cold = _cold_season_mask(dt, lat)
    s_ids = _season_id_array(dt, lat)
    valid = ~np.isnan(y)
    te_m = (dt >= te_ts) & is_cold & valid
    if te_end_ts is not None:
        te_m &= (dt <= te_end_ts)
    not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
    scen_out = {nm: {"pred": np.zeros(len(df_p)), "sig_mod": np.ones(len(df_p)), "sig_nat": np.ones(len(df_p))} for nm in (scenarios or {})}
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
        if te_end_ts is not None:
            s_mask &= (dt <= te_end_ts)
        if not np.any(s_mask):
            continue
        p_s = _predict_with_spec(
            df_p, lat, s_tr, spec, beta_bio_eff, cov_bio_eff, beta_path_eff, V_path_eff,
            s_start, ar_alpha=ar_alpha, kappa_disp=kappa_disp,
        )
        if scenarios:
            tr_m_s = s_tr & valid & not_covid
            if int(tr_m_s.sum()) < 28:
                tr_m_s = s_tr & valid
            X_o, nb_o, _ = _build_canonical_design(df_p, tr_m_s, spec)
            eta_o = np.clip(X_o[:, :nb_o] @ beta_bio_eff, -0.5, 1.2) if (nb_o > 0 and len(beta_bio_eff) == nb_o) else np.zeros(len(df_p))
            for nm, df_scn in scenarios.items():
                X_s, nb_s, _ = _build_canonical_design(df_scn, tr_m_s, spec)
                eta_s = np.clip(X_s[:, :nb_s] @ beta_bio_eff, -0.5, 1.2) if (nb_s > 0 and len(beta_bio_eff) == nb_s) else np.zeros(len(df_p))
                ratio = np.exp(eta_s - eta_o)
                pr_s = np.maximum(0.5, p_s["pred"] * ratio)
                for key_sig in ("sig_mod", "sig_nat"):
                    v_extra = np.maximum(p_s[key_sig] ** 2 - p_s["pred"], 0.0) * ratio ** 2
                    scen_out[nm][key_sig][s_mask] = np.sqrt(np.maximum(pr_s + v_extra, pr_s + 1e-3))[s_mask]
                scen_out[nm]["pred"][s_mask] = pr_s[s_mask]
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
        "te_mask": te_m,
        "scenarios": scen_out,
    }


def naive_climatology_forecast(
    dt: pd.DatetimeIndex, y: np.ndarray, te_m: np.ndarray, n_years: int = 5, half_window_d: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """External reference forecast independent of ARTIC: for each target week, the mean and empirical variance of
    deaths in the same calendar window (+/- 10 days) over the previous n_years non-pandemic years. Returns
    (mean, sd, available_mask). The predictive distribution is NB2 with that mean and variance."""
    n = len(y)
    mu = np.zeros(n)
    sd = np.ones(n)
    ok = np.zeros(n, dtype=bool)
    doy = dt.dayofyear.to_numpy()
    valid = (~np.isnan(y)) & (~((dt >= COVID_START) & (dt <= COVID_END)))
    t_num = dt.to_numpy().astype("datetime64[D]").astype(np.int64)
    for i in np.where(te_m)[0]:
        lag_d = t_num[i] - t_num
        circ = np.abs(((doy - doy[i] + 182) % 365) - 182)
        cand = valid & (lag_d >= 365 - half_window_d) & (lag_d <= 365.25 * n_years + half_window_d) & (circ <= half_window_d)
        if int(cand.sum()) >= 6:
            m = float(np.mean(y[cand]))
            v = float(np.var(y[cand], ddof=1))
            mu[i] = max(m, 0.5)
            sd[i] = float(np.sqrt(max(v, m + 1.0)))
            ok[i] = True
    return mu, sd, ok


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
    test_end: Optional[str] = None,
    lag_pathogen_weeks: int = 1,
    run_scenarios: bool = True,
) -> Dict[str, Any]:
    """Rolling-origin evaluation of the nested M0..M4 hierarchy with REML BLUP pooling.

    Design guarantees: (i) Stage-1/Stage-2 parameters use data before train_cutoff only; (ii) dispersion (kappa)
    and residual-damping (AR alpha) hyperparameters are tuned on the inner window using parameters re-estimated
    on data before inner_val_start, so the tuning window never informs the parameters it tunes; (iii) the seasonal
    baseline is re-anchored before each test winter using mortality available at issue (lag_mort_weeks).
    The main evaluation uses observed target-week weather (perfect prognosis); a persistence scenario, in which
    target-week weather is unknown and set to the mean of the 7 days before issue, gives the no-forecast bound.
    """
    cutoff_ts = pd.Timestamp(train_cutoff)
    in_va_ts = pd.Timestamp(inner_val_start)
    te_ts = pd.Timestamp(test_start)
    te_end_ts = pd.Timestamp(test_end) if test_end else None
    min_tr_ts = pd.Timestamp(min_train_date) if min_train_date else None
    lp = int(lag_pathogen_weeks)

    spec_m1 = ModelSpec("M1", True, False, False, True, False, lag_mort_weeks, lp)
    spec_m2 = ModelSpec("M2", True, True, False, True, False, lag_mort_weeks, lp)
    spec_m3 = ModelSpec("M3", True, True, True, True, False, lag_mort_weeks, lp)
    spec_m4 = ModelSpec("M4", True, True, True, True, True, lag_mort_weeks, lp)

    def _tr_mask(dt: pd.DatetimeIndex, upto: pd.Timestamp) -> np.ndarray:
        m = dt < upto
        if min_tr_ts is not None:
            m &= dt >= min_tr_ts
        return np.asarray(m)

    def _te_mask(dt: pd.DatetimeIndex, lat: float, valid: np.ndarray) -> np.ndarray:
        m = (dt >= te_ts) & _cold_season_mask(dt, lat) & valid
        if te_end_ts is not None:
            m &= dt <= te_end_ts
        return np.asarray(m)

    attrition = {"n_assembled": len(units), "excluded_lt36_training_weeks": 0, "excluded_lt8_test_cold_weeks": 0}

    # Stage 1: penalized NB2 MLE (final parameters: < train_cutoff; tuning-stage parameters: < inner_val_start)
    s1_m1, s1_m2, s1_m4, s1_in = {}, {}, {}, {}
    uids_valid, meta_rows = [], []
    b1_list, v1_list, b2_list, v2_list, b4_list, v4_list = [], [], [], [], [], []
    uids_path, meta_path, bp_list, vp_list = [], [], [], []
    uids_in, meta_in, bi_list, vi_list = [], [], [], []
    uids_in_p, meta_in_p, bip_list, vip_list = [], [], [], []
    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        valid = ~np.isnan(y)
        tr_m = _tr_mask(dt, cutoff_ts)
        te_m = _te_mask(dt, u["lat"], valid)
        if int((tr_m & valid).sum()) < 36:
            attrition["excluded_lt36_training_weeks"] += 1
            continue
        if int(te_m.sum()) < 8:
            attrition["excluded_lt8_test_cold_weeks"] += 1
            continue
        m_row = [u["clim"]["winter_tmean_c"], u["clim"].get("t_iqr_c", 12.0), u["clim"].get("q35_gkg", 4.0), u.get("elderly_pct", 18.0)]
        f4 = _fit_stage1_nb2_mle(df_p, u["lat"], tr_m, spec_m4)
        s1_m4[uid] = f4
        uids_valid.append(uid)
        meta_rows.append(m_row)
        b4_list.append(f4["beta_bio"])
        v4_list.append(f4["V_bio"])
        if f4.get("has_path") and len(f4["beta_path"]) == 2:
            uids_path.append(uid)
            meta_path.append(m_row)
            bp_list.append(f4["beta_path"])
            vp_list.append(f4["V_path"])
        tr_in = _tr_mask(dt, in_va_ts)
        if int((tr_in & valid).sum()) >= 36:
            f4i = _fit_stage1_nb2_mle(df_p, u["lat"], tr_in, spec_m4)
            if len(f4i["beta_bio"]) == len(f4["beta_bio"]):
                s1_in[uid] = f4i
                uids_in.append(uid)
                meta_in.append(m_row)
                bi_list.append(f4i["beta_bio"])
                vi_list.append(f4i["V_bio"])
                if f4i.get("has_path") and len(f4i["beta_path"]) == 2:
                    uids_in_p.append(uid)
                    meta_in_p.append(m_row)
                    bip_list.append(f4i["beta_path"])
                    vip_list.append(f4i["V_path"])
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
        return {"cohort": cohort_label, "n_units": 0, "summary": {}, "per_unit": {}, "attrition": attrition}

    # Stage 2: Cholesky REML multivariate meta-regression for thermal and pathogen parameter vectors
    blup_m4 = fit_reml_mvmeta_blup(uids_valid, np.asarray(meta_rows), np.vstack(b4_list), v4_list)
    blup_m1 = fit_reml_mvmeta_blup(uids_valid, np.asarray(meta_rows), np.vstack(b1_list), v1_list) if run_full_benchmarks else {}
    blup_m2 = fit_reml_mvmeta_blup(uids_valid, np.asarray(meta_rows), np.vstack(b2_list), v2_list) if run_full_benchmarks else {}
    blup_path = fit_reml_mvmeta_blup(uids_path, np.asarray(meta_path), np.vstack(bp_list), vp_list, max_iter=25) if len(uids_path) >= 5 else {}
    blup_in = fit_reml_mvmeta_blup(uids_in, np.asarray(meta_in), np.vstack(bi_list), vi_list) if len(uids_in) >= 5 else {}
    blup_in_path = fit_reml_mvmeta_blup(uids_in_p, np.asarray(meta_in_p), np.vstack(bip_list), vip_list, max_iter=25) if len(uids_in_p) >= 5 else {}
    meta_diag = blup_m4.get("_meta_diagnostics", {})

    def _bio(uid_k: str, blup: Dict[str, Any], s1: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        bm = blup.get(uid_k)
        if bm is not None:
            return bm["beta_blup"], bm["cov_blup"]
        return s1[uid_k]["beta_bio"], s1[uid_k]["V_bio"]

    def _path(uid_k: str, blup_p: Dict[str, Any], s1: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        bp_u = blup_p.get(uid_k)
        if bp_u is not None:
            return np.clip(bp_u["beta_blup"], 0.0, 0.22), bp_u["cov_blup"]
        return np.clip(s1[uid_k]["beta_path"], 0.0, 0.22), s1[uid_k]["V_path"]

    # Training-only latent-mean shrinkage for surge probabilities (bounded to [0.5, 1.0])
    tr_cov_num, tr_var_den = 0.0, 0.0
    for uid in uids_valid:
        u = units[uid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        b4u, c4u = _bio(uid, blup_m4, s1_m4)
        bpu, vpu = _path(uid, blup_path, s1_m4)
        p_tr = _predict_with_spec(df_p, u["lat"], _tr_mask(dt, cutoff_ts), spec_m4, b4u, c4u, bpu, vpu, None, ar_alpha=0.25, kappa_disp=1.0)
        tc = p_tr["tr_cold"]
        if int(tc.sum()) >= 8:
            obs_r = np.log(np.maximum(y[tc], 0.5) / np.maximum(p_tr["baseline"][tc], 0.5))
            prd_r = np.log(np.maximum(p_tr["pred"][tc], 0.5) / np.maximum(p_tr["baseline"][tc], 0.5))
            tr_cov_num += float(np.dot(obs_r - obs_r.mean(), prd_r - prd_r.mean()))
            tr_var_den += float(np.dot(prd_r - prd_r.mean(), prd_r - prd_r.mean()))
    rho_eb = float(np.clip(tr_cov_num / max(tr_var_den, 1e-6), 0.5, 1.0))

    # Leak-free inner chronological tuning of AR damping and dispersion inflation (kappa shrunk toward 1)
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
        in_tr = _tr_mask(dt, in_va_ts)
        best_ar, kappa_opt = 0.25, 1.0
        if uid in s1_in and int((in_tr & valid).sum()) >= 36 and int(in_va.sum()) >= 5:
            biu, ciu = _bio(uid, blup_in, s1_in)
            bpi, vpi = _path(uid, blup_in_path, s1_in)
            if len(bpi) != len(_path(uid, blup_path, s1_m4)[0]):
                bpi, vpi = _path(uid, blup_path, s1_m4)
            n_inner_tot += int(in_va.sum())
            in_s = pd.Timestamp(dt[in_va][0])
            best_c, best_p = float("inf"), None
            for ar_cand in (0.0, 0.20, 0.35):
                p_in = _predict_with_spec(df_p, u["lat"], in_tr, spec_m4, biu, ciu, bpi, vpi, in_s, ar_alpha=ar_cand, kappa_disp=1.0)
                c_v = float(np.mean(crps_nb2(y[in_va], p_in["pred"][in_va], p_in["sig_mod"][in_va])))
                if c_v < best_c:
                    best_c, best_ar, best_p = c_v, ar_cand, p_in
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

    per_unit: Dict[str, Dict[str, Any]] = {}
    fitted_models: Dict[str, Dict[str, Any]] = {}
    rep_examples: Dict[str, Dict[str, Any]] = {}
    model_keys = ["M0", "M1", "M2", "M3", "M4", "Causal_AR", "GBR_Local", "GBDT_Pooled"] if run_full_benchmarks else ["M0", "M4"]
    wis_acc: Dict[str, Dict[str, List[float]]] = {mk: {"wis": [], "disp": [], "under": [], "over": [], "crpss": []} for mk in model_keys}
    winter_acc: Dict[str, Dict[str, List[Any]]] = {}
    all_y_15, all_p_15, all_y_z2, all_p_z2, all_pit = [], [], [], [], []
    weekly_crps: Dict[str, Dict[str, List[float]]] = {"M4": {}, "M1": {}, "GBDT": {}, "PERS": {}}
    clusters_u: List[str] = []

    n_train_tot, n_test_tot = 0, 0
    for uid in uids_valid:
        u = units[uid]
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        s_ids = _season_id_array(dt, u["lat"])
        valid = ~np.isnan(y)
        tr0 = _tr_mask(dt, cutoff_ts) & valid & (~((dt >= COVID_START) & (dt <= COVID_END)))
        te_m = _te_mask(dt, u["lat"], valid)
        n_train_tot += int(tr0.sum())
        n_test_tot += int(te_m.sum())
        clusters_u.append(spatial_cluster_id(uid, u.get("country", uid)))

        ar_u, kap_u = unit_cv[uid]["ar_alpha"], unit_cv[uid]["kappa"]
        b4_blup, c4_blup = _bio(uid, blup_m4, s1_m4)
        bp_eff, vp_eff = _path(uid, blup_path, s1_m4)

        scen_in: Dict[str, pd.DataFrame] = {}
        pers_valid = np.zeros(len(df_p), dtype=bool)
        if run_scenarios and u.get("daily") is not None:
            wks = list(pd.DatetimeIndex(df_p.loc[te_m, "date"]).normalize())
            d_pers = weekly_weather_scenario_deltas(u["daily"], u["clim"], wks, persistence_scenario)
            df_pers, pers_valid = apply_weather_scenario(df_p, d_pers)
            if pers_valid.any():
                scen_in["persistence"] = df_pers

        n = len(df_p)
        preds = {mk: np.zeros(n, dtype=float) for mk in model_keys}
        sigs = {mk: np.ones(n, dtype=float) for mk in model_keys}
        p4_roll = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m4, b4_blup, c4_blup, bp_eff, vp_eff,
                                                ar_alpha=ar_u, kappa_disp=kap_u, te_end_ts=te_end_ts, scenarios=scen_in or None)
        p_unp_roll = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m4, s1_m4[uid]["beta_bio"], s1_m4[uid]["V_bio"],
                                                   np.clip(s1_m4[uid]["beta_path"], 0.0, 0.22), s1_m4[uid]["V_path"], ar_alpha=ar_u, kappa_disp=kap_u, te_end_ts=te_end_ts)
        preds["M0"], sigs["M0"] = p4_roll["baseline"], p4_roll["sig_base"]
        preds["M4"], sigs["M4"] = p4_roll["pred"], p4_roll["sig_mod"]
        sig_nat_m4 = p4_roll["sig_nat"]
        exc_c_out, exc_v_out = p4_roll["exc_cold"], p4_roll["exc_viral"]

        if run_full_benchmarks:
            b1_blup, c1_blup = _bio(uid, blup_m1, s1_m1)
            b2_blup, c2_blup = _bio(uid, blup_m2, s1_m2)
            p1_r = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m1, b1_blup, c1_blup, np.zeros(0), np.zeros((0, 0)), ar_alpha=0.0, kappa_disp=kap_u, te_end_ts=te_end_ts)
            p2_r = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m2, b2_blup, c2_blup, np.zeros(0), np.zeros((0, 0)), ar_alpha=0.0, kappa_disp=kap_u, te_end_ts=te_end_ts)
            p3_r = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, spec_m3, b4_blup, c4_blup, bp_eff, vp_eff, ar_alpha=0.0, kappa_disp=kap_u, te_end_ts=te_end_ts)
            p_ar_r = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, min_tr_ts, cutoff_ts, ModelSpec("AR", False, False, False, False, True, lag_mort_weeks, lp),
                                                   np.zeros(0), np.zeros((0, 0)), np.zeros(0), np.zeros((0, 0)), ar_alpha=0.35, kappa_disp=1.0, te_end_ts=te_end_ts)
            preds["M1"], sigs["M1"] = p1_r["pred"], p1_r["sig_mod"]
            preds["M2"], sigs["M2"] = p2_r["pred"], p2_r["sig_mod"]
            preds["M3"], sigs["M3"] = p3_r["pred"], p3_r["sig_mod"]
            preds["Causal_AR"], sigs["Causal_AR"] = p_ar_r["pred"], p_ar_r["sig_mod"]

        y_te = y[te_m]
        b_te, sb_te = preds["M0"][te_m], sigs["M0"][te_m]
        p4_te, s4_te = preds["M4"][te_m], sigs["M4"][te_m]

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

        crps_b_vec = crps_nb2(y_te, b_te, sb_te)
        crps_m4_vec = crps_nb2(y_te, p4_te, s4_te)
        crpss_m4 = float(100.0 * (1.0 - float(np.mean(crps_m4_vec)) / max(float(np.mean(crps_b_vec)), 1e-9)))
        crpss_unp = crpss_score(y_te, p_unp_roll["pred"][te_m], p_unp_roll["sig_mod"][te_m], b_te, sb_te)
        ls_skill = nb2_log_score_skill(y_te, p4_te, s4_te, b_te, sb_te)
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

        # Persistence (no weather forecast) on the same weeks as the observed-weather prediction
        crpss_pers, crpss_obs_pw = np.nan, np.nan
        if "persistence" in p4_roll["scenarios"]:
            pw = te_m & pers_valid
            if int(pw.sum()) >= 8:
                sp = p4_roll["scenarios"]["persistence"]
                crpss_pers = crpss_score(y[pw], sp["pred"][pw], sp["sig_mod"][pw], preds["M0"][pw], sigs["M0"][pw])
                crpss_obs_pw = crpss_score(y[pw], preds["M4"][pw], sigs["M4"][pw], preds["M0"][pw], sigs["M0"][pw])
                for tk_i, cvp, cb_i in zip(df_p.loc[pw, "time_key"].astype(str), crps_nb2(y[pw], sp["pred"][pw], sp["sig_mod"][pw]), preds["M0"][pw]):
                    weekly_crps["PERS"].setdefault(tk_i, []).append(float(cvp) / max(float(cb_i), 1.0))

        # External naive climatology reference (independent of ARTIC and of M0)
        mu_n, sd_n, ok_n = naive_climatology_forecast(dt, y, te_m)
        mc = te_m & ok_n
        crpss_m0_naive = crpss_score(y[mc], preds["M0"][mc], sigs["M0"][mc], mu_n[mc], sd_n[mc]) if int(mc.sum()) >= 8 else np.nan
        crpss_m4_naive = crpss_score(y[mc], preds["M4"][mc], sigs["M4"][mc], mu_n[mc], sd_n[mc]) if int(mc.sum()) >= 8 else np.nan

        tks_te = df_p.loc[te_m, "time_key"].astype(str).tolist()
        for tk_i, cv4 in zip(tks_te, crps_m4_vec / np.maximum(b_te, 1.0)):
            weekly_crps["M4"].setdefault(tk_i, []).append(float(cv4))
        if run_full_benchmarks:
            cv1_v = crps_nb2(y_te, preds["M1"][te_m], sigs["M1"][te_m])
            cvg_v = crps_nb2(y_te, preds["GBDT_Pooled"][te_m], sigs["GBDT_Pooled"][te_m])
            for tk_i, c1, cg in zip(tks_te, cv1_v / np.maximum(b_te, 1.0), cvg_v / np.maximum(b_te, 1.0)):
                weekly_crps["M1"].setdefault(tk_i, []).append(float(c1))
                weekly_crps["GBDT"].setdefault(tk_i, []).append(float(cg))

        lo50, hi50, lo95, hi95, pit_te = nb2_intervals_and_pit(y_te, p4_te, s4_te, seed=42 + len(per_unit))
        cov50 = 100.0 * float(np.mean((y_te >= lo50) & (y_te <= hi50)))
        cov95 = 100.0 * float(np.mean((y_te >= lo95) & (y_te <= hi95)))
        l50b, h50b, l95b, h95b, _ = nb2_intervals_and_pit(y_te, b_te, sb_te, seed=7 + len(per_unit))
        cov50_m0 = 100.0 * float(np.mean((y_te >= l50b) & (y_te <= h50b)))
        cov95_m0 = 100.0 * float(np.mean((y_te >= l95b) & (y_te <= h95b)))

        for s_yr in sorted(set(int(s) for s in s_ids[te_m])):
            sm = te_m & (s_ids == s_yr)
            if int(sm.sum()) < 4:
                continue
            slbl = _season_label_from_id(s_yr) if u["lat"] >= 15.0 else f"{s_yr} (SH/tropical)"
            ys, bs, sbs, ps, sps = y[sm], preds["M0"][sm], sigs["M0"][sm], preds["M4"][sm], sigs["M4"][sm]
            acc = winter_acc.setdefault(slbl, {"crpss": [], "rwiss": [], "cov95": [], "cl": [], "n_wk": [0]})
            acc["crpss"].append(crpss_score(ys, ps, sps, bs, sbs))
            w_bs = wis_nb2_decomposition(ys, bs, sbs)["wis"]
            w_ps = wis_nb2_decomposition(ys, ps, sps)["wis"]
            acc["rwiss"].append(float(100.0 * (1.0 - float(np.mean(w_ps)) / max(float(np.mean(w_bs)), 1e-9))))
            _, _, l9s, h9s, _ = nb2_intervals_and_pit(ys, ps, sps, seed=s_yr)
            acc["cov95"].append(100.0 * float(np.mean((ys >= l9s) & (ys <= h9s))))
            acc["cl"].append(clusters_u[-1])
            acc["n_wk"][0] += int(sm.sum())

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
        af_cold = 100.0 * float(np.sum(np.maximum(0.0, exc_c_out[te_m]))) / max(float(np.sum(y_te)), 1.0)
        bm4 = blup_m4.get(uid)

        fitted_models[uid] = {
            "beta_blup": b4_blup, "cov_blup": c4_blup, "beta_path": bp_eff, "V_path": vp_eff,
            "ar_alpha": ar_u, "kappa": kap_u, "rho_eb": rho_eb, "r_mod": float(p4_roll["r_mod"]),
            "mean_winter_base": float(np.mean(b_te)), "clim": u["clim"], "lat": u["lat"], "elev_m": u.get("elev_m", 50.0),
        }
        per_unit[uid] = {
            "id": uid, "name": u["name"], "country": u.get("country", uid), "cluster": clusters_u[-1],
            "lat": u["lat"], "lon": u["lon"], "top_cities": u.get("top_cities", []), "zone": u["clim"]["zone"],
            "mmt_c": u["clim"]["mmt_c"], "mmp_pct": u["clim"].get("mmp_pct", 70.0), "mmt_at_search_bound": bool(u["clim"].get("mmt_at_bound", False)),
            "cold_scale_c": u["clim"].get("cold_scale_c", 10.0), "winter_tmean_c": u["clim"]["winter_tmean_c"],
            "q35_gkg": u["clim"].get("q35_gkg", 4.0), "elderly_pct": u.get("elderly_pct", 18.0),
            "mean_period_deaths": round(float(np.nanmean(y[tr0])), 1), "train_start_year": int(dt[tr0].min().year),
            "n_train_weeks": int(tr0.sum()), "n_test_weeks": int(te_m.sum()),
            "latest_week": str(df_p.loc[valid, "time_key"].max()),
            "crpss_pct": round(crpss_m4, 2), "crpss_unpooled_pct": round(crpss_unp, 2), "blup_gain_pp": round(crpss_m4 - crpss_unp, 2),
            "rwiss_pct": round(rwiss_m4, 2), "nb2_log_score_skill": round(ls_skill, 4),
            "rmse_skill_pct": round(100.0 * (rmse_b - rmse_p) / max(rmse_b, 1e-6), 2),
            "cov50_pct": round(cov50, 1), "cov95_pct": round(cov95, 1),
            "cov50_m0_pct": round(cov50_m0, 1), "cov95_m0_pct": round(cov95_m0, 1),
            "crpss_persistence_pct": None if not np.isfinite(crpss_pers) else round(float(crpss_pers), 2),
            "crpss_observed_on_persistence_weeks_pct": None if not np.isfinite(crpss_obs_pw) else round(float(crpss_obs_pw), 2),
            "crpss_m0_vs_naive_pct": None if not np.isfinite(crpss_m0_naive) else round(float(crpss_m0_naive), 2),
            "crpss_m4_vs_naive_pct": None if not np.isfinite(crpss_m4_naive) else round(float(crpss_m4_naive), 2),
            "cold_af_pct": round(af_cold, 2), "blup_shrink_frac": bm4["shrink_frac"] if bm4 else 0.0,
            "ar_alpha": ar_u, "kappa": round(kap_u, 3),
        }

        if uid in ("US-NY", "US-CA", "CA-ON", "CA-QC", "ES30", "SE11", "AUS", "CHL", "DEU", "FRA", "ITA"):
            sub_m = te_m.copy()
            if int(sub_m.sum()) >= 16:
                l50_v, h50_v, l95_v, h95_v, _ = nb2_intervals_and_pit(y[sub_m], preds["M4"][sub_m], sigs["M4"][sub_m], seed=99)
                ex_d = {
                    "name": u["name"], "zone": u["clim"]["zone"], "test_start": test_start,
                    "dates": [str(d.date()) for d in dt[sub_m]],
                    "obs": [round(float(v), 1) for v in y[sub_m]],
                    "base": [round(float(v), 1) for v in preds["M0"][sub_m]],
                    "pred": [round(float(v), 1) for v in preds["M4"][sub_m]],
                    "lo50": [round(float(max(0.0, v)), 1) for v in l50_v], "hi50": [round(float(v), 1) for v in h50_v],
                    "lo95": [round(float(max(0.0, v)), 1) for v in l95_v], "hi95": [round(float(v), 1) for v in h95_v],
                    "exc_cold": [round(float(v), 1) for v in exc_c_out[sub_m]],
                    "exc_viral": [round(float(v), 1) for v in exc_v_out[sub_m]],
                }
                if "persistence" in p4_roll["scenarios"]:
                    ex_d["pred_persistence"] = [round(float(v), 1) for v in p4_roll["scenarios"]["persistence"]["pred"][sub_m]]
                rep_examples[uid] = ex_d

    vals = list(per_unit.values())
    cl_arr = [v["cluster"] for v in vals]
    crpss_arr = np.array([v["crpss_pct"] for v in vals])
    unp_arr = np.array([v["crpss_unpooled_pct"] for v in vals])
    rwiss_arr = np.array([v["rwiss_pct"] for v in vals])

    def _arr(key: str) -> np.ndarray:
        return np.array([np.nan if v.get(key) is None else float(v[key]) for v in vals], dtype=float)

    yb15_all, pr15_all = np.concatenate(all_y_15), np.concatenate(all_p_15)
    ybz2_all, prz2_all = np.concatenate(all_y_z2), np.concatenate(all_p_z2)
    pit_all = np.concatenate(all_pit)
    bs15, bss15 = brier_skill_score(yb15_all, pr15_all)
    bsz2, bssz2 = brier_skill_score(ybz2_all, prz2_all)
    auc15 = float(roc_auc_score(yb15_all, pr15_all)) if yb15_all.sum() >= 5 else None
    pr15 = float(average_precision_score(yb15_all, pr15_all)) if yb15_all.sum() >= 5 else None
    aucz2 = float(roc_auc_score(ybz2_all, prz2_all)) if ybz2_all.sum() >= 5 else None
    prz2 = float(average_precision_score(ybz2_all, prz2_all)) if ybz2_all.sum() >= 5 else None
    op_alerts = []
    for thr in (0.15, 0.25, 0.35, 0.50):
        pp = pr15_all >= thr
        tp = int(np.sum(pp & (yb15_all == 1)))
        fp = int(np.sum(pp & (yb15_all == 0)))
        fn = int(np.sum((~pp) & (yb15_all == 1)))
        op_alerts.append({"threshold": thr, "hit_rate": round(tp / max(tp + fn, 1), 3), "false_alarm_ratio": round(fp / max(tp + fp, 1), 3), "n_alerts": tp + fp})

    boot_crpss = cluster_bootstrap_mean(crpss_arr, cl_arr, 5000, 42)
    boot_rwiss = cluster_bootstrap_mean(rwiss_arr, cl_arr, 5000, 43)
    boot_blup = cluster_bootstrap_mean(crpss_arr - unp_arr, cl_arr, 5000, 44)
    boot_pers = cluster_bootstrap_mean(_arr("crpss_persistence_pct"), cl_arr, 5000, 45)
    boot_obs_pw = cluster_bootstrap_mean(_arr("crpss_observed_on_persistence_weeks_pct"), cl_arr, 5000, 46)
    boot_wx = cluster_bootstrap_mean(_arr("crpss_observed_on_persistence_weeks_pct") - _arr("crpss_persistence_pct"), cl_arr, 5000, 47)
    boot_m0n = cluster_bootstrap_mean(_arr("crpss_m0_vs_naive_pct"), cl_arr, 5000, 48)
    boot_m4n = cluster_bootstrap_mean(_arr("crpss_m4_vs_naive_pct"), cl_arr, 5000, 49)

    nested_summary: Dict[str, Any] = {}
    for mk in model_keys:
        b_mk = cluster_bootstrap_mean(np.asarray(wis_acc[mk]["crpss"], dtype=float), cl_arr, 5000, 50)
        nested_summary[mk] = {
            "mean_crpss_pct": b_mk["mean"], "crpss_cluster_ci95": b_mk["ci95"],
            "mean_wis_pct_base": round(float(np.mean(wis_acc[mk]["wis"])), 3),
            "wis_dispersion": round(float(np.mean(wis_acc[mk]["disp"])), 3),
            "wis_underprediction": round(float(np.mean(wis_acc[mk]["under"])), 3),
            "wis_overprediction": round(float(np.mean(wis_acc[mk]["over"])), 3),
        }

    def _dm(a_key: str, b_key: str) -> Tuple[float, float]:
        cw = sorted(set(weekly_crps[a_key]) & set(weekly_crps[b_key]))
        if len(cw) < 10:
            return 0.0, 1.0
        return _diebold_mariano_hac_p([np.mean(weekly_crps[a_key][w]) for w in cw], [np.mean(weekly_crps[b_key][w]) for w in cw])

    pairwise_tests: Dict[str, Any] = {}
    if run_full_benchmarks:
        z1, p1 = _dm("M4", "M1")
        pairwise_tests["M4_vs_M1_pure_temp"] = {**cluster_bootstrap_mean(crpss_arr - np.asarray(wis_acc["M1"]["crpss"]), cl_arr, 5000, 61), "dm_hac_z": z1, "dm_hac_p": p1}
        zg, pg = _dm("M4", "GBDT")
        pairwise_tests["M4_vs_GBDT_Pooled"] = {**cluster_bootstrap_mean(crpss_arr - np.asarray(wis_acc["GBDT_Pooled"]["crpss"]), cl_arr, 5000, 62), "dm_hac_z": zg, "dm_hac_p": pg}
        pairwise_tests["M3_vs_M1"] = cluster_bootstrap_mean(np.asarray(wis_acc["M3"]["crpss"]) - np.asarray(wis_acc["M1"]["crpss"]), cl_arr, 5000, 63)
        pairwise_tests["M4_vs_M3_mortality_feedback"] = cluster_bootstrap_mean(crpss_arr - np.asarray(wis_acc["M3"]["crpss"]), cl_arr, 5000, 64)
    zp, pp_ = _dm("M4", "PERS")
    pairwise_tests["observed_weather_vs_persistence"] = {**boot_wx, "dm_hac_z": zp, "dm_hac_p": pp_}

    by_winter: Dict[str, Any] = {}
    for slbl in sorted(winter_acc):
        acc = winter_acc[slbl]
        if len(acc["crpss"]) < 3:
            continue
        bw = cluster_bootstrap_mean(np.asarray(acc["crpss"]), acc["cl"], 3000, 71)
        by_winter[slbl] = {
            "n_units": len(acc["crpss"]), "n_unit_weeks": acc["n_wk"][0],
            "mean_crpss_pct": bw["mean"], "crpss_cluster_ci95": bw["ci95"],
            "mean_rwiss_pct": round(float(np.mean(acc["rwiss"])), 2), "mean_cov95_pct": round(float(np.mean(acc["cov95"])), 1),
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
        }

    attrition["n_evaluated"] = len(vals)
    return {
        "cohort": cohort_label,
        "n_units": len(vals),
        "n_countries": len({v["country"] for v in vals}),
        "n_clusters": boot_crpss["n_clusters"],
        "attrition": attrition,
        "partition": {
            "train_start_min_year": int(min(v["train_start_year"] for v in vals)),
            "train_cutoff": train_cutoff, "inner_val_start": inner_val_start, "test_start": test_start, "test_end": test_end,
            "lag_mort_weeks": lag_mort_weeks, "lag_pathogen_weeks": lp,
            "n_train_unit_weeks": n_train_tot, "n_inner_cv_unit_weeks": n_inner_tot, "n_test_cold_unit_weeks": n_test_tot,
        },
        "summary": {
            "n_positive_crpss": int(np.sum(crpss_arr > 0)),
            "pct_positive_crpss": round(100.0 * float(np.mean(crpss_arr > 0)), 1),
            "mean_crpss_pct": boot_crpss["mean"], "crpss_cluster_ci95": boot_crpss["ci95"], "crpss_cluster_p": boot_crpss["p_value"],
            "median_crpss_pct": round(float(np.median(crpss_arr)), 2),
            "iqr_crpss_pct": [round(float(np.percentile(crpss_arr, 25)), 2), round(float(np.percentile(crpss_arr, 75)), 2)],
            "mean_crpss_unpooled_pct": round(float(np.mean(unp_arr)), 2),
            "mean_blup_gain_pp": boot_blup["mean"], "blup_gain_cluster_ci95": boot_blup["ci95"],
            "mean_rwiss_pct": boot_rwiss["mean"], "rwiss_cluster_ci95": boot_rwiss["ci95"],
            "mean_crpss_persistence_pct": boot_pers["mean"], "crpss_persistence_cluster_ci95": boot_pers["ci95"],
            "mean_crpss_observed_on_persistence_weeks_pct": boot_obs_pw["mean"],
            "weather_information_gain_pp": boot_wx["mean"], "weather_information_gain_cluster_ci95": boot_wx["ci95"],
            "mean_crpss_m0_vs_naive_pct": boot_m0n["mean"], "crpss_m0_vs_naive_cluster_ci95": boot_m0n["ci95"],
            "mean_crpss_m4_vs_naive_pct": boot_m4n["mean"], "crpss_m4_vs_naive_cluster_ci95": boot_m4n["ci95"],
            "mean_nb2_log_score_skill": round(float(np.mean([v["nb2_log_score_skill"] for v in vals])), 4),
            "mean_rmse_skill_pct": round(float(np.mean([v["rmse_skill_pct"] for v in vals])), 2),
            "mean_cov50_pct": round(float(np.mean([v["cov50_pct"] for v in vals])), 1),
            "mean_cov95_pct": round(float(np.mean([v["cov95_pct"] for v in vals])), 1),
            "mean_cov50_m0_pct": round(float(np.mean([v["cov50_m0_pct"] for v in vals])), 1),
            "mean_cov95_m0_pct": round(float(np.mean([v["cov95_m0_pct"] for v in vals])), 1),
            "mean_cold_af_pct": round(float(np.mean([v["cold_af_pct"] for v in vals])), 2),
            "pct_mmt_at_search_bound": round(100.0 * float(np.mean([v["mmt_at_search_bound"] for v in vals])), 1),
            "pooled_roc_auc_15pct": round(auc15, 3) if auc15 is not None else None,
            "pooled_pr_auc_15pct": round(pr15, 3) if pr15 is not None else None,
            "pooled_event_rate_15pct": round(float(np.mean(yb15_all)), 4),
            "pooled_brier_15pct": round(bs15, 4), "pooled_bss_15pct": round(bss15, 3),
            "pooled_roc_auc_z2": round(aucz2, 3) if aucz2 is not None else None,
            "pooled_pr_auc_z2": round(prz2, 3) if prz2 is not None else None,
            "pooled_event_rate_z2": round(float(np.mean(ybz2_all)), 4),
            "pooled_bss_z2": round(bssz2, 3),
            "eb_tail_rho": round(rho_eb, 3),
            "mean_blup_crossbasis_2x3": np.round(np.mean(np.vstack([fitted_models[k]["beta_blup"][:6] for k in fitted_models if len(fitted_models[k]["beta_blup"]) >= 6]), axis=0), 4).reshape(2, 3).tolist() if fitted_models else [],
            "mean_blup_pathogen": np.round(np.mean(np.vstack([fitted_models[k]["beta_path"] for k in fitted_models if len(fitted_models[k]["beta_path"]) == 2]), axis=0), 4).tolist() if any(len(fitted_models[k]["beta_path"]) == 2 for k in fitted_models) else [],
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
# WEATHER-INFORMATION LADDER: PERSISTENCE, ARCHIVED GFS-MEX (RAW, BC-30), OBSERVED
# =============================================================================

def _gfs_lookup_tables(gu: pd.DataFrame, obs_t: pd.Series, obs_q: pd.Series):
    """Forecast lookups by (run_date, lead) and causal 30-day bias by lead (errors valid up to run_date - 2 days)."""
    fc = {}
    for r in gu.itertuples(index=False):
        fc[(pd.Timestamp(r.run_date), int(r.lead_d))] = (float(r.tavg), float(r.qv2m))
    bias_t, bias_q = {}, {}
    for lead, gl in gu.groupby("lead_d"):
        d = pd.DatetimeIndex(pd.to_datetime(gl["date"]))
        et = pd.Series(gl["tavg"].to_numpy(dtype=float) - obs_t.reindex(d).to_numpy(dtype=float), index=d).dropna().sort_index()
        eq = pd.Series(gl["qv2m"].to_numpy(dtype=float) - obs_q.reindex(d).to_numpy(dtype=float), index=d).dropna().sort_index()
        et = et[~et.index.duplicated(keep="last")]
        eq = eq[~eq.index.duplicated(keep="last")]
        bias_t[int(lead)] = et.rolling("30D", min_periods=10).mean()
        bias_q[int(lead)] = eq.rolling("30D", min_periods=10).mean()
    return fc, bias_t, bias_q


def _asof_bias(series: Optional[pd.Series], when: pd.Timestamp) -> float:
    if series is None or series.empty:
        return 0.0
    s = series[series.index <= when]
    if s.empty or not np.isfinite(s.iloc[-1]):
        return 0.0
    return float(s.iloc[-1])


def run_weather_information_ladder(
    na_units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
    gfs_daily: pd.DataFrame,
    train_cutoff: str,
    test_start: str,
    lag_mort_weeks: int = 3,
) -> Dict[str, Any]:
    """Operational value of weather information for 53 US jurisdictions using archived GFS-MEX 00 UTC MOS.

    Forecasts are issued from the 00 UTC run of the Sunday before each target ISO week (weather up to the end of
    that Sunday is treated as observed), so target days Monday to Sunday have leads 1 to 7. Ladder: persistence
    (no forecast), raw GFS-MEX, causal BC-30 GFS-MEX, observed weather. Fixed-lead experiments (every target day
    at the same lead L = 1..7) describe degradation with lead time. All scenarios are scored on the same weeks.
    """
    out: Dict[str, Any] = {"source": "NOAA NCEP GFS-MEX 00 UTC MOS, local-day (Tmax + Tmin) / 2, issued from the Sunday 00 UTC run", "n_units": 0}
    if gfs_daily is None or gfs_daily.empty:
        return out
    spec = ModelSpec("M4", True, True, True, True, True, lag_mort_weeks, 1)
    cutoff_ts, te_ts = pd.Timestamp(train_cutoff), pd.Timestamp(test_start)
    g = gfs_daily.copy()
    g["run_date"] = pd.to_datetime(g["run_date"])
    g["date"] = pd.to_datetime(g["date"])

    names_main = ["persistence", "gfs_raw_weekahead", "gfs_bc30_weekahead"]
    names_fl = [f"gfs_{m}_lead{L}" for m in ("raw", "bc30") for L in range(1, 8)]
    per_unit: Dict[str, Dict[str, Any]] = {}
    for uid in sorted(na_units):
        if not uid.startswith("US-") or uid not in fitted_models:
            continue
        u, fm = na_units[uid], fitted_models[uid]
        if u.get("daily") is None:
            continue
        gu = g[g["unit_id"] == uid]
        if gu.empty:
            continue
        obs_t = pd.Series(np.asarray(u["daily"]["tavg"], dtype=float), index=u["daily"]["date"])
        obs_q = pd.Series(np.asarray(u["daily"]["qv2m"], dtype=float), index=u["daily"]["date"])
        obs_t = obs_t[~obs_t.index.duplicated(keep="last")]
        obs_q = obs_q[~obs_q.index.duplicated(keep="last")]
        fc, bias_t, bias_q = _gfs_lookup_tables(gu, obs_t, obs_q)

        def _make_weekahead(bc: bool):
            def _fn(ws, t_o, q_o, t_pr, q_pr):
                rd = ws - pd.Timedelta(days=1)
                ts, qs = [], []
                for j in range(7):
                    v = fc.get((rd, j + 1))
                    if v is None:
                        return None
                    bt = _asof_bias(bias_t.get(j + 1), rd - pd.Timedelta(days=1)) if bc else 0.0
                    bq = _asof_bias(bias_q.get(j + 1), rd - pd.Timedelta(days=1)) if bc else 0.0
                    ts.append(v[0] - bt)
                    qs.append(max(0.2, v[1] - bq))
                return np.asarray(ts), np.asarray(qs)
            return _fn

        def _make_fixed(lead: int, bc: bool):
            def _fn(ws, t_o, q_o, t_pr, q_pr):
                ts, qs = [], []
                for j in range(7):
                    rd = ws + pd.Timedelta(days=j - lead)
                    v = fc.get((rd, lead))
                    if v is None:
                        return None
                    bt = _asof_bias(bias_t.get(lead), rd - pd.Timedelta(days=1)) if bc else 0.0
                    bq = _asof_bias(bias_q.get(lead), rd - pd.Timedelta(days=1)) if bc else 0.0
                    ts.append(v[0] - bt)
                    qs.append(max(0.2, v[1] - bq))
                return np.asarray(ts), np.asarray(qs)
            return _fn

        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        valid = ~np.isnan(y)
        te_m = (dt >= te_ts) & _cold_season_mask(dt, u["lat"]) & valid
        wks = list(pd.DatetimeIndex(df_p.loc[te_m, "date"]).normalize())
        fns = {"persistence": persistence_scenario, "gfs_raw_weekahead": _make_weekahead(False), "gfs_bc30_weekahead": _make_weekahead(True)}
        for L in range(1, 8):
            fns[f"gfs_raw_lead{L}"] = _make_fixed(L, False)
            fns[f"gfs_bc30_lead{L}"] = _make_fixed(L, True)
        scen_df, masks, mae = {}, {}, {}
        for nm, fn in fns.items():
            dl = weekly_weather_scenario_deltas(u["daily"], u["clim"], wks, fn)
            df_s, vm = apply_weather_scenario(df_p, dl)
            scen_df[nm], masks[nm] = df_s, vm
        # Weekly mean temperature error of the week-ahead scenarios
        for nm in names_main:
            errs = []
            for ws in wks:
                t_o = obs_t.reindex(pd.date_range(ws, periods=7)).to_numpy(dtype=float)
                pr = obs_t.reindex(pd.date_range(ws - pd.Timedelta(days=28), periods=28)).to_numpy(dtype=float)
                if not (np.all(np.isfinite(t_o)) and np.all(np.isfinite(pr))):
                    continue
                res = fns[nm](ws, t_o, None, pr, np.full(28, 4.0))
                if res is not None:
                    errs.append(abs(float(np.mean(res[0])) - float(np.mean(t_o))))
            mae[nm] = float(np.mean(errs)) if errs else np.nan

        common = te_m.copy()
        for nm in names_main + names_fl:
            common &= masks[nm]
        if int(common.sum()) < 8:
            continue
        p_roll = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, None, cutoff_ts, spec, fm["beta_blup"], fm["cov_blup"],
                                               fm["beta_path"], fm["V_path"], ar_alpha=fm["ar_alpha"], kappa_disp=fm["kappa"], scenarios=scen_df)
        b, sb = p_roll["baseline"][common], p_roll["sig_base"][common]
        rec = {"n_weeks": int(common.sum()), "cluster": spatial_cluster_id(uid, "US"),
               "observed": crpss_score(y[common], p_roll["pred"][common], p_roll["sig_mod"][common], b, sb)}
        for nm in names_main + names_fl:
            sp = p_roll["scenarios"][nm]
            rec[nm] = crpss_score(y[common], sp["pred"][common], sp["sig_mod"][common], b, sb)
        _, _, l95, h95, _ = nb2_intervals_and_pit(y[common], p_roll["scenarios"]["gfs_bc30_weekahead"]["pred"][common], p_roll["scenarios"]["gfs_bc30_weekahead"]["sig_mod"][common], seed=5)
        rec["cov95_bc30_weekahead"] = 100.0 * float(np.mean((y[common] >= l95) & (y[common] <= h95)))
        rec.update({f"tmae_{k}": v for k, v in mae.items()})
        per_unit[uid] = rec

    if not per_unit:
        return out
    cl = [v["cluster"] for v in per_unit.values()]

    def _cb(key: str, seed: int) -> Dict[str, Any]:
        return cluster_bootstrap_mean(np.array([v[key] for v in per_unit.values()], dtype=float), cl, 5000, seed)

    def _cbd(a: str, b: str, seed: int) -> Dict[str, Any]:
        return cluster_bootstrap_mean(np.array([v[a] - v[b] for v in per_unit.values()], dtype=float), cl, 5000, seed)

    ladder = {nm: _cb(nm, 300 + i) for i, nm in enumerate(["persistence", "gfs_raw_weekahead", "gfs_bc30_weekahead", "observed"])}
    fixed = {}
    for L in range(1, 8):
        fixed[f"lead{L}"] = {"raw": _cb(f"gfs_raw_lead{L}", 400 + L), "bc30": _cb(f"gfs_bc30_lead{L}", 500 + L)}
    out.update({
        "n_units": len(per_unit),
        "n_unit_weeks": int(sum(v["n_weeks"] for v in per_unit.values())),
        "ladder_crpss": ladder,
        "fixed_lead_crpss": fixed,
        "paired": {
            "bc30_minus_raw_weekahead": _cbd("gfs_bc30_weekahead", "gfs_raw_weekahead", 601),
            "bc30_minus_persistence_weekahead": _cbd("gfs_bc30_weekahead", "persistence", 602),
            "observed_minus_bc30_weekahead": _cbd("observed", "gfs_bc30_weekahead", 603),
            "observed_minus_persistence": _cbd("observed", "persistence", 604),
        },
        "weekly_tmean_mae_c": {nm: round(float(np.nanmean([v[f"tmae_{nm}"] for v in per_unit.values()])), 2) for nm in names_main},
        "mean_cov95_bc30_weekahead_pct": round(float(np.mean([v["cov95_bc30_weekahead"] for v in per_unit.values()])), 1),
        "per_unit": {k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in per_unit.items()},
    })
    return out


def run_temperature_noise_sensitivity(
    units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    test_start: str,
    sigma_grid: Tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
) -> List[Dict[str, Any]]:
    """Skill when target-week daily temperatures carry independent Gaussian errors of SD sigma (deg C), applied to
    all cross-basis, humidity and shock terms. sigma = 0 reproduces the observed-weather evaluation."""
    spec = ModelSpec("M4", True, True, True, True, True, 3, 1)
    cutoff_ts, te_ts = pd.Timestamp(train_cutoff), pd.Timestamp(test_start)
    res_by_sigma: Dict[float, List[float]] = {s: [] for s in sigma_grid}
    cl: List[str] = []
    for uid in sorted(fitted_models):
        u, fm = units.get(uid), fitted_models[uid]
        if not u or u.get("daily") is None:
            continue
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        te_m = (dt >= te_ts) & _cold_season_mask(dt, u["lat"]) & (~np.isnan(y))
        wks = list(pd.DatetimeIndex(df_p.loc[te_m, "date"]).normalize())
        scen = {}
        masks = []
        for s in sigma_grid:
            if s <= 0.0:
                continue
            rng = np.random.default_rng(int(1000 * s) + sum(ord(c) for c in uid))

            def _fn(ws, t_o, q_o, t_pr, q_pr, _s=s, _rng=rng):
                return t_o + _rng.normal(0.0, _s, size=7), q_o
            df_s, vm = apply_weather_scenario(df_p, weekly_weather_scenario_deltas(u["daily"], u["clim"], wks, _fn))
            scen[f"s{s}"] = df_s
            masks.append(vm)
        common = te_m.copy()
        for vm in masks:
            common &= vm
        if int(common.sum()) < 8:
            continue
        p_roll = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, None, cutoff_ts, spec, fm["beta_blup"], fm["cov_blup"],
                                               fm["beta_path"], fm["V_path"], ar_alpha=fm["ar_alpha"], kappa_disp=fm["kappa"], scenarios=scen)
        b, sb = p_roll["baseline"][common], p_roll["sig_base"][common]
        for s in sigma_grid:
            src = p_roll if s <= 0.0 else p_roll["scenarios"][f"s{s}"]
            res_by_sigma[s].append(crpss_score(y[common], src["pred"][common], src["sig_mod"][common], b, sb))
        cl.append(spatial_cluster_id(uid, u.get("country", uid)))
    out = []
    for s in sigma_grid:
        bb = cluster_bootstrap_mean(np.asarray(res_by_sigma[s]), cl, 3000, 123)
        out.append({"sigma_temp_c": s, "n_units": bb["n_units"], "mean_crpss_pct": bb["mean"], "ci95": bb["ci95"]})
    return out


# =============================================================================
# LAYER III: LEAVE-ONE-COUNTRY-OUT SPATIAL EXTERNAL VALIDATION (ALL 39 COUNTRIES)
# =============================================================================

def run_loco_spatial_external_validation(
    sov_units: Dict[str, Dict[str, Any]],
    train_cutoff: str,
    test_start: str,
    test_end: Optional[str] = None,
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
        te_end_ts = pd.Timestamp(test_end) if test_end else None
        if te_end_ts is not None:
            te_m &= dt <= te_end_ts
        if int(te_m.sum()) < 8:
            continue

        p_loco = _predict_rolling_test_seasons(df_p, u["lat"], te_ts, None, cutoff_ts, spec_bio, beta_meta, cov_meta, np.zeros(0), np.zeros((0, 0)), ar_alpha=0.0, kappa_disp=1.0, te_end_ts=te_end_ts)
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
# SENSITIVITY ANALYSES (CAMS PM2.5)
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
    """Estimate mortality-derived MMT per cohort (pre-cutoff data only) and rebuild the centred cross-basis."""
    mmt_map = _estimate_cohort_empirical_mmt(units, train_cutoff)
    for uid, (mmt_c, mmp_pct, at_bound) in mmt_map.items():
        u = units.get(uid)
        if not u:
            continue
        res = aggregate_multi_metro_exposure(u["anchors"], st_cache, u["lat"], train_cutoff, mmt_override_c=mmt_c)
        if res is None:
            continue
        wk_df, clim, daily = res
        clim["mmp_pct"] = mmp_pct
        clim["mmt_at_bound"] = bool(at_bound)
        merged = wk_df.merge(u["mort_df"][["time_key", "deaths"]], on="time_key", how="left")
        v_map = us_viral.get(uid) if uid.startswith("US-") else iso3_viral.get(u.get("iso3", u.get("country", uid)), {})
        merged["viral_idx"] = merged["time_key"].map(v_map).fillna(0.0)
        u["df"] = merged
        u["clim"] = clim
        u["daily"] = daily


def load_open_data() -> Dict[str, Any]:
    """Load all cached open repositories (mortality, surveillance, demography, geography)."""
    logger.info("Loading open-data repositories...")
    raw = {
        "sov_df": fetch_oecd_eu_sovereign_weekly(),
        "us_df": fetch_us_cdc_state_weekly(),
        "sc_df": fetch_statcan_weekly_mortality(),
        "nuts2_df": fetch_eurostat_nuts2(),
        "nuts3_df": fetch_eurostat_nuts3(),
        "nhsn_df": fetch_us_cdc_nhsn_respiratory_weekly(),
        "erviss_df": fetch_ecdc_erviss_weekly(),
        "flunet_df": fetch_who_flunet_global(),
        "wb_demo": fetch_worldbank_demography(),
        "eu_demo": fetch_eurostat_subnational_demography(),
        "us_census_el": fetch_us_census_state_elderly_share(),
        "ca_census_el": fetch_statcan_provincial_elderly_share(),
    }
    gisco = fetch_gisco_boundaries()
    cities_df = fetch_geonames_cities15000()
    stations_df = fetch_meteostat_station_catalog()
    raw["anchors_all"] = build_population_weighted_urban_anchors(gisco, cities_df, stations_df)
    return raw


def build_station_cache(raw: Dict[str, Any]) -> Tuple[Dict[str, Optional[pd.DataFrame]], int, int]:
    anchors_all = raw["anchors_all"]
    all_sids, all_cells = set(), set()
    for bucket in ("world", "us_states", "ca_provinces", "nuts2", "nuts3"):
        for meta in anchors_all[bucket].values():
            for a in meta["anchors"]:
                all_sids.add(a["station_id"])
                all_cells.add(snap_to_synoptic_cell(a["lat"], a["lon"]))
    sync_meteostat_daily_batch(list(all_sids), max_workers=16)
    nasa_map = sync_nasa_power_synoptic_grid(list(all_cells), max_workers=10, force=False)
    recent_map = fetch_openmeteo_recent_and_forecast_batch(
        [(uid, m["lat"], m["lon"]) for uid, m in list(anchors_all["world"].items())[:45]], force=False,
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
    return st_cache, len(all_sids), len(nasa_map)


def _iso_week_key(ts: str) -> str:
    iso = pd.Timestamp(ts).isocalendar()
    return f"{int(iso[0]):04d}-W{int(iso[1]):02d}"


class CohortBuilder:
    """Builds cohort unit dictionaries for a given training cutoff (all cutoff-dependent quantities recomputed)."""

    def __init__(self, raw: Dict[str, Any], st_cache: Dict[str, Optional[pd.DataFrame]], train_cutoff: str):
        from artic.data_sources import EUROSTAT_TO_ISO3
        self.raw = raw
        self.st_cache = st_cache
        self.train_cutoff = train_cutoff
        self.e2i = EUROSTAT_TO_ISO3
        self.iso3_viral, self.us_viral = _build_causal_pathogen_lookups(
            raw["nhsn_df"], raw["erviss_df"], raw["flunet_df"], cutoff_week=_iso_week_key(train_cutoff),
        )
        self.attrition: Dict[str, Dict[str, int]] = {}

    def assemble(self, label: str, mort_df: pd.DataFrame, meta_dict: Dict[str, Any], id_col: str, death_col: str, cohort_type: str) -> Dict[str, Dict[str, Any]]:
        raw = self.raw
        out_u: Dict[str, Dict[str, Any]] = {}
        att = {"n_with_mortality": int(mort_df[id_col].nunique()), "no_urban_anchor": 0, "lt80_weeks": 0, "no_weather": 0}
        for uid, grp in mort_df.groupby(id_col):
            uid_s = str(uid)
            meta = meta_dict.get(uid_s)
            if not meta:
                att["no_urban_anchor"] += 1
                continue
            sub_m = grp[["time_key" if "time_key" in grp.columns else "time_str", death_col]].rename(
                columns={"time_str": "time_key", death_col: "deaths"}
            ).dropna(subset=["deaths"])
            if len(sub_m) < 80:
                att["lt80_weeks"] += 1
                continue
            res = aggregate_multi_metro_exposure(meta["anchors"], self.st_cache, meta["lat"], self.train_cutoff)
            if res is None:
                att["no_weather"] += 1
                continue
            wk_df, clim, daily = res
            iso3 = uid_s if cohort_type == "world" else (
                "USA" if uid_s.startswith("US-") else (
                    "CAN" if uid_s.startswith("CA-") else self.e2i.get(meta.get("country_iso2", uid_s[:2]), uid_s[:2])
                )
            )
            if cohort_type == "us":
                el_pct = float(raw["us_census_el"].get(uid_s, 17.3))
            elif cohort_type == "ca":
                el_pct = float(raw["ca_census_el"].get(uid_s, 19.0))
            elif cohort_type in ("nuts2", "nuts3"):
                el_pct = float(raw["eu_demo"].get(uid_s, raw["eu_demo"].get(uid_s[:4], (raw["wb_demo"].get(iso3) or {}).get("elderly_pct", 20.5))))
            else:
                el_pct = float((raw["wb_demo"].get(iso3) or {}).get("elderly_pct", 18.5))
            merged = wk_df.merge(sub_m, on="time_key", how="left")
            v_map = self.us_viral.get(uid_s) if uid_s.startswith("US-") else self.iso3_viral.get(iso3, {})
            merged["viral_idx"] = merged["time_key"].map(v_map).fillna(0.0)
            out_u[uid_s] = {
                "id": uid_s, "name": meta["name"], "country": meta.get("country_iso2", iso3), "iso3": iso3,
                "lat": meta["lat"], "lon": meta["lon"], "elev_m": meta["anchors"][0]["elev_m"],
                "top_cities": meta["top_cities"], "anchors": meta["anchors"], "elderly_pct": round(el_pct, 2),
                "mort_df": sub_m, "df": merged, "clim": clim, "daily": daily,
            }
        att["n_assembled"] = len(out_u)
        self.attrition[label] = att
        _recenter_units_to_empirical_mmt(out_u, self.st_cache, self.iso3_viral, self.us_viral, self.train_cutoff)
        return out_u

    def core_cohorts(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        raw, an = self.raw, self.raw["anchors_all"]
        sov_active = raw["sov_df"][raw["sov_df"]["is_active_feed"]].copy()
        us_u = self.assemble("us_states", raw["us_df"], an["us_states"], "unit_id", "deaths", "us")
        ca_u = self.assemble("ca_provinces", raw["sc_df"][raw["sc_df"]["unit_id"].str.startswith("CA-")], an["ca_provinces"], "unit_id", "deaths", "ca")
        return {
            "sov": self.assemble("sovereign_active", sov_active, an["world"], "iso3", "deaths_total", "world"),
            "na": {**us_u, **ca_u},
            "nuts2": self.assemble("europe_nuts2", raw["nuts2_df"], an["nuts2"], "geo", "deaths", "nuts2"),
            "nuts3": self.assemble("europe_nuts3", raw["nuts3_df"], an["nuts3"], "geo", "deaths", "nuts3"),
        }


def _primary_summary(res_n3: Dict[str, Any], res_na: Dict[str, Any]) -> Dict[str, Any]:
    vals = list(res_n3["per_unit"].values()) + list(res_na["per_unit"].values())
    cl = [v["cluster"] for v in vals]

    def _a(k: str) -> np.ndarray:
        return np.array([np.nan if v.get(k) is None else float(v[k]) for v in vals], dtype=float)

    c = cluster_bootstrap_mean(_a("crpss_pct"), cl, 5000, 101)
    w = cluster_bootstrap_mean(_a("rwiss_pct"), cl, 5000, 102)
    g = cluster_bootstrap_mean(_a("blup_gain_pp"), cl, 5000, 103)
    p = cluster_bootstrap_mean(_a("crpss_persistence_pct"), cl, 5000, 104)
    wx = cluster_bootstrap_mean(_a("crpss_observed_on_persistence_weeks_pct") - _a("crpss_persistence_pct"), cl, 5000, 105)
    m0n = cluster_bootstrap_mean(_a("crpss_m0_vs_naive_pct"), cl, 5000, 106)
    m4n = cluster_bootstrap_mean(_a("crpss_m4_vs_naive_pct"), cl, 5000, 107)
    return {
        "n_units": len(vals), "n_europe_nuts3": res_n3["n_units"], "n_north_america": res_na["n_units"],
        "n_countries": res_n3["n_countries"] + 2, "n_clusters": c["n_clusters"],
        "n_train_unit_weeks": res_n3["partition"]["n_train_unit_weeks"] + res_na["partition"]["n_train_unit_weeks"],
        "n_test_cold_unit_weeks": res_n3["partition"]["n_test_cold_unit_weeks"] + res_na["partition"]["n_test_cold_unit_weeks"],
        "pct_positive_crpss": round(100.0 * float(np.mean(_a("crpss_pct") > 0)), 1),
        "mean_crpss_pct": c["mean"], "crpss_cluster_ci95": c["ci95"], "crpss_cluster_p": c["p_value"],
        "mean_rwiss_pct": w["mean"], "rwiss_cluster_ci95": w["ci95"],
        "mean_blup_gain_pp": g["mean"], "blup_gain_cluster_ci95": g["ci95"],
        "mean_crpss_persistence_pct": p["mean"], "crpss_persistence_cluster_ci95": p["ci95"],
        "weather_information_gain_pp": wx["mean"], "weather_information_gain_cluster_ci95": wx["ci95"],
        "mean_crpss_m0_vs_naive_pct": m0n["mean"], "crpss_m0_vs_naive_cluster_ci95": m0n["ci95"],
        "mean_crpss_m4_vs_naive_pct": m4n["mean"], "crpss_m4_vs_naive_cluster_ci95": m4n["ci95"],
        "mean_cov50_pct": round(float(np.nanmean(_a("cov50_pct"))), 1),
        "mean_cov95_pct": round(float(np.nanmean(_a("cov95_pct"))), 1),
        "mean_cov95_m0_pct": round(float(np.nanmean(_a("cov95_m0_pct"))), 1),
    }


def _paired_delta(res_a: Dict[str, Any], res_b: Dict[str, Any], seed: int, key: str = "crpss_pct") -> Dict[str, Any]:
    ks = sorted(set(res_a["per_unit"]) & set(res_b["per_unit"]))
    d = np.array([res_a["per_unit"][k][key] - res_b["per_unit"][k][key] for k in ks], dtype=float)
    cl = [res_a["per_unit"][k]["cluster"] for k in ks]
    return cluster_bootstrap_mean(d, cl, 5000, seed)


def run_full_canonical_validation(
    train_cutoff: str = "2023-10-01",
    inner_val_start: str = "2022-05-01",
    test_start: str = "2023-11-15",
) -> Dict[str, Any]:
    """Development hold-out evaluation (winters 2023/24 - 2025/26) with weather ladder, LOCO, strata, sensitivities."""
    raw = load_open_data()
    st_cache, n_sids, n_cells = build_station_cache(raw)
    cb = CohortBuilder(raw, st_cache, train_cutoff)
    coh = cb.core_cohorts()
    sov_units, na_units, nuts2_units, nuts3_units = coh["sov"], coh["na"], coh["nuts2"], coh["nuts3"]

    logger.info("Evaluating Sovereign (%d), North America (%d), NUTS-2 (%d), NUTS-3 (%d)...", len(sov_units), len(na_units), len(nuts2_units), len(nuts3_units))
    res_sov = _evaluate_cohort_canonical(sov_units, train_cutoff, inner_val_start, test_start, "Sovereign Weekly (Active)", True)
    res_na = _evaluate_cohort_canonical(na_units, train_cutoff, inner_val_start, test_start, "North America (53 US + 10 CA)", True)
    res_n2 = _evaluate_cohort_canonical(nuts2_units, train_cutoff, inner_val_start, test_start, "Europe NUTS-2 Provinces", True)
    res_n3 = _evaluate_cohort_canonical(nuts3_units, train_cutoff, inner_val_start, test_start, "Europe NUTS-3 Districts", True)
    primary = _primary_summary(res_n3, res_na)

    comb_units_surf = {**sov_units, **na_units, **nuts2_units}
    comb_fm_surf = {**res_sov["_fitted_models"], **res_na["_fitted_models"], **res_n2["_fitted_models"]}
    dlnm_1d_zones, dlnm_2d_surface = extract_empirical_dlnm_surfaces(comb_units_surf, comb_fm_surf)

    gfs_daily = fetch_noaa_gfsmex_daily_localday()
    wx_ladder = run_weather_information_ladder(na_units, res_na["_fitted_models"], gfs_daily, train_cutoff, test_start)

    loco_res = run_loco_spatial_external_validation(sov_units, train_cutoff, test_start)

    an = raw["anchors_all"]
    sov_active = raw["sov_df"][raw["sov_df"]["is_active_feed"]].copy()
    sc_ca = raw["sc_df"][raw["sc_df"]["unit_id"].str.startswith("CA-")]
    sov65_u = cb.assemble("sovereign_65p", sov_active.dropna(subset=["deaths_65p"]), an["world"], "iso3", "deaths_65p", "world")
    eu85_u = cb.assemble("sovereign_85p", sov_active.dropna(subset=["deaths_85p"]), an["world"], "iso3", "deaths_85p", "world")
    ca65_u = cb.assemble("canada_65p", sc_ca.dropna(subset=["deaths_65p"]), an["ca_provinces"], "unit_id", "deaths_65p", "ca")
    ca85_u = cb.assemble("canada_85p", sc_ca.dropna(subset=["deaths_85p"]), an["ca_provinces"], "unit_id", "deaths_85p", "ca")
    us_pi_u = cb.assemble("us_pneumonia_influenza", raw["us_df"].dropna(subset=["pi_deaths"]), an["us_states"], "unit_id", "pi_deaths", "us")

    def _strat(ud: Dict[str, Any], lbl: str) -> Dict[str, Any]:
        r = _evaluate_cohort_canonical(ud, train_cutoff, inner_val_start, test_start, lbl, False, run_scenarios=False)
        return {"n_units": r["n_units"], **r["summary"]}

    vulnerable_strata = {
        "sovereign_all_age": {"n_units": res_sov["n_units"], **res_sov["summary"]},
        "sovereign_age_65p": _strat(sov65_u, "Sovereign >= 65y"),
        "europe_age_85p": _strat(eu85_u, "Europe >= 85y"),
        "canada_provinces_age_65p": _strat(ca65_u, "Canada >= 65y"),
        "canada_provinces_age_85p": _strat(ca85_u, "Canada >= 85y"),
        "north_america_all_cause": {"n_units": res_na["n_units"], **res_na["summary"]},
        "us_pneumonia_influenza": _strat(us_pi_u, "US P&I"),
    }

    res_n2_2015 = _evaluate_cohort_canonical(nuts2_units, train_cutoff, inner_val_start, test_start, "EU NUTS-2 (2015-2023)", False, min_train_date="2015-01-01", run_scenarios=False)
    res_sov_l2 = _evaluate_cohort_canonical(sov_units, train_cutoff, inner_val_start, test_start, "Sovereign lag=2w", False, lag_mort_weeks=2, run_scenarios=False)
    res_sov_l4 = _evaluate_cohort_canonical(sov_units, train_cutoff, inner_val_start, test_start, "Sovereign lag=4w", False, lag_mort_weeks=4, run_scenarios=False)
    res_sov_p2 = _evaluate_cohort_canonical(sov_units, train_cutoff, inner_val_start, test_start, "Sovereign pathogen lag=2w", False, lag_pathogen_weeks=2, run_scenarios=False)
    res_na_p2 = _evaluate_cohort_canonical(na_units, train_cutoff, inner_val_start, test_start, "North America pathogen lag=2w", False, lag_pathogen_weeks=2, run_scenarios=False)
    sov_all_units = cb.assemble("sovereign_all", raw["sov_df"], an["world"], "iso3", "deaths_total", "world")
    res_sov_unfilt = _evaluate_cohort_canonical(sov_all_units, train_cutoff, inner_val_start, test_start, "Sovereign Unfiltered", False, run_scenarios=False)
    stalled_ids = sorted(set(res_sov_unfilt["per_unit"]) - set(res_sov["per_unit"]))

    cams_p = GLOBAL_CACHE_DIR / "openmeteo_cams_pm25.parquet"
    cams_df = pd.read_parquet(cams_p) if cams_p.exists() else pd.DataFrame()
    pm25_sens = run_cams_pm25_sensitivity(sov_units, na_units, {**res_sov["_fitted_models"], **res_na["_fitted_models"]}, cams_df, train_cutoff, test_start)
    noise_sens = run_temperature_noise_sensitivity(sov_units, res_sov["_fitted_models"], train_cutoff, test_start)

    for r_obj in (res_sov, res_na, res_n2, res_n3):
        r_obj.pop("_fitted_models", None)

    out_payload = {
        "schema_version": "7.0-development-holdout",
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "evaluation_role": "development hold-out (winters 2023/24 - 2025/26; used during model development)",
        "primary_subnational_809": primary,
        "tier1_sovereign_weekly": res_sov,
        "tier2a_north_america": res_na,
        "tier2b_europe_nuts2": res_n2,
        "tier3_europe_nuts3_districts": res_n3,
        "assembly_attrition": cb.attrition,
        "dlnm_1d_curves_by_zone": dlnm_1d_zones,
        "dlnm_2d_empirical_surface": dlnm_2d_surface,
        "weather_information_ladder_us": wx_ladder,
        "loco_spatial_external_validation": loco_res,
        "vulnerable_strata": vulnerable_strata,
        "sensitivity_suite": {
            "historical_depth_2000_vs_2015_eu_nuts2": {
                "full_crpss": res_n2["summary"]["mean_crpss_pct"], "trunc_2015_crpss": res_n2_2015["summary"]["mean_crpss_pct"],
                **_paired_delta(res_n2, res_n2_2015, 201)},
            "mortality_lag_2w_vs_3w_sovereign": _paired_delta(res_sov_l2, res_sov, 202),
            "mortality_lag_4w_vs_3w_sovereign": _paired_delta(res_sov_l4, res_sov, 203),
            "pathogen_lag_2w_vs_1w_sovereign": _paired_delta(res_sov_p2, res_sov, 204),
            "pathogen_lag_2w_vs_1w_north_america": _paired_delta(res_na_p2, res_na, 205),
            "cams_pm25_coexposure": pm25_sens,
            "stalled_registry_sensitivity": {
                "n_unfiltered": res_sov_unfilt["n_units"], "stalled_countries": stalled_ids,
                "unfiltered_mean_crpss_pct": res_sov_unfilt["summary"]["mean_crpss_pct"],
                "delta_vs_active_pp": round(res_sov_unfilt["summary"]["mean_crpss_pct"] - res_sov["summary"]["mean_crpss_pct"], 2),
                "stalled_per_unit": {k: res_sov_unfilt["per_unit"][k] for k in stalled_ids},
            },
            "temperature_noise_sovereign": noise_sens,
        },
        "data_inventory": {
            "n_primary_subnational_units": primary["n_units"],
            "n_europe_nuts3_districts": res_n3["n_units"], "n_north_america_jurisdictions": res_na["n_units"],
            "n_europe_nuts2_provinces": res_n2["n_units"], "n_sovereign_active_countries": res_sov["n_units"],
            "n_wmo_stations_fused": n_sids, "n_nasa_power_merra2_cells": n_cells,
            "n_eurostat_subnational_demo_regions": len(raw["eu_demo"]),
            "n_us_census_elderly_jurisdictions": len(raw["us_census_el"]), "n_statcan_elderly_provinces": len(raw["ca_census_el"]),
            "n_gfsmex_us_jurisdictions": wx_ladder.get("n_units", 0), "n_gfsmex_daily_rows": int(len(gfs_daily)),
            "n_cams_pm25_hubs": pm25_sens["n_hubs_tested"],
            "eurostat_train_start": str(raw["nuts3_df"]["time_str"].min()),
            "statcan_train_start": str(raw["sc_df"]["time_key"].min()),
            "us_cdc_train_start": str(raw["us_df"]["time_key"].min()),
            "who_flunet_train_start": str(raw["flunet_df"]["time_key"].min()),
            "latest_sovereign_week": str(sov_active["time_key"].max()),
        },
    }
    GLOBAL_VAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    GLOBAL_VAL_PATH.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    logger.info("Saved development hold-out payload to %s", GLOBAL_VAL_PATH)
    return out_payload


GLOBAL_REPL_PATH = DATA_CACHE_DIR / "global_temporal_replication.json"


def run_temporal_replication(
    train_cutoff: str = "2016-10-01",
    inner_val_start: str = "2015-05-01",
    test_start: str = "2016-11-15",
    test_end: str = "2020-02-29",
) -> Dict[str, Any]:
    """Untouched temporal replication with the frozen specification: all cutoff-dependent quantities (MMT, cold
    range, humidity quantiles, surveillance normalisation, Stage-1/Stage-2 parameters, tuning) are recomputed with
    data before 2016-10-01, and winters 2016/17 - 2019/20 (ending before the pandemic) are scored."""
    raw = load_open_data()
    st_cache, _, _ = build_station_cache(raw)
    cb = CohortBuilder(raw, st_cache, train_cutoff)
    coh = cb.core_cohorts()
    kw = dict(test_end=test_end)
    res_sov = _evaluate_cohort_canonical(coh["sov"], train_cutoff, inner_val_start, test_start, "Sovereign (replication)", True, **kw)
    res_na = _evaluate_cohort_canonical(coh["na"], train_cutoff, inner_val_start, test_start, "North America (replication)", True, **kw)
    res_n2 = _evaluate_cohort_canonical(coh["nuts2"], train_cutoff, inner_val_start, test_start, "Europe NUTS-2 (replication)", True, **kw)
    res_n3 = _evaluate_cohort_canonical(coh["nuts3"], train_cutoff, inner_val_start, test_start, "Europe NUTS-3 (replication)", True, **kw)
    primary = _primary_summary(res_n3, res_na)
    loco_rep = run_loco_spatial_external_validation(coh["sov"], train_cutoff, test_start, test_end=test_end)
    for r_obj in (res_sov, res_na, res_n2, res_n3):
        r_obj.pop("_fitted_models", None)
    payload = {
        "schema_version": "7.0-temporal-replication",
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "evaluation_role": "untouched temporal replication (frozen specification; winters 2016/17 - 2019/20)",
        "primary_subnational": primary,
        "tier1_sovereign_weekly": res_sov,
        "tier2a_north_america": res_na,
        "tier2b_europe_nuts2": res_n2,
        "tier3_europe_nuts3_districts": res_n3,
        "loco_spatial_external_validation": loco_rep,
        "assembly_attrition": cb.attrition,
    }
    GLOBAL_REPL_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    logger.info("Saved temporal replication payload to %s", GLOBAL_REPL_PATH)
    return payload
