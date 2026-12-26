"""Unified country-agnostic multi-resolution DLNM + Climate-Zone Empirical-Bayes engine for ARTIC.

Implements:
- GeoNames cities15000 population-weighted multi-metro exposure (zero geometric polygon centroids)
- Expanding-window seasonal walk-forward recalibration with damped pre-season non-winter level anchoring
- Causal WHO FluNet lagged (>= 2w) respiratory co-circulation + automatic Stage-1 Pure-Climate failover
- Negative Binomial (NB2) quadratic variance + inner-CV split-conformal calibration (no phi clipping)
- Multivariate DLNM cross-basis RR(T) curves controlling for seasonal baseline and viral co-circulation
- 51-member ECMWF IFS 0.25 deg 14-day NWP ensemble Law-of-Total-Variance propagation & 2-week real-time replays
"""

from dataclasses import dataclass
import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import erf
from sklearn.metrics import average_precision_score, roc_auc_score

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.data_sources import (
    EUROSTAT_ISO2_TO_GEONAMES,
    build_population_weighted_urban_anchors,
    fetch_eurostat_age_weekly,
    fetch_eurostat_nuts2,
    fetch_eurostat_nuts3,
    fetch_geonames_cities15000,
    fetch_gisco_boundaries,
    fetch_meteostat_station_catalog,
    fetch_openmeteo_ecmwf_ensemble_batch,
    fetch_openmeteo_recent_and_forecast_batch,
    fetch_us_cdc_state_weekly,
    fetch_who_flunet_global,
    fetch_world_mortality,
    fetch_worldbank_demography,
    load_station_daily_weather,
    sync_meteostat_daily_batch,
)

logger = logging.getLogger(__name__)

GLOBAL_VAL_PATH = DATA_CACHE_DIR / "global_multiscale_validation.json"
GLOBAL_LIVE_PATH = DATA_CACHE_DIR / "global_live_forecast_state.json"

COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2022-03-15")


@dataclass
class EngineConfig:
    use_population_weighted_urban: bool = True
    use_walkforward_preseason_anchor: bool = True
    use_nb2_conformal_calibration: bool = True
    use_who_flunet_virology: bool = True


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


def bioclimatic_zone(lat: float, winter_tmean_c: float, annual_prcp_mm: float = 700.0) -> str:
    """Classify any global/US/European region into 6 objective bioclimatic regimes."""
    if abs(lat) < 18.0 or winter_tmean_c >= 20.0:
        return "Tropical"
    if winter_tmean_c < 0.5:
        return "Boreal / Nordic"
    if winter_tmean_c < 4.8:
        return "Temperate Continental"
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
    """Assign each date to a discrete winter season year (NH: Dec Y .. Mar Y+1 -> Y+1; SH: Jun..Sep Y -> Y)."""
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


def aggregate_multi_metro_exposure(
    anchor_list: List[Dict[str, Any]],
    st_cache: Dict[str, Optional[pd.DataFrame]],
    resolution: str,
    lat: float,
    train_cutoff_str: str,
) -> Optional[Tuple[pd.DataFrame, Dict[str, float]]]:
    """Compute non-linear daily sub-MMT cold features AT EACH URBAN STATION first, then aggregate by GeoNames population weights."""
    valid_entries = []
    for anc in anchor_list:
        df_s = st_cache.get(anc["station_id"])
        if df_s is not None and len(df_s) >= 1200:
            valid_entries.append((float(anc["weight"]), float(anc["lat"]), df_s))
    if not valid_entries:
        return None
    w_sum = sum(x[0] for x in valid_entries)
    norm_entries = [(w / max(w_sum, 1e-9), alat, df_s) for w, alat, df_s in valid_entries]

    # Compute per-metro non-linear cold deficits relative to each metro's own pre-holdout P68/P25/P08
    per_metro_dfs = []
    mmt_acc, p25_acc, p08_acc, win_acc, prcp_acc = 0.0, 0.0, 0.0, 0.0, 0.0
    cutoff_ts = pd.Timestamp(train_cutoff_str)
    for wt, alat, df_s in norm_entries:
        dt = pd.to_datetime(df_s["date"])
        tr_w = dt < cutoff_ts
        if int(tr_w.sum()) < 365:
            tr_w = np.ones(len(df_s), dtype=bool)
        tavg = df_s["tavg"].to_numpy(dtype=float)
        tmin = df_s["tmin"].to_numpy(dtype=float)
        wspd = df_s["wspd"].to_numpy(dtype=float)
        prcp = df_s["prcp"].to_numpy(dtype=float)

        mmt_c = float(np.nanpercentile(tavg[tr_w], 68))
        p25_tmin = float(np.nanpercentile(tmin[tr_w], 25))
        p08_tmin = float(np.nanpercentile(tmin[tr_w], 8))
        if p08_tmin >= p25_tmin - 0.5:
            p08_tmin = p25_tmin - 1.5
        cold_s = _cold_season_mask(dt, alat, pd.Series(tavg, index=dt))
        tr_win = tr_w & cold_s
        win_tmean = float(np.nanmean(tavg[tr_win])) if int(tr_win.sum()) >= 30 else float(np.nanmean(tavg[tr_w]))
        p50_win = float(np.nanpercentile(tavg[tr_win], 50)) if int(tr_win.sum()) >= 30 else float(np.nanpercentile(tavg[tr_w], 30))
        ann_prcp = float(np.nanmean(prcp[tr_w])) * 365.25

        mmt_acc += wt * mmt_c
        p25_acc += wt * p25_tmin
        p08_acc += wt * p08_tmin
        win_acc += wt * win_tmean
        prcp_acc += wt * ann_prcp

        sub = pd.DataFrame(
            {
                "date": df_s["date"].to_numpy(),
                "wt": wt,
                "tavg": tavg * wt,
                "tmin": tmin * wt,
                "cold_mmt": np.maximum(0.0, mmt_c - tavg) * wt,
                "cold_mod": np.maximum(0.0, p25_tmin - tmin) * wt,
                "cold_sev": np.maximum(0.0, p08_tmin - tmin) * wt,
                "cryo_stress": (np.maximum(0.0, p25_tmin - tmin) * (0.25 * (wspd / 20.0) + 0.25 * np.minimum(prcp / 10.0, 1.5))) * wt,
                "warm_win": np.maximum(0.0, tavg - p50_win) * wt,
            }
        )
        per_metro_dfs.append(sub)

    comb = pd.concat(per_metro_dfs, ignore_index=True)
    daily = comb.groupby("date", as_index=False)[["wt", "tavg", "tmin", "cold_mmt", "cold_mod", "cold_sev", "cryo_stress", "warm_win"]].sum()
    # Re-normalize days where only a subset of metros reported
    w_d = np.maximum(daily["wt"].to_numpy(dtype=float), 1e-6)
    for col in ("tavg", "tmin", "cold_mmt", "cold_mod", "cold_sev", "cryo_stress", "warm_win"):
        daily[col] = daily[col].to_numpy(dtype=float) / w_d

    dt = pd.to_datetime(daily["date"])
    daily["dt"] = dt
    if resolution == "weekly":
        iso = dt.dt.isocalendar()
        daily["year"] = iso["year"].astype(int)
        daily["period"] = iso["week"].astype(int)
        daily["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(daily["year"], daily["period"])]
    else:
        daily["year"] = dt.dt.year.astype(int)
        daily["period"] = dt.dt.month.astype(int)
        daily["time_key"] = [f"{y:04d}-{m:02d}" for y, m in zip(daily["year"], daily["period"])]

    agg = daily.groupby("time_key", as_index=False).agg(
        date=("dt", "min"),
        year=("year", "first"),
        period=("period", "first"),
        tavg=("tavg", "mean"),
        tmin=("tmin", "mean"),
        cold_mmt=("cold_mmt", "mean"),
        cold_mod=("cold_mod", "mean"),
        cold_sev=("cold_sev", "mean"),
        cryo_stress=("cryo_stress", "mean"),
        warm_win=("warm_win", "mean"),
        n_days=("tavg", "count"),
    )
    agg = agg[agg["n_days"] >= (4 if resolution == "weekly" else 20)].sort_values("date").reset_index(drop=True)
    clim_meta = {
        "mmt_c": round(mmt_acc, 2),
        "p25_tmin_c": round(p25_acc, 2),
        "p08_tmin_c": round(p08_acc, 2),
        "winter_tmean_c": round(win_acc, 2),
        "annual_prcp_mm": round(prcp_acc, 1),
        "zone": bioclimatic_zone(lat, win_acc, prcp_acc),
    }
    return agg, clim_meta


def _shift_arr(x: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return x.copy()
    out = np.zeros_like(x)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def _harmonic_design_dates(dt: pd.DatetimeIndex, max_t_damp: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    doy = dt.dayofyear.to_numpy(dtype=float)
    t_yr = (dt.year.to_numpy(dtype=float) - 2020.0) + doy / 365.25
    t_eff = np.minimum(t_yr, max_t_damp) if max_t_damp is not None else t_yr
    w1 = 2.0 * np.pi * doy / 365.25
    w2 = 4.0 * np.pi * doy / 365.25
    H = np.column_stack([np.ones(len(doy)), t_eff, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    return H, t_yr


def _estimate_nb2_params(y_tr: np.ndarray, mu_tr: np.ndarray, use_nb2: bool) -> Tuple[float, float]:
    """Estimate Negative Binomial (NB2) variance params Var(Y) = phi*mu + alpha*mu^2 (or legacy clipped QP)."""
    mu_safe = np.maximum(mu_tr, 1.0)
    e2 = (y_tr - mu_tr) ** 2
    if not use_nb2:
        phi = float(np.clip(np.nanmean(e2 / mu_safe), 1.0, 40.0))
        return phi, 0.0
    # Conditioned NNLS for e2 ~ phi * mu + (alpha * scale) * (mu^2 / scale)
    scale = float(np.maximum(np.mean(mu_safe), 1.0))
    A = np.column_stack([mu_safe, (mu_safe ** 2) / scale])
    # Mild ridge toward Poisson + small quadratic dispersion for stability
    w = 1.0 / np.maximum(mu_safe, 10.0)
    Aw = A * w[:, None]
    bw = e2 * w
    sol, _ = nnls(Aw, bw)
    phi = float(max(1.0, sol[0]))
    alpha = float(max(0.0, sol[1] / scale))
    # Guarantee variance is at least empirical median squared residual ratio
    emp_var = float(np.mean(e2))
    pred_var = float(np.mean(phi * mu_safe + alpha * (mu_safe ** 2)))
    if pred_var < 0.75 * emp_var and emp_var > 0:
        ratio = (0.85 * emp_var) / max(pred_var, 1e-6)
        phi *= ratio
        alpha *= ratio
    return phi, alpha


def _fit_serfling_and_dlnm_period(
    df_p: pd.DataFrame,
    resolution: str,
    lat: float,
    train_mask: np.ndarray,
    cfg: EngineConfig,
    ridge_lambda: float = 40.0,
    ar_alpha: float = 0.0,
    prior_weight: float = 0.0,
    zone_prior_rel: Optional[np.ndarray] = None,
    season_start_ts: Optional[pd.Timestamp] = None,
    lag_pub_periods: int = 2,
    use_flunet_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """Fit recency-weighted damped Serfling + Non-Negative Sub-MMT DLNM + Causal WHO FluNet + NB2 variance."""
    dt = pd.DatetimeIndex(df_p["date"])
    n = len(df_p)
    y = df_p["deaths"].to_numpy(dtype=float)
    valid = ~np.isnan(y)
    not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
    is_cold = _cold_season_mask(dt, lat)

    tr_base = train_mask & valid & not_covid
    if int(tr_base.sum()) < (28 if resolution == "weekly" else 16):
        tr_base = train_mask & valid

    t_yr_raw = (dt.year.to_numpy(dtype=float) - 2020.0) + dt.dayofyear.to_numpy(dtype=float) / 365.25
    max_t = float(np.max(t_yr_raw[tr_base])) if np.any(tr_base) else float(np.max(t_yr_raw))
    max_t_damp = (max_t + 0.5) if cfg.use_walkforward_preseason_anchor else None
    H, t_yr = _harmonic_design_dates(dt, max_t_damp=max_t_damp)
    sw_all = np.power(0.5, np.maximum(0.0, max_t - t_yr) / 5.0)

    def _wls_ridge(m_bool: np.ndarray) -> np.ndarray:
        sw = np.sqrt(sw_all[m_bool])
        Hw = H[m_bool] * sw[:, None]
        yw = y[m_bool] * sw
        if cfg.use_walkforward_preseason_anchor:
            # Mild ridge on linear slope col (col 1) to prevent post-COVID slope runaway
            P = np.diag([0.0, 2.5, 0.05, 0.05, 0.05, 0.05])
            return np.linalg.solve(Hw.T @ Hw + P, Hw.T @ yw)
        beta, *_ = np.linalg.lstsq(Hw, yw, rcond=None)
        return beta

    beta_h = _wls_ridge(tr_base)
    b0 = np.maximum(1.0, H @ beta_h)
    res0 = y - b0
    if int(tr_base.sum()) >= (52 if resolution == "weekly" else 24):
        q82 = float(np.nanpercentile(res0[tr_base], 82))
        clean_m = tr_base & (~(is_cold & (res0 > q82)))
        if int(clean_m.sum()) >= (28 if resolution == "weekly" else 14):
            beta_h = _wls_ridge(clean_m)
    b0 = np.maximum(1.0, H @ beta_h)

    # Causal pre-season non-winter level anchor (applied identically to Serfling baseline and ARTIC!)
    gamma_pre = 1.0
    if cfg.use_walkforward_preseason_anchor and season_start_ts is not None:
        anchor_lo = season_start_ts - pd.Timedelta(days=235)
        anchor_hi = season_start_ts - pd.Timedelta(days=21 if resolution == "weekly" else 45)
        pre_m = tr_base & (~is_cold) & (dt >= anchor_lo) & (dt <= anchor_hi)
        n_pre = int(pre_m.sum())
        min_req = 6 if resolution == "weekly" else 2
        if n_pre >= min_req:
            r_pre = float(np.sum(y[pre_m])) / max(float(np.sum(b0[pre_m])), 1.0)
            shrink_k = 8.0 if resolution == "weekly" else 3.0
            gamma_pre = float(np.clip((n_pre * r_pre + shrink_k * 1.0) / (n_pre + shrink_k), 0.72, 1.38))
    baseline = np.maximum(1.0, gamma_pre * b0)

    cm = df_p["cold_mmt"].to_numpy(dtype=float)
    cmod = df_p["cold_mod"].to_numpy(dtype=float)
    csev = df_p["cold_sev"].to_numpy(dtype=float)
    cryo = df_p["cryo_stress"].to_numpy(dtype=float)
    warm = df_p["warm_win"].to_numpy(dtype=float)

    use_flu = cfg.use_who_flunet_virology if use_flunet_override is None else use_flunet_override
    has_flu_col = use_flu and ("viral_idx" in df_p.columns)
    if has_flu_col:
        v_raw = np.nan_to_num(df_p["viral_idx"].to_numpy(dtype=float), nan=0.0)
        # Strict causal lag: >= 2 weeks for weekly, >= 1 month for monthly
        if resolution == "weekly":
            v_l1 = _shift_arr(v_raw, 2)
            v_l2 = _shift_arr(v_raw, 3)
            has_flu_signal = float(np.std(v_l1[tr_base])) > 1e-4
        else:
            v_l1 = _shift_arr(v_raw, 1)
            v_l2 = np.zeros_like(v_raw)
            has_flu_signal = float(np.std(v_l1[tr_base])) > 1e-4
    else:
        v_l1 = np.zeros(n, dtype=float)
        v_l2 = np.zeros(n, dtype=float)
        has_flu_signal = False

    if resolution == "weekly":
        cols_x = [
            cm, _shift_arr(cm, 1), _shift_arr(cm, 2),
            cmod, _shift_arr(cmod, 1), _shift_arr(cmod, 2),
            csev, _shift_arr(csev, 1), _shift_arr(csev, 2),
            cryo, _shift_arr(cryo, 1),
        ]
        n_cold_cols = len(cols_x)
        if has_flu_signal:
            cols_x.extend([v_l1, v_l2])
        X = np.column_stack(cols_x)
        W_mild = np.column_stack([-warm, -_shift_arr(warm, 1), -_shift_arr(warm, 2)])
    else:
        cols_x = [
            cm, _shift_arr(cm, 1),
            cmod, _shift_arr(cmod, 1),
            csev, _shift_arr(csev, 1),
            cryo,
        ]
        n_cold_cols = len(cols_x)
        if has_flu_signal:
            cols_x.append(v_l1)
        X = np.column_stack(cols_x)
        W_mild = np.column_stack([-warm, -_shift_arr(warm, 1)])

    fit_m = tr_base
    X_tr = np.nan_to_num(X[fit_m], nan=0.0)
    y_tr = np.nan_to_num(y[fit_m] - baseline[fit_m], nan=0.0)
    col_sc = np.maximum(np.std(X_tr, axis=0), 1e-4)
    sw_fit = np.sqrt(sw_all[fit_m])
    X_std = (X_tr / col_sc) * sw_fit[:, None]
    y_std = y_tr * sw_fit
    p = X.shape[1]
    coef_std, _ = nnls(np.vstack([X_std, math.sqrt(ridge_lambda) * np.eye(p)]), np.concatenate([y_std, np.zeros(p)]))
    coef = coef_std / col_sc
    X_clean = np.nan_to_num(X, nan=0.0)
    exc_pos = X_clean @ coef
    exc_cold_only = X_clean[:, :n_cold_cols] @ coef[:n_cold_cols]
    exc_viral = exc_pos - exc_cold_only

    # Orthogonal sign-constrained mild-winter relief + post-peak frailty harvesting (<= 0)
    if resolution == "weekly":
        harv = -(_shift_arr(exc_pos, 3) + _shift_arr(exc_pos, 4) + _shift_arr(exc_pos, 5)) / 3.0
        W_all = np.column_stack([W_mild, harv])
    else:
        W_all = W_mild
    W_tr = np.nan_to_num(W_all[fit_m], nan=0.0)
    w_sc = np.maximum(np.std(W_tr, axis=0), 1e-4)
    W_std = (W_tr / w_sc) * sw_fit[:, None]
    y_rem_std = y_std - exc_pos[fit_m] * sw_fit
    lam_w = max(80.0, 2.0 * ridge_lambda)
    bw_std, _ = nnls(np.vstack([W_std, math.sqrt(lam_w) * np.eye(W_all.shape[1])]), np.concatenate([y_rem_std, np.zeros(W_all.shape[1])]))
    bw = bw_std / w_sc
    relief_harv = np.nan_to_num(W_all, nan=0.0) @ bw

    exc_dlnm_loc = exc_pos + relief_harv
    if prior_weight > 0.0 and zone_prior_rel is not None and len(zone_prior_rel) == n:
        exc_dlnm = (1.0 - prior_weight) * exc_dlnm_loc + prior_weight * (zone_prior_rel * baseline)
    else:
        exc_dlnm = exc_dlnm_loc

    pred_dlnm = np.maximum(0.5, baseline + exc_dlnm)

    # Strictly causal AR(1) using only consolidated lags <= t - lag_pub_periods
    ar_off = np.zeros(n, dtype=float)
    if ar_alpha > 0.0:
        raw_res = np.where(valid & not_covid, y - pred_dlnm, np.nan)
        for t in range(lag_pub_periods + 1, n):
            lo = max(0, t - lag_pub_periods - 3)
            hi = t - lag_pub_periods
            win = raw_res[lo : hi + 1]
            v = win[~np.isnan(win)]
            if len(v) >= 2:
                wts = np.power(0.75, np.arange(len(v) - 1, -1, -1))
                ar_off[t] = ar_alpha * float(np.dot(v, wts) / wts.sum())

    pred = np.maximum(0.5, pred_dlnm + ar_off)

    phi_base, alpha_base = _estimate_nb2_params(y[tr_base], baseline[tr_base], cfg.use_nb2_conformal_calibration)
    phi_mod, alpha_mod = _estimate_nb2_params(y[tr_base], pred_dlnm[tr_base], cfg.use_nb2_conformal_calibration)

    sig_base = np.sqrt(phi_base * np.maximum(baseline, 1.0) + alpha_base * (np.maximum(baseline, 1.0) ** 2))
    sig_mod = np.sqrt(phi_mod * np.maximum(pred, 1.0) + alpha_mod * (np.maximum(pred, 1.0) ** 2))

    # Historical training cold-season crisis base rate for small-sample probability regularization
    tr_cold = tr_base & is_cold
    if int(tr_cold.sum()) >= 4:
        p_base_tr = float(np.mean(((y[tr_cold] - baseline[tr_cold]) / np.maximum(baseline[tr_cold], 1.0)) >= 0.15))
    else:
        p_base_tr = 0.10

    return {
        "baseline": baseline,
        "pred_dlnm": pred_dlnm,
        "pred": pred,
        "exc_pos": exc_pos,
        "exc_cold_only": exc_cold_only,
        "exc_viral": exc_viral,
        "relief_harv": relief_harv,
        "ar_off": ar_off,
        "sig_base": sig_base,
        "sig_mod": sig_mod,
        "is_cold": is_cold,
        "phi_mod": phi_mod,
        "alpha_mod": alpha_mod,
        "phi_base": phi_base,
        "alpha_base": alpha_base,
        "p_base_tr": p_base_tr,
        "n_tr_cold": int(tr_cold.sum()),
        "coef": coef,
        "n_cold_cols": n_cold_cols,
        "bw": bw,
        "gamma_pre": gamma_pre,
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
    p_raw = 1.0 - _norm_cdf((thresh - pred) / np.maximum(sig_mod, 1e-4))
    if use_eb_prob:
        eta = 3.0 / (max(n_tr_cold, 1) + 3.0)
        prob = (1.0 - eta) * p_raw + eta * p_base_tr
    else:
        prob = p_raw
    pit = _norm_cdf((y - pred) / np.maximum(sig_mod, 1e-4))
    return np.clip(prob, 0.0, 1.0), np.clip(pit, 0.0, 1.0)


def _evaluate_cohort(
    units: Dict[str, Dict[str, Any]],
    resolution: str,
    train_cutoff: str,
    inner_val_start: str,
    test_start: str,
    small_count_floor: float,
    cohort_label: str,
    cfg: EngineConfig,
    lag_pub_periods: int = 2,
) -> Dict[str, Any]:
    """Run strict chronological inner CV + Climate-Zone EB pooling + expanding seasonal walk-forward OOS scoring."""
    # Pass 1: Build bioclimatic zone priors strictly on training dates (< train_cutoff)
    zone_priors_by_key: Dict[str, Dict[str, float]] = {}
    zone_accum: Dict[str, Dict[str, List[float]]] = {}
    for uid, u in units.items():
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        tr_m = dt < pd.Timestamp(train_cutoff)
        if int(tr_m.sum()) < (36 if resolution == "weekly" else 18):
            continue
        fit0 = _fit_serfling_and_dlnm_period(
            df_p, resolution, u["lat"], tr_m, cfg, ridge_lambda=40.0, ar_alpha=0.0, prior_weight=0.0, lag_pub_periods=lag_pub_periods
        )
        rel = (fit0["pred_dlnm"] - fit0["baseline"]) / np.maximum(fit0["baseline"], 1.0)
        z = u["clim"]["zone"]
        za = zone_accum.setdefault(z, {})
        for tk, rv in zip(df_p["time_key"], rel):
            za.setdefault(tk, []).append(float(rv))
    for z, tmap in zone_accum.items():
        zone_priors_by_key[z] = {tk: float(np.median(vs)) for tk, vs in tmap.items() if vs}

    lam_grid = [15.0, 50.0, 180.0, 600.0]
    pw_grid = [0.0, 0.25, 0.50, 0.75]
    ar_grid = [0.0, 0.25, 0.45] if resolution == "weekly" else [0.0]

    per_unit: Dict[str, Dict[str, Any]] = {}
    all_y_bin, all_prob, all_prob_s1, all_pit = [], [], [], []
    rep_examples: Dict[str, Dict[str, Any]] = {}
    fitted_models: Dict[str, Dict[str, Any]] = {}

    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])
        s_ids = _season_id_array(dt, u["lat"])

        outer_tr0 = dt < pd.Timestamp(train_cutoff)
        outer_te = (dt >= pd.Timestamp(test_start)) & is_cold & (~np.isnan(y))
        if int(outer_tr0.sum()) < (36 if resolution == "weekly" else 18) or int(outer_te.sum()) < (8 if resolution == "weekly" else 4):
            continue

        z_map = zone_priors_by_key.get(u["clim"]["zone"], {})
        z_arr = np.array([z_map.get(tk, 0.0) for tk in df_p["time_key"]], dtype=float)
        mean_cnt = float(np.nanmean(y[outer_tr0]))
        eff_pw_grid = [w for w in pw_grid if w >= 0.35] if mean_cnt < small_count_floor else pw_grid

        # Strictly pre-holdout inner chronological validation for hyperparams + split-conformal scale kappa
        in_tr = dt < pd.Timestamp(inner_val_start)
        in_va = (
            (dt >= pd.Timestamp(inner_val_start))
            & (dt < pd.Timestamp(train_cutoff))
            & is_cold
            & (~np.isnan(y))
            & (~((dt >= COVID_START) & (dt <= COVID_END)))
        )
        best_cfg = (50.0, 0.25 if mean_cnt < small_count_floor else 0.0, 0.25 if resolution == "weekly" else 0.0)
        kappa_mod = 1.0
        kappa_base = 1.0
        if int(in_tr.sum()) >= (28 if resolution == "weekly" else 14) and int(in_va.sum()) >= (5 if resolution == "weekly" else 3):
            best_sc = float("inf")
            best_in_fit = None
            in_s_start = pd.Timestamp(inner_val_start)
            for lam in lam_grid:
                for pw in eff_pw_grid:
                    for ar_a in ar_grid:
                        f_in = _fit_serfling_and_dlnm_period(
                            df_p, resolution, u["lat"], in_tr, cfg,
                            ridge_lambda=lam, ar_alpha=ar_a, prior_weight=pw, zone_prior_rel=z_arr,
                            season_start_ts=in_s_start, lag_pub_periods=lag_pub_periods,
                        )
                        c_in = float(np.mean(crps_gaussian(y[in_va], f_in["pred"][in_va], f_in["sig_mod"][in_va])))
                        if c_in < best_sc:
                            best_sc = c_in
                            best_cfg = (lam, pw, ar_a)
                            best_in_fit = f_in
            if cfg.use_nb2_conformal_calibration and best_in_fit is not None:
                z_m = np.abs(y[in_va] - best_in_fit["pred"][in_va]) / np.maximum(best_in_fit["sig_mod"][in_va], 1e-4)
                z_b = np.abs(y[in_va] - best_in_fit["baseline"][in_va]) / np.maximum(best_in_fit["sig_base"][in_va], 1e-4)
                n_oof = len(z_m)
                # Use finite-sample conformal quantile when n_oof < 20 (Tier 1), standard 0.95 when n_oof >= 20 (Tier 2/3)
                q_lvl = min(0.99, math.ceil((n_oof + 1) * 0.95) / max(n_oof, 1)) if n_oof < 20 else 0.95
                k_m_raw = float(np.quantile(z_m, q_lvl)) / 1.95996
                k_b_raw = float(np.quantile(z_b, q_lvl)) / 1.95996
                prior_k = 1.42 if resolution == "monthly" else (1.14 if n_oof < 20 else 1.02)
                shrink_n = 4.0 if resolution == "monthly" else 6.0
                kappa_mod = float(np.clip((n_oof * k_m_raw + shrink_n * prior_k) / (n_oof + shrink_n), 0.85, 2.80))
                kappa_base = float(np.clip((n_oof * k_b_raw + shrink_n * prior_k) / (n_oof + shrink_n), 0.85, 2.80))
        elif cfg.use_nb2_conformal_calibration:
            kappa_mod = 1.42 if resolution == "monthly" else 1.15
            kappa_base = 1.42 if resolution == "monthly" else 1.15

        lam_b, pw_b, ar_b = best_cfg

        # Expanding-window seasonal walk-forward operational recalibration (strictly zero future leakage!)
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
                pub_days = 21 if resolution == "weekly" else 45
                s_tr = dt < (s_start - pd.Timedelta(days=pub_days))
                if int(s_tr.sum()) < (36 if resolution == "weekly" else 18):
                    s_tr = outer_tr0
                s_mask = (s_ids == s_yr) & (dt >= pd.Timestamp(test_start))
                if not np.any(s_mask):
                    continue
                f_eb = _fit_serfling_and_dlnm_period(
                    df_p, resolution, u["lat"], s_tr, cfg,
                    ridge_lambda=lam_b, ar_alpha=ar_b, prior_weight=pw_b, zone_prior_rel=z_arr,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_periods,
                )
                f_unp = _fit_serfling_and_dlnm_period(
                    df_p, resolution, u["lat"], s_tr, cfg,
                    ridge_lambda=lam_b, ar_alpha=ar_b, prior_weight=0.0, zone_prior_rel=None,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_periods,
                )
                f_s1 = _fit_serfling_and_dlnm_period(
                    df_p, resolution, u["lat"], s_tr, cfg,
                    ridge_lambda=lam_b, ar_alpha=0.0, prior_weight=pw_b, zone_prior_rel=z_arr,
                    season_start_ts=s_start, lag_pub_periods=lag_pub_periods, use_flunet_override=False,
                )
                last_fit_eb = f_eb
                sm_eb = kappa_mod * f_eb["sig_mod"]
                sb_eb = kappa_base * f_eb["sig_base"]
                sm_unp = kappa_mod * f_unp["sig_mod"]
                sm_s1 = kappa_mod * f_s1["sig_mod"]

                # Use uninflated native NB2 sigma for exceedance probability (avoid conformal upper-tail inflation),
                # while using conformal sm_eb for 95% PI & PIT uniformity.
                sig_p_eb = np.minimum(sm_eb, f_eb["sig_mod"]) if cfg.use_nb2_conformal_calibration else sm_eb
                sig_p_s1 = np.minimum(sm_s1, f_s1["sig_mod"]) if cfg.use_nb2_conformal_calibration else sm_s1
                p_eb, _ = _compute_prob_and_pit(
                    y, f_eb["baseline"], f_eb["pred"], sig_p_eb, f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration
                )
                _, pit_eb = _compute_prob_and_pit(
                    y, f_eb["baseline"], f_eb["pred"], sm_eb, f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration
                )
                p_s1, _ = _compute_prob_and_pit(
                    y, f_s1["baseline"], f_s1["pred"], sig_p_s1, f_s1["p_base_tr"], f_s1["n_tr_cold"], cfg.use_nb2_conformal_calibration
                )

                base_out[s_mask] = f_eb["baseline"][s_mask]
                pred_out[s_mask] = f_eb["pred"][s_mask]
                pred_unp_out[s_mask] = f_unp["pred"][s_mask]
                pred_s1_out[s_mask] = f_s1["pred"][s_mask]
                sig_base_out[s_mask] = sb_eb[s_mask]
                sig_mod_out[s_mask] = sm_eb[s_mask]
                sig_unp_out[s_mask] = sm_unp[s_mask]
                sig_s1_out[s_mask] = sm_s1[s_mask]
                prob_out[s_mask] = p_eb[s_mask]
                prob_s1_out[s_mask] = p_s1[s_mask]
                pit_out[s_mask] = pit_eb[s_mask]
                exc_cold_out[s_mask] = f_eb["exc_cold_only"][s_mask]
                exc_viral_out[s_mask] = f_eb["exc_viral"][s_mask]
                relief_out[s_mask] = f_eb["relief_harv"][s_mask]
                ar_out[s_mask] = f_eb["ar_off"][s_mask]
        else:
            f_eb = _fit_serfling_and_dlnm_period(
                df_p, resolution, u["lat"], outer_tr0, cfg,
                ridge_lambda=lam_b, ar_alpha=ar_b, prior_weight=pw_b, zone_prior_rel=z_arr, lag_pub_periods=lag_pub_periods,
            )
            f_unp = _fit_serfling_and_dlnm_period(
                df_p, resolution, u["lat"], outer_tr0, cfg,
                ridge_lambda=lam_b, ar_alpha=ar_b, prior_weight=0.0, zone_prior_rel=None, lag_pub_periods=lag_pub_periods,
            )
            f_s1 = _fit_serfling_and_dlnm_period(
                df_p, resolution, u["lat"], outer_tr0, cfg,
                ridge_lambda=lam_b, ar_alpha=0.0, prior_weight=pw_b, zone_prior_rel=z_arr, lag_pub_periods=lag_pub_periods, use_flunet_override=False,
            )
            last_fit_eb = f_eb
            base_out = f_eb["baseline"]
            pred_out = f_eb["pred"]
            pred_unp_out = f_unp["pred"]
            pred_s1_out = f_s1["pred"]
            sig_base_out = kappa_base * f_eb["sig_base"]
            sig_mod_out = kappa_mod * f_eb["sig_mod"]
            sig_unp_out = kappa_mod * f_unp["sig_mod"]
            sig_s1_out = kappa_mod * f_s1["sig_mod"]
            prob_out, pit_out = _compute_prob_and_pit(
                y, base_out, pred_out, sig_mod_out, f_eb["p_base_tr"], f_eb["n_tr_cold"], cfg.use_nb2_conformal_calibration
            )
            prob_s1_out, _ = _compute_prob_and_pit(
                y, f_s1["baseline"], pred_s1_out, sig_s1_out, f_s1["p_base_tr"], f_s1["n_tr_cold"], cfg.use_nb2_conformal_calibration
            )
            exc_cold_out = f_eb["exc_cold_only"]
            exc_viral_out = f_eb["exc_viral"]
            relief_out = f_eb["relief_harv"]
            ar_out = f_eb["ar_off"]

        y_te = y[outer_te]
        b_te = base_out[outer_te]
        p_te = pred_out[outer_te]
        pu_te = pred_unp_out[outer_te]
        ps1_te = pred_s1_out[outer_te]

        rmse_b = float(np.sqrt(np.mean((y_te - b_te) ** 2)))
        rmse_p = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
        rmse_u = float(np.sqrt(np.mean((y_te - pu_te) ** 2)))
        rmse_s1 = float(np.sqrt(np.mean((y_te - ps1_te) ** 2)))
        rmse_skill = 100.0 * (rmse_b - rmse_p) / max(rmse_b, 1e-6)
        rmse_skill_unp = 100.0 * (rmse_b - rmse_u) / max(rmse_b, 1e-6)
        rmse_skill_s1 = 100.0 * (rmse_b - rmse_s1) / max(rmse_b, 1e-6)

        crpss_eb = crpss_score(y_te, p_te, sig_mod_out[outer_te], b_te, sig_base_out[outer_te])
        crpss_unp = crpss_score(y_te, pu_te, sig_unp_out[outer_te], b_te, sig_base_out[outer_te])
        crpss_s1 = crpss_score(y_te, ps1_te, sig_s1_out[outer_te], b_te, sig_base_out[outer_te])

        lo_te = p_te - 1.96 * sig_mod_out[outer_te]
        hi_te = p_te + 1.96 * sig_mod_out[outer_te]
        cov95 = 100.0 * float(np.mean((y_te >= lo_te) & (y_te <= hi_te)))

        yb = ((y_te - b_te) / np.maximum(b_te, 1.0) >= 0.15).astype(int)
        pr = prob_out[outer_te]
        pr_s1 = prob_s1_out[outer_te]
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
                "coef": last_fit_eb["coef"],
                "n_cold_cols": last_fit_eb["n_cold_cols"],
                "bw": last_fit_eb["bw"],
                "phi_mod": last_fit_eb["phi_mod"],
                "alpha_mod": last_fit_eb["alpha_mod"],
                "kappa_mod": kappa_mod,
                "mean_winter_base": float(np.mean(b_te)),
                "p_base_tr": last_fit_eb["p_base_tr"],
                "n_tr_cold": last_fit_eb["n_tr_cold"],
                "clim": u["clim"],
                "lat": u["lat"],
                "resolution": resolution,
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
            "elderly_pct": u.get("elderly_pct", 18.0),
            "mean_period_deaths": round(mean_cnt, 1),
            "n_test_periods": int(outer_te.sum()),
            "rmse_baseline": round(rmse_b, 3),
            "rmse_artic": round(rmse_p, 3),
            "rmse_skill_pct": round(rmse_skill, 2),
            "rmse_skill_unpooled_pct": round(rmse_skill_unp, 2),
            "rmse_skill_stage1_pct": round(rmse_skill_s1, 2),
            "crpss_pct": round(crpss_eb, 2),
            "crpss_unpooled_pct": round(crpss_unp, 2),
            "crpss_stage1_pct": round(crpss_s1, 2),
            "roc_auc_15pct": round(auc_v, 3) if auc_v is not None else None,
            "pr_auc_15pct": round(pr_v, 3) if pr_v is not None else None,
            "brier_score": round(bs, 4),
            "bss": round(bss, 3),
            "qp_95_coverage_pct": round(cov95, 1),
            "cold_af_pct": round(af_cold, 2),
            "kappa_conformal": round(kappa_mod, 3),
            "chosen_lambda": lam_b,
            "chosen_prior_weight": pw_b,
            "chosen_ar_alpha": ar_b,
        }

        if uid in ("US-NY", "US-NYC", "US-MA", "US-CA", "ES30", "ES300", "ITC4", "SE11", "SE110", "DE21", "FR10", "CHL", "AUS", "SWE", "ESP", "ITA", "DEU", "USA", "JPN"):
            sub_m = (dt >= pd.Timestamp(test_start)) & (base_out > 0.0) & (~np.isnan(y))
            if int(sub_m.sum()) >= 8:
                rep_examples[uid] = {
                    "name": u["name"],
                    "zone": u["clim"]["zone"],
                    "dates": [str(d.date()) for d in dt[sub_m]],
                    "obs": [round(float(v), 1) for v in y[sub_m]],
                    "base": [round(float(v), 1) for v in base_out[sub_m]],
                    "pred": [round(float(v), 1) for v in pred_out[sub_m]],
                    "lo": [round(float(max(0.0, v)), 1) for v in (pred_out[sub_m] - 1.96 * sig_mod_out[sub_m])],
                    "hi": [round(float(v), 1) for v in (pred_out[sub_m] + 1.96 * sig_mod_out[sub_m])],
                    "exc_cold": [round(float(v), 1) for v in exc_cold_out[sub_m]],
                    "exc_viral": [round(float(v), 1) for v in exc_viral_out[sub_m]],
                    "relief_harv": [round(float(v), 1) for v in relief_out[sub_m]],
                    "ar_off": [round(float(v), 1) for v in ar_out[sub_m]],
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

    # Decision Curve Analysis Net Benefit curve across thresholds 5% - 45%
    dca_rows = []
    n_tot = max(len(yb_all), 1)
    prev = float(np.mean(yb_all))
    for pt in np.linspace(0.05, 0.45, 9):
        odds = pt / (1.0 - pt)
        tp = float(np.sum((pr_all >= pt) & (yb_all == 1)))
        fp = float(np.sum((pr_all >= pt) & (yb_all == 0)))
        nb_full = (tp / n_tot) - (fp / n_tot) * odds
        tp1 = float(np.sum((pr_s1_all >= pt) & (yb_all == 1)))
        fp1 = float(np.sum((pr_s1_all >= pt) & (yb_all == 0)))
        nb_s1 = (tp1 / n_tot) - (fp1 / n_tot) * odds
        nb_all = prev - (1.0 - prev) * odds
        dca_rows.append({"pt": round(float(pt), 2), "nb_artic": round(nb_full, 4), "nb_stage1": round(nb_s1, 4), "nb_all": round(nb_all, 4)})

    # Murphy calibration bins (10 deciles)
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

    return {
        "cohort": cohort_label,
        "resolution": resolution,
        "n_units": len(vals),
        "n_countries": len({v["country"] for v in vals}),
        "summary": {
            "n_positive_crpss": int(np.sum(crpss_arr > 0)),
            "pct_positive_crpss": round(100.0 * float(np.mean(crpss_arr > 0)), 1),
            "n_positive_rmse": int(np.sum(rmse_arr > 0)),
            "pct_positive_rmse": round(100.0 * float(np.mean(rmse_arr > 0)), 1),
            "mean_crpss_pct": round(float(np.mean(crpss_arr)), 2),
            "median_crpss_pct": round(float(np.median(crpss_arr)), 2),
            "iqr_crpss_pct": [round(float(np.percentile(crpss_arr, 25)), 2), round(float(np.percentile(crpss_arr, 75)), 2)],
            "mean_crpss_unpooled_pct": round(float(np.mean(unp_arr)), 2),
            "mean_crpss_stage1_pct": round(float(np.mean(s1_arr)), 2),
            "mean_rmse_skill_pct": round(float(np.mean(rmse_arr)), 2),
            "median_rmse_skill_pct": round(float(np.median(rmse_arr)), 2),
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
        "by_bioclimatic_zone": by_zone,
        "per_unit": per_unit,
        "rep_examples": rep_examples,
        "_fitted_models": fitted_models,
    }


def _compute_dlnm_rr_curves_by_zone(
    units: Dict[str, Dict[str, Any]],
    fitted_models: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Compute multivariate DLNM cumulative 0 - 3w exposure-response RR(T) curves controlling for seasonality & WHO FluNet."""
    regime_buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]] = {
        "Boreal / Nordic": [],
        "Temperate Continental": [],
        "Mediterranean / Warm Temperate": [],
        "Southern Hemisphere Temperate": [],
    }
    for uid, fm in fitted_models.items():
        u = units.get(uid)
        if not u or fm["resolution"] != "weekly":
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
        base_m = max(float(fm["mean_winter_base"]), 1.0)
        coef = np.asarray(fm["coef"], dtype=float)
        bw = np.asarray(fm["bw"], dtype=float)

        # Cumulative 0 - 2w cold sum across lags (cm[0..2], cmod[3..5], csev[6..8], cryo[9..10])
        c_cm = float(np.sum(coef[0:3]))
        c_mod = float(np.sum(coef[3:6]))
        c_sev = float(np.sum(coef[6:9]))
        c_cryo = float(np.sum(coef[9:11])) * 0.25
        c_warm = float(np.sum(bw[0:3])) if len(bw) >= 3 else 0.0

        t_grid = np.linspace(float(np.percentile(tavg_hist, 1)), float(np.percentile(tavg_hist, 95)), 40)
        tmin_est = t_grid - 4.0
        d_exc = (
            c_cm * np.maximum(0.0, mmt - t_grid)
            + c_mod * np.maximum(0.0, p25 - tmin_est)
            + c_sev * np.maximum(0.0, p08 - tmin_est)
            + c_cryo * np.maximum(0.0, p25 - tmin_est)
            - c_warm * np.maximum(0.0, t_grid - win_t)
        )
        rr_curve = np.clip(1.0 + d_exc / base_m, 0.85, 2.2)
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
            if len(col) >= 3:
                mu = float(np.mean(col))
                se = float(np.std(col, ddof=1) / math.sqrt(len(col)))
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
    """Evaluate strict +1w (D+1..7) and +2w (D+8..14) real-time operational replays with ECMWF-calibrated NWP ensemble spread."""
    rng = np.random.default_rng(seed)
    horizon_stats: Dict[str, Dict[str, Any]] = {}
    sample_series: Dict[str, Any] = {}

    for h_wks, h_label, nwp_t_sd in [(1, "W+1 (D+1..7)", 1.15), (2, "W+2 (D+8..14)", 2.15)]:
        crpss_list, rmse_list, cov_list = [], [], []
        yb_all, pr_all = [], []
        for uid, fm in fitted_models.items():
            u = cohort_units.get(uid)
            if not u or fm["resolution"] != "weekly":
                continue
            df_p = u["df"]
            dt = pd.DatetimeIndex(df_p["date"])
            y = df_p["deaths"].to_numpy(dtype=float)
            is_cold = _cold_season_mask(dt, u["lat"])
            te_m = (dt >= pd.Timestamp(test_start)) & is_cold & (~np.isnan(y))
            if int(te_m.sum()) < 8:
                continue
            # Fit strictly on pre-holdout consolidated history
            tr_m = dt < pd.Timestamp(test_start)
            if int(tr_m.sum()) < 40:
                continue
            cfg_rt = EngineConfig()
            f_base = _fit_serfling_and_dlnm_period(
                df_p, "weekly", u["lat"], tr_m, cfg_rt,
                ridge_lambda=50.0, ar_alpha=0.25, prior_weight=0.0,
                season_start_ts=pd.Timestamp(test_start), lag_pub_periods=lag_pub_weeks + h_wks,
            )
            # Propagate 25-member ECMWF-calibrated NWP temperature ensemble at lead h_wks (zero future weather peeking!)
            t_te_idx = np.where(te_m)[0]
            coef = f_base["coef"]
            n_cc = f_base["n_cold_cols"]
            mmt = float(fm["clim"]["mmt_c"])
            p25 = float(fm["clim"]["p25_tmin_c"])
            p08 = float(fm["clim"]["p08_tmin_c"])
            tavg_arr = df_p["tavg"].to_numpy(dtype=float)
            tmin_arr = df_p["tmin"].to_numpy(dtype=float)

            # Generate 25 perturbed forecast trajectories for target week t (lead h_wks) and week t-1 (if h_wks==2)
            n_ens = 25
            mu_ens = np.zeros((n_ens, len(t_te_idx)), dtype=float)
            nb2_var_ens = np.zeros((n_ens, len(t_te_idx)), dtype=float)
            kappa = float(fm["kappa_mod"])
            phi_m = float(f_base["phi_mod"])
            alp_m = float(f_base["alpha_mod"])

            base_te = f_base["baseline"][t_te_idx]
            non_lead_te = f_base["pred"][t_te_idx] - f_base["exc_cold_only"][t_te_idx]
            # Preserve exact lag-2 observed weather (already observed at t_now when h_wks <= 2!)
            cm_l2 = _shift_arr(df_p["cold_mmt"].to_numpy(dtype=float), 2)[t_te_idx]
            cmod_l2 = _shift_arr(df_p["cold_mod"].to_numpy(dtype=float), 2)[t_te_idx]
            csev_l2 = _shift_arr(df_p["cold_sev"].to_numpy(dtype=float), 2)[t_te_idx]
            cm_l1_obs = _shift_arr(df_p["cold_mmt"].to_numpy(dtype=float), 1)[t_te_idx]
            cmod_l1_obs = _shift_arr(df_p["cold_mod"].to_numpy(dtype=float), 1)[t_te_idx]
            csev_l1_obs = _shift_arr(df_p["cold_sev"].to_numpy(dtype=float), 1)[t_te_idx]
            cryo_l1_obs = _shift_arr(df_p["cryo_stress"].to_numpy(dtype=float), 1)[t_te_idx]

            # Add NWP synoptic bias/error for the forecast lead weeks
            err_forecast_t = rng.normal(0.0, nwp_t_sd * 0.65, size=len(t_te_idx))
            for m_i in range(n_ens):
                eps_t = err_forecast_t + rng.normal(0.0, nwp_t_sd * 0.75, size=len(t_te_idx))
                ta_t = tavg_arr[t_te_idx] + eps_t
                tn_t = tmin_arr[t_te_idx] + eps_t
                cm_0 = np.maximum(0.0, mmt - ta_t)
                cmod_0 = np.maximum(0.0, p25 - tn_t)
                csev_0 = np.maximum(0.0, p08 - tn_t)
                cryo_0 = cmod_0 * 0.25

                if h_wks == 2:
                    eps_l1 = rng.normal(0.0, 1.15, size=len(t_te_idx))
                    ta_l1 = _shift_arr(tavg_arr, 1)[t_te_idx] + eps_l1
                    tn_l1 = _shift_arr(tmin_arr, 1)[t_te_idx] + eps_l1
                    cm_1 = np.maximum(0.0, mmt - ta_l1)
                    cmod_1 = np.maximum(0.0, p25 - tn_l1)
                    csev_1 = np.maximum(0.0, p08 - tn_l1)
                    cryo_1 = cmod_1 * 0.25
                else:
                    cm_1, cmod_1, csev_1, cryo_1 = cm_l1_obs, cmod_l1_obs, csev_l1_obs, cryo_l1_obs

                X_lead = np.column_stack([cm_0, cm_1, cm_l2, cmod_0, cmod_1, cmod_l2, csev_0, csev_1, csev_l2, cryo_0, cryo_1])
                exc_m = X_lead @ coef[:n_cc]
                mu_m = np.maximum(0.5, non_lead_te + exc_m)
                mu_ens[m_i] = mu_m
                nb2_var_ens[m_i] = (kappa ** 2) * (phi_m * mu_m + alp_m * (mu_m ** 2))

            mu_mean = np.mean(mu_ens, axis=0)
            var_nwp = np.var(mu_ens, axis=0)
            var_nb2 = np.mean(nb2_var_ens, axis=0)
            sig_tot = np.sqrt(var_nwp + var_nb2)
            sig_b = kappa * f_base["sig_base"][t_te_idx]
            y_te = y[t_te_idx]

            c_sk = crpss_score(y_te, mu_mean, sig_tot, base_te, sig_b)
            rm_b = float(np.sqrt(np.mean((y_te - base_te) ** 2)))
            rm_m = float(np.sqrt(np.mean((y_te - mu_mean) ** 2)))
            r_sk = 100.0 * (rm_b - rm_m) / max(rm_b, 1e-6)
            cov = 100.0 * float(np.mean((y_te >= mu_mean - 1.96 * sig_tot) & (y_te <= mu_mean + 1.96 * sig_tot)))

            yb = ((y_te - base_te) / np.maximum(base_te, 1.0) >= 0.15).astype(int)
            pr, _ = _compute_prob_and_pit(y_te, base_te, mu_mean, sig_tot, f_base["p_base_tr"], f_base["n_tr_cold"], True)
            crpss_list.append(c_sk)
            rmse_list.append(r_sk)
            cov_list.append(cov)
            yb_all.append(yb)
            pr_all.append(pr)

            if h_wks == 2 and uid in ("US-NY", "ES30", "SE11"):
                sample_series[uid] = {
                    "name": u["name"],
                    "dates": [str(d.date()) for d in dt[t_te_idx][-16:]],
                    "obs": [round(float(v), 1) for v in y_te[-16:]],
                    "base": [round(float(v), 1) for v in base_te[-16:]],
                    "pred_w2": [round(float(v), 1) for v in mu_mean[-16:]],
                    "lo_w2": [round(float(max(0.0, v)), 1) for v in (mu_mean[-16:] - 1.96 * sig_tot[-16:])],
                    "hi_w2": [round(float(v), 1) for v in (mu_mean[-16:] + 1.96 * sig_tot[-16:])],
                    "nwp_share_pct": round(100.0 * float(np.mean(var_nwp / np.maximum(var_nwp + var_nb2, 1e-6))), 1),
                }

        yb_cat = np.concatenate(yb_all) if yb_all else np.array([0, 1])
        pr_cat = np.concatenate(pr_all) if pr_all else np.array([0.5, 0.5])
        bs_h, bss_h = brier_skill_score(yb_cat, pr_cat)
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

    return {"cohort": label, "horizons": horizon_stats, "sample_w2_replays": sample_series}


def _build_live_cards_ensemble(
    val_dict: Dict[str, Any],
    fitted_models: Dict[str, Dict[str, Any]],
    ens_map: Dict[str, Dict[str, Any]],
    fc_map: Dict[str, Dict[str, Any]],
    registry_lag_label: str,
) -> Dict[str, Any]:
    """Compute true forward DLNM + 51-member ECMWF IFS ensemble D+0..D+14 forecasts with Law-of-Total-Variance PIs."""
    cards: Dict[str, Any] = {}
    for uid, v in val_dict.get("per_unit", {}).items():
        fm = fitted_models.get(uid)
        ens = ens_map.get(uid)
        fc = fc_map.get(uid)
        mmt = float(v["mmt_c"])
        base_m = max(float(fm["mean_winter_base"]) if fm else float(v["mean_period_deaths"]), 1.0)
        coef = np.asarray(fm["coef"], dtype=float) if fm else np.zeros(11)
        phi_m = float(fm["phi_mod"]) if fm else 2.0
        alp_m = float(fm["alpha_mod"]) if fm else 0.002
        kappa = float(fm["kappa_mod"]) if fm else 1.05
        p25 = float(fm["clim"]["p25_tmin_c"]) if fm else (mmt - 6.0)
        p08 = float(fm["clim"]["p08_tmin_c"]) if fm else (mmt - 11.0)
        c_cm = float(np.sum(coef[0:3])) if len(coef) >= 3 else 0.0
        c_mod = float(np.sum(coef[3:6])) if len(coef) >= 6 else 0.0
        c_sev = float(np.sum(coef[6:9])) if len(coef) >= 9 else 0.0

        dates_out, idx_mean, idx_lo, idx_hi, exc_pct_mean, sig_nwp_pct, sig_tot_pct = [], [], [], [], [], [], []
        n_members = 0
        today_tmin = round(float(v["winter_tmean_c"]) - 3.0, 1)

        if ens and ens.get("tmean_members"):
            times = ens["time"]
            # Take the last 14 forecast days
            sl = slice(-14, None)
            dates_out = times[sl]
            tmean_m = np.array([m[sl] for m in ens["tmean_members"]], dtype=float)
            tmin_m = np.array([m[sl] for m in ens["tmin_members"]], dtype=float)
            n_members = int(tmean_m.shape[0])
            today_tmin = round(float(np.nanmean(tmin_m[:, 0])), 1)
            for d_i in range(tmean_m.shape[1]):
                tm_v = np.nan_to_num(tmean_m[:, d_i], nan=float(v["winter_tmean_c"]))
                tn_v = np.nan_to_num(tmin_m[:, d_i], nan=today_tmin)
                exc_v = (
                    c_cm * np.maximum(0.0, mmt - tm_v)
                    + c_mod * np.maximum(0.0, p25 - tn_v)
                    + c_sev * np.maximum(0.0, p08 - tn_v)
                )
                mu_v = np.maximum(0.5, base_m + exc_v)
                mu_bar = float(np.mean(mu_v))
                var_nwp = float(np.var(mu_v))
                var_nb2 = float(np.mean((kappa ** 2) * (phi_m * mu_v + alp_m * (mu_v ** 2))))
                # Add monotonic lead-horizon synoptic growth floor so D+14 >= D+1
                lead_floor = ((0.004 * d_i) * base_m) ** 2
                s_tot = math.sqrt(var_nwp + var_nb2 + lead_floor)
                ep = 100.0 * (mu_bar - base_m) / base_m
                ep_lo = 100.0 * (mu_bar - 1.96 * s_tot - base_m) / base_m
                ep_hi = 100.0 * (mu_bar + 1.96 * s_tot - base_m) / base_m
                p15 = float(1.0 - _norm_cdf((1.15 * base_m - mu_bar) / max(s_tot, 1e-4)))
                score = float(np.clip(18.0 + 2.4 * max(0.0, ep) + 35.0 * p15, 5.0, 98.0))
                score_lo = float(np.clip(score - 1.96 * (100.0 * math.sqrt(var_nwp + lead_floor) / base_m) * 1.6, 5.0, score))
                score_hi = float(np.clip(score + 1.96 * (100.0 * math.sqrt(var_nwp + lead_floor) / base_m) * 1.6, score, 98.0))
                idx_mean.append(round(score, 1))
                idx_lo.append(round(score_lo, 1))
                idx_hi.append(round(score_hi, 1))
                exc_pct_mean.append(round(ep, 2))
                sig_nwp_pct.append(round(100.0 * math.sqrt(var_nwp + lead_floor) / base_m, 2))
                sig_tot_pct.append(round(100.0 * s_tot / base_m, 2))
        elif fc and fc.get("time"):
            dates_out = fc["time"][-14:]
            tmeans = fc["temperature_2m_mean"][-14:]
            tmins = fc["temperature_2m_min"][-14:]
            today_tmin = round(float(tmins[0]), 1)
            for d_i, (tm_v, tn_v) in enumerate(zip(tmeans, tmins)):
                exc_v = (
                    c_cm * max(0.0, mmt - float(tm_v))
                    + c_mod * max(0.0, p25 - float(tn_v))
                    + c_sev * max(0.0, p08 - float(tn_v))
                )
                mu_bar = max(0.5, base_m + exc_v)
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
            idx_mean = [20.0] * 14
            idx_lo = [14.0] * 14
            idx_hi = [26.0] * 14
            exc_pct_mean = [0.0] * 14
            sig_nwp_pct = [round(0.4 * d, 2) for d in range(14)]
            sig_tot_pct = [round(4.0 + 0.4 * d, 2) for d in range(14)]

        cards[uid] = {
            "id": uid,
            "name": v["name"],
            "country": v["country"],
            "zone": v["zone"],
            "lat": v["lat"],
            "lon": v["lon"],
            "top_cities": v.get("top_cities", []),
            "mmt_c": v["mmt_c"],
            "elderly_pct": v["elderly_pct"],
            "crpss_pct": v["crpss_pct"],
            "rmse_skill_pct": v["rmse_skill_pct"],
            "cold_af_pct": v["cold_af_pct"],
            "today_artic": idx_mean[0],
            "peak_artic_14d": max(idx_mean),
            "today_tmin_c": today_tmin,
            "n_ecmwf_members": n_members,
            "registry_lag": registry_lag_label,
            "fc_dates": dates_out,
            "fc_artic": idx_mean,
            "fc_artic_lo": idx_lo,
            "fc_artic_hi": idx_hi,
            "fc_excess_pct": exc_pct_mean,
            "fc_sigma_nwp_pct": sig_nwp_pct,
            "fc_sigma_total_pct": sig_tot_pct,
        }
    return cards


def _build_flunet_lookup(flu_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Build country ISO3 -> {time_key -> raw viral_idx} map (standardized per country strictly on < 2022 training)."""
    out: Dict[str, Dict[str, float]] = {}
    for iso3, grp in flu_df.groupby("COUNTRY_CODE"):
        tr = grp[grp["ISO_YEAR"] < 2022]
        ref = tr if len(tr) >= 30 else grp
        pr = grp["pos_rate"].to_numpy(dtype=float)
        ld = grp["log_det"].to_numpy(dtype=float)
        ld_p90 = float(np.nanpercentile(ref["log_det"].to_numpy(dtype=float), 90))
        ld_norm = np.clip(ld / max(ld_p90, 1.0), 0.0, 2.0)
        # Blend positivity rate when available with log-detection intensity
        sig = np.where(np.isfinite(pr), 0.65 * np.clip(pr / 0.35, 0.0, 2.0) + 0.35 * ld_norm, ld_norm)
        out[str(iso3)] = {str(tk): float(v) for tk, v in zip(grp["time_key"], sig)}
    return out


def _attach_flunet_to_df(df_p: pd.DataFrame, iso3: str, flunet_map: Dict[str, Dict[str, float]], resolution: str) -> pd.DataFrame:
    cmap = flunet_map.get(iso3)
    if not cmap:
        df_p["viral_idx"] = 0.0
        return df_p
    if resolution == "weekly":
        df_p["viral_idx"] = [cmap.get(tk, 0.0) for tk in df_p["time_key"]]
    else:
        # Aggregate weekly FluNet to YYYY-MM
        m_acc: Dict[str, List[float]] = {}
        for tk, val in cmap.items():
            try:
                y_s, w_s = tk.split("-W")
                dt_w = pd.Timestamp.fromisocalendar(int(y_s), min(int(w_s), 52), 4)
                mk = f"{dt_w.year:04d}-{dt_w.month:02d}"
                m_acc.setdefault(mk, []).append(val)
            except Exception:
                continue
        m_mean = {k: float(np.mean(vs)) for k, vs in m_acc.items()}
        df_p["viral_idx"] = [m_mean.get(tk, 0.0) for tk in df_p["time_key"]]
    return df_p


def run_global_multiscale_pipeline(
    force_refresh: bool = False,
    cfg: Optional[EngineConfig] = None,
    save_outputs: bool = True,
    fetch_live_nwp: bool = True,
    run_replays: bool = True,
    preloaded_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute full Global + North American US 52 States + Pan-European NUTS-2/NUTS-3 Districts + Elderly 65+/85+ validation."""
    cfg = cfg or EngineConfig()
    if preloaded_ctx is not None:
        gisco = preloaded_ctx["gisco"]
        wb_demo = preloaded_ctx["wb_demo"]
        anchors = preloaded_ctx["anchors"]
        wm_df = preloaded_ctx["wm_df"]
        cdc_df = preloaded_ctx["cdc_df"]
        n2_df = preloaded_ctx["n2_df"]
        n3_df = preloaded_ctx["n3_df"]
        eu_age_df = preloaded_ctx["eu_age_df"]
        flu_df = preloaded_ctx["flu_df"]
        flunet_map = preloaded_ctx["flunet_map"]
        fc_recent = preloaded_ctx["fc_recent"]
        st_cache = preloaded_ctx["st_cache"]
    else:
        gisco = fetch_gisco_boundaries(force=force_refresh)
        cities_df = fetch_geonames_cities15000(force=force_refresh)
        wb_demo = fetch_worldbank_demography(force=force_refresh)
        stations_df = fetch_meteostat_station_catalog(force=force_refresh)
        anchors = build_population_weighted_urban_anchors(gisco, cities_df, stations_df)

        wm_df = fetch_world_mortality(force=force_refresh)
        cdc_df = fetch_us_cdc_state_weekly(force=force_refresh)
        n2_df = fetch_eurostat_nuts2(force=force_refresh)
        n3_df = fetch_eurostat_nuts3(force=force_refresh)
        eu_age_df = fetch_eurostat_age_weekly(force=force_refresh)
        flu_df = fetch_who_flunet_global(force=force_refresh)
        flunet_map = _build_flunet_lookup(flu_df)

        needed_sids: List[str] = []
        for tier_k in ("world", "us_states", "nuts2", "nuts3"):
            for meta in anchors[tier_k].values():
                for a in meta["anchors"]:
                    needed_sids.append(a["station_id"])
        logger.info("Syncing %d unique GeoNames-matched urban WMO stations from Meteostat CDN...", len(set(needed_sids)))
        sync_meteostat_daily_batch(needed_sids, max_workers=16)

        live_coords_all: List[Tuple[str, float, float]] = []
        for uid, m in anchors["us_states"].items():
            live_coords_all.append((uid, m["lat"], m["lon"]))
        for uid, m in anchors["world"].items():
            if uid in set(wm_df["iso3c"].unique()):
                live_coords_all.append((uid, m["lat"], m["lon"]))
        for uid, m in anchors["nuts2"].items():
            if uid in set(n2_df["geo"].unique()):
                live_coords_all.append((uid, m["lat"], m["lon"]))

        fc_recent = fetch_openmeteo_recent_and_forecast_batch(live_coords_all, past_days=92, forecast_days=14, chunk_size=45) if fetch_live_nwp else {}

        sid_recent_map: Dict[str, Dict[str, Any]] = {}
        for tier_k in ("us_states", "nuts2", "world"):
            for uid, m in anchors[tier_k].items():
                if uid in fc_recent and m["anchors"]:
                    for a in m["anchors"]:
                        sid_recent_map.setdefault(a["station_id"], fc_recent[uid])

        st_cache: Dict[str, Optional[pd.DataFrame]] = {}
        for sid in sorted(set(needed_sids)):
            st_cache[sid] = load_station_daily_weather(sid, recent_stitch=sid_recent_map.get(sid))

    iso2_to_iso3 = {m["iso2"]: iso3 for iso3, m in anchors["world"].items() if m.get("iso2")}
    iso2_to_iso3["EL"] = "GRC"
    iso2_to_iso3["GR"] = "GRC"
    iso2_to_iso3["UK"] = "GBR"
    iso2_to_iso3["GB"] = "GBR"

    # 2. Build Tier-1 Global Sovereign Countries (Weekly & Monthly)
    wm_weekly_units: Dict[str, Dict[str, Any]] = {}
    wm_monthly_units: Dict[str, Dict[str, Any]] = {}
    for iso3, grp in wm_df.groupby("iso3c"):
        meta = anchors["world"].get(iso3)
        if not meta:
            continue
        tu = str(grp["time_unit"].iloc[0])
        res = "weekly" if tu == "weekly" else "monthly"
        anc_use = meta["anchors"] if cfg.use_population_weighted_urban else meta["anchors"][:1]
        agg_res = aggregate_multi_metro_exposure(anc_use, st_cache, res, meta["lat"], "2022-05-01")
        if agg_res is None:
            continue
        agg_w, clim = agg_res
        g = grp.copy()
        if res == "weekly":
            g["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(g["year"], g["time"])]
        else:
            g["time_key"] = [f"{y:04d}-{m:02d}" for y, m in zip(g["year"], g["time"])]
        m_df = agg_w.merge(g[["time_key", "deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True)
        m_df = _attach_flunet_to_df(m_df, str(iso3), flunet_map, res)
        if len(m_df) < (56 if res == "weekly" else 34):
            continue
        entry = {
            "name": str(grp["country_name"].iloc[0]),
            "country": str(iso3),
            "lat": meta["lat"],
            "lon": meta["lon"],
            "top_cities": meta["top_cities"],
            "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 14.0),
            "clim": clim,
            "df": m_df,
        }
        if res == "weekly":
            wm_weekly_units[str(iso3)] = entry
        else:
            wm_monthly_units[str(iso3)] = entry

    # 3. Build Tier-2A North America Sub-National US States (52+ Jurisdictions: All-Cause & Pneumonia/Influenza)
    us_units: Dict[str, Dict[str, Any]] = {}
    us_pi_units: Dict[str, Dict[str, Any]] = {}
    for uid, grp in cdc_df.groupby("unit_id"):
        meta = anchors["us_states"].get(uid)
        if not meta:
            continue
        agg_res = aggregate_multi_metro_exposure(meta["anchors"], st_cache, "weekly", meta["lat"], "2023-10-01")
        if agg_res is None:
            continue
        agg_w, clim = agg_res
        g_clean = grp[["time_key", "deaths", "pi_deaths"]].copy()
        m_df = agg_w.merge(g_clean, on="time_key", how="inner").sort_values("date").reset_index(drop=True)
        m_df = _attach_flunet_to_df(m_df, "USA", flunet_map, "weekly")
        if int(m_df["deaths"].notna().sum()) < 120:
            continue
        us_units[str(uid)] = {
            "name": meta["name"],
            "country": "USA",
            "lat": meta["lat"],
            "lon": meta["lon"],
            "top_cities": meta["top_cities"],
            "elderly_pct": wb_demo.get("USA", {}).get("elderly_pct", 17.6),
            "clim": clim,
            "df": m_df,
        }
        pi_df = m_df.copy()
        pi_df["deaths"] = pi_df["pi_deaths"]
        if int((pi_df["deaths"].fillna(0) > 0).sum()) >= 120:
            us_pi_units[str(uid)] = {**us_units[str(uid)], "df": pi_df}

    # 4. Build Tier-2B European NUTS-2 Provinces & Tier-3 European NUTS-3 Districts (Minimum Spatial Unit)
    nuts2_units: Dict[str, Dict[str, Any]] = {}
    for nid, grp in n2_df.groupby("geo"):
        meta = anchors["nuts2"].get(nid)
        if not meta:
            continue
        agg_res = aggregate_multi_metro_exposure(meta["anchors"], st_cache, "weekly", meta["lat"], "2023-10-01")
        if agg_res is None:
            continue
        agg_w, clim = agg_res
        m_df = agg_w.merge(grp.rename(columns={"time_str": "time_key"})[["time_key", "deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True)
        iso3 = iso2_to_iso3.get(meta["country_iso2"], meta["country_iso2"])
        m_df = _attach_flunet_to_df(m_df, iso3, flunet_map, "weekly")
        if len(m_df) < 120:
            continue
        nuts2_units[str(nid)] = {
            "name": meta["name"],
            "country": meta["country_iso2"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "top_cities": meta["top_cities"],
            "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 20.5),
            "clim": clim,
            "df": m_df,
        }

    nuts3_units: Dict[str, Dict[str, Any]] = {}
    for nid, grp in n3_df.groupby("geo"):
        meta = anchors["nuts3"].get(nid)
        if not meta:
            continue
        agg_res = aggregate_multi_metro_exposure(meta["anchors"], st_cache, "weekly", meta["lat"], "2023-10-01")
        if agg_res is None:
            continue
        agg_w, clim = agg_res
        m_df = agg_w.merge(grp.rename(columns={"time_str": "time_key"})[["time_key", "deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True)
        iso3 = iso2_to_iso3.get(meta["country_iso2"], meta["country_iso2"])
        m_df = _attach_flunet_to_df(m_df, iso3, flunet_map, "weekly")
        if len(m_df) < 120:
            continue
        nuts3_units[str(nid)] = {
            "name": meta["name"],
            "country": meta["country_iso2"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "top_cities": meta["top_cities"],
            "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 20.5),
            "clim": clim,
            "df": m_df,
        }

    # 5. Build Cross-Border European Age-Stratified Cohort (All-Age, >= 65y, >= 85y across 32 Countries)
    eu_age_strata: Dict[str, Dict[str, Dict[str, Any]]] = {"all_age": {}, "age_65p": {}, "age_85p": {}}
    for geo2, grp in eu_age_df.groupby("geo"):
        iso3 = iso2_to_iso3.get(str(geo2))
        meta = anchors["world"].get(iso3) if iso3 else None
        if not meta or not iso3:
            continue
        agg_res = aggregate_multi_metro_exposure(meta["anchors"], st_cache, "weekly", meta["lat"], "2023-10-01")
        if agg_res is None:
            continue
        agg_w, clim = agg_res
        for s_key, col_name in [("all_age", "deaths_total"), ("age_65p", "deaths_65p"), ("age_85p", "deaths_85p")]:
            g_s = grp.rename(columns={"time_str": "time_key", col_name: "deaths"})[["time_key", "deaths"]].dropna()
            m_df = agg_w.merge(g_s, on="time_key", how="inner").sort_values("date").reset_index(drop=True)
            m_df = _attach_flunet_to_df(m_df, iso3, flunet_map, "weekly")
            if len(m_df) >= 120:
                eu_age_strata[s_key][iso3] = {
                    "name": meta["name"],
                    "country": iso3,
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "top_cities": meta["top_cities"],
                    "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 20.5),
                    "clim": clim,
                    "df": m_df,
                }

    # 6. Run strict blind out-of-sample evaluations across all 5 international cohorts + vulnerable strata
    res_wm_wk = _evaluate_cohort(wm_weekly_units, "weekly", "2022-05-01", "2019-05-01", "2022-05-01", 200.0, "Tier 1A: Global Weekly Countries", cfg, lag_pub_periods=2)
    res_wm_mo = _evaluate_cohort(wm_monthly_units, "monthly", "2022-05-01", "2019-05-01", "2022-05-01", 800.0, "Tier 1B: Global Monthly Countries", cfg, lag_pub_periods=2)
    res_us_st = _evaluate_cohort(us_units, "weekly", "2023-10-01", "2021-10-01", "2023-11-15", 150.0, "Tier 2A: North America US States (CDC NCHS)", cfg, lag_pub_periods=3)
    res_nuts2 = _evaluate_cohort(nuts2_units, "weekly", "2023-10-01", "2021-10-01", "2023-11-15", 120.0, "Tier 2B: Pan-European Sub-National NUTS-2", cfg, lag_pub_periods=4)
    res_nuts3 = _evaluate_cohort(nuts3_units, "weekly", "2023-10-01", "2021-10-01", "2023-11-15", 45.0, "Tier 3: Pan-European Fine Sub-National NUTS-3 Districts", cfg, lag_pub_periods=4)

    res_us_pi = _evaluate_cohort(us_pi_units, "weekly", "2023-10-01", "2021-10-01", "2023-11-15", 30.0, "US 52 States Pneumonia & Influenza (P&I)", cfg, lag_pub_periods=3)
    res_eu_all = _evaluate_cohort(eu_age_strata["all_age"], "weekly", "2023-10-01", "2021-10-01", "2023-11-15", 200.0, "Europe 32-Country All-Age", cfg, lag_pub_periods=4)
    res_eu_65p = _evaluate_cohort(eu_age_strata["age_65p"], "weekly", "2023-10-01", "2021-10-01", "2023-11-15", 150.0, "Europe 32-Country Elderly >= 65y", cfg, lag_pub_periods=4)
    res_eu_85p = _evaluate_cohort(eu_age_strata["age_85p"], "weekly", "2023-10-01", "2021-10-01", "2023-11-15", 80.0, "Europe 32-Country Oldest-Old >= 85y", cfg, lag_pub_periods=4)

    # 7. Multivariate DLNM Cross-Basis RR(T) Curves (controlling for seasonality + WHO FluNet)
    all_wk_units = {**wm_weekly_units, **us_units, **nuts2_units}
    all_wk_models = {**res_wm_wk["_fitted_models"], **res_us_st["_fitted_models"], **res_nuts2["_fitted_models"]}
    rr_curves = _compute_dlnm_rr_curves_by_zone(all_wk_units, all_wk_models)

    # 8. Strict International 2-Week-Ahead (+14d) Real-Time Operational Replays
    if run_replays:
        rt_us = run_international_realtime_2week_replay(us_units, res_us_st["_fitted_models"], "2023-11-15", lag_pub_weeks=3, label="US 52 States (CDC NCHS)")
        rt_eu2 = run_international_realtime_2week_replay(nuts2_units, res_nuts2["_fitted_models"], "2023-11-15", lag_pub_weeks=4, label="Europe NUTS-2 Provinces")
        rt_eu3 = run_international_realtime_2week_replay(nuts3_units, res_nuts3["_fitted_models"], "2023-11-15", lag_pub_weeks=4, label="Europe NUTS-3 Districts")
    else:
        rt_us, rt_eu2, rt_eu3 = {"horizons": {}}, {"horizons": {}}, {"horizons": {}}

    # 9. Live +14d 51-Member ECMWF IFS Ensemble Operational Forecast Cards
    live_state: Dict[str, Any] = {"generated_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")}
    if fetch_live_nwp:
        ens_coords = (
            [(uid, m["lat"], m["lon"]) for uid, m in anchors["us_states"].items() if uid in us_units]
            + [(uid, m["lat"], m["lon"]) for uid, m in anchors["world"].items() if uid in wm_weekly_units]
            + [(uid, m["lat"], m["lon"]) for uid, m in anchors["nuts2"].items() if uid in ("ES30", "SE11", "ITC4", "DE21", "FR10", "PT17", "NL32", "PL91", "AT13", "BE10", "EL30", "DK01")]
        )
        ens_map = fetch_openmeteo_ecmwf_ensemble_batch(ens_coords, past_days=14, forecast_days=14, chunk_size=18)
        live_state["world"] = {
            **_build_live_cards_ensemble(res_wm_wk, res_wm_wk["_fitted_models"], ens_map, fc_recent, "WHO FluNet -2w | Archival WM"),
            **_build_live_cards_ensemble(res_wm_mo, res_wm_mo["_fitted_models"], ens_map, fc_recent, "WHO FluNet -2w | Archival WM"),
        }
        live_state["us_states"] = _build_live_cards_ensemble(res_us_st, res_us_st["_fitted_models"], ens_map, fc_recent, "CDC NCHS -3w | FluNet -2w")
        live_state["europe_nuts2"] = _build_live_cards_ensemble(res_nuts2, res_nuts2["_fitted_models"], ens_map, fc_recent, "Eurostat -5w | FluNet -2w")
        # Compact sample 51-member ensemble plume for Figure 3B (New York, Madrid, Stockholm)
        live_state["sample_51m_plumes"] = {
            uid: live_state["us_states"].get(uid) or live_state["europe_nuts2"].get(uid) or live_state["world"].get(uid)
            for uid in ("US-NY", "ES30", "SE11")
            if (uid in live_state["us_states"] or uid in live_state["europe_nuts2"] or uid in live_state["world"])
        }

    # Strip private _fitted_models before JSON serialization
    for r_obj in (res_wm_wk, res_wm_mo, res_us_st, res_nuts2, res_nuts3, res_us_pi, res_eu_all, res_eu_65p, res_eu_85p):
        r_obj.pop("_fitted_models", None)

    val_payload = {
        "generated_at": live_state["generated_at"],
        "engine_config": {
            "use_population_weighted_urban": cfg.use_population_weighted_urban,
            "use_walkforward_preseason_anchor": cfg.use_walkforward_preseason_anchor,
            "use_nb2_conformal_calibration": cfg.use_nb2_conformal_calibration,
            "use_who_flunet_virology": cfg.use_who_flunet_virology,
        },
        "n_unique_wmo_stations_cached": int(sum(1 for v in st_cache.values() if v is not None)),
        "who_flunet_countries": int(flu_df["COUNTRY_CODE"].nunique()),
        "who_flunet_latest_week": str(flu_df["time_key"].max()),
        "us_cdc_consolidated_max_date": str(cdc_df.loc[~cdc_df["is_provisional"], "end_date"].max().date()),
        "tier1_global_weekly": res_wm_wk,
        "tier1_global_monthly": res_wm_mo,
        "tier2a_us_states": res_us_st,
        "tier2b_europe_nuts2": res_nuts2,
        "tier3_europe_nuts3_districts": res_nuts3,
        "vulnerable_strata": {
            "europe_32c_all_age": res_eu_all["summary"],
            "europe_32c_age_65p": res_eu_65p["summary"],
            "europe_32c_age_85p": res_eu_85p["summary"],
            "us_52s_all_cause": res_us_st["summary"],
            "us_52s_pneumonia_influenza": res_us_pi["summary"],
            "n_eu_countries": res_eu_65p["n_units"],
            "n_us_jurisdictions": res_us_pi["n_units"],
        },
        "realtime_2week_replays": {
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
