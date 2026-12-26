"""Unified country-agnostic multi-resolution DLNM + Climate-Zone Empirical-Bayes engine for ARTIC.

Supports daily, weekly, and monthly vital-statistics cohorts across both hemispheres using one shared
physiological framework (local MMT = P68, two-kink sub-MMT cold cross-basis, cryo-stress, protective
mild-winter relief, sign-constrained post-peak frailty harvesting, climate-zone James-Stein EB pooling,
and proper probabilistic scoring via CRPS/CRPSS, Brier Skill Score, ROC-AUC, PR-AUC, and PIT).
"""

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import erf
from sklearn.metrics import average_precision_score, roc_auc_score

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.data_sources import (
    extract_geo_centroids,
    fetch_eurostat_nuts2,
    fetch_eurostat_nuts3,
    fetch_gisco_boundaries,
    fetch_live_openmeteo_forecast_batch,
    fetch_meteostat_station_catalog,
    fetch_world_mortality,
    fetch_worldbank_demography,
    load_station_daily_weather,
    match_nearest_stations,
    sync_meteostat_daily_batch,
)

logger = logging.getLogger(__name__)

GLOBAL_VAL_PATH = DATA_CACHE_DIR / "global_multiscale_validation.json"
GLOBAL_LIVE_PATH = DATA_CACHE_DIR / "global_live_forecast_state.json"

COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2022-03-15")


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
    """Classify any global/European region into 6 objective bioclimatic regimes."""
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
    # Tropical: find coolest 4 consecutive months from local station climatology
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


def _aggregate_daily_to_period(
    w_df: pd.DataFrame,
    resolution: str,
    lat: float,
    train_cutoff_str: str,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute non-linear daily sub-MMT cold features FIRST, then aggregate to ISO week or calendar month."""
    df = w_df.copy()
    dt = pd.to_datetime(df["date"])
    df["dt"] = dt
    tr_w = dt < pd.Timestamp(train_cutoff_str)
    if int(tr_w.sum()) < 365:
        tr_w = np.ones(len(df), dtype=bool)

    tavg = df["tavg"].to_numpy(dtype=float)
    tmin = df["tmin"].to_numpy(dtype=float)
    wspd = df["wspd"].to_numpy(dtype=float)
    prcp = df["prcp"].to_numpy(dtype=float)

    mmt_c = float(np.nanpercentile(tavg[tr_w], 68))
    p25_tmin = float(np.nanpercentile(tmin[tr_w], 25))
    p08_tmin = float(np.nanpercentile(tmin[tr_w], 8))
    if p08_tmin >= p25_tmin - 0.5:
        p08_tmin = p25_tmin - 1.5

    cold_s_mask = _cold_season_mask(dt, lat, pd.Series(tavg, index=dt))
    tr_win = tr_w & cold_s_mask
    win_tmean = float(np.nanmean(tavg[tr_win])) if int(tr_win.sum()) >= 30 else float(np.nanmean(tavg[tr_w]))
    p50_win = float(np.nanpercentile(tavg[tr_win], 50)) if int(tr_win.sum()) >= 30 else float(np.nanpercentile(tavg[tr_w], 30))
    ann_prcp = float(np.nanmean(prcp[tr_w])) * 365.25

    df["cold_mmt"] = np.maximum(0.0, mmt_c - tavg)
    df["cold_mod"] = np.maximum(0.0, p25_tmin - tmin)
    df["cold_sev"] = np.maximum(0.0, p08_tmin - tmin)
    df["cryo_stress"] = np.maximum(0.0, p25_tmin - tmin) * (0.25 * (wspd / 20.0) + 0.25 * np.minimum(prcp / 10.0, 1.5))
    df["warm_win"] = np.maximum(0.0, tavg - p50_win)

    if resolution == "weekly":
        iso = dt.dt.isocalendar()
        df["year"] = iso["year"].astype(int)
        df["period"] = iso["week"].astype(int)
        df["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(df["year"], df["period"])]
    else:
        df["year"] = dt.dt.year.astype(int)
        df["period"] = dt.dt.month.astype(int)
        df["time_key"] = [f"{y:04d}-{m:02d}" for y, m in zip(df["year"], df["period"])]

    agg = df.groupby("time_key", as_index=False).agg(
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
        "mmt_c": round(mmt_c, 2),
        "p25_tmin_c": round(p25_tmin, 2),
        "p08_tmin_c": round(p08_tmin, 2),
        "winter_tmean_c": round(win_tmean, 2),
        "annual_prcp_mm": round(ann_prcp, 1),
        "zone": bioclimatic_zone(lat, win_tmean, ann_prcp),
    }
    return agg, clim_meta


def _shift_arr(x: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return x.copy()
    out = np.zeros_like(x)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def _harmonic_design_dates(dt: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    doy = dt.dayofyear.to_numpy(dtype=float)
    t_yr = (dt.year.to_numpy(dtype=float) - 2020.0) + doy / 365.25
    w1 = 2.0 * np.pi * doy / 365.25
    w2 = 4.0 * np.pi * doy / 365.25
    H = np.column_stack([np.ones(len(doy)), t_yr, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    return H, t_yr


def _fit_serfling_and_dlnm_period(
    df_p: pd.DataFrame,
    resolution: str,
    lat: float,
    train_mask: np.ndarray,
    ridge_lambda: float = 40.0,
    ar_alpha: float = 0.0,
    prior_weight: float = 0.0,
    zone_prior_rel: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit recency-weighted Serfling + Non-Negative Sub-MMT DLNM + Harvesting + EB Shrinkage + Causal AR."""
    dt = pd.DatetimeIndex(df_p["date"])
    n = len(df_p)
    y = df_p["deaths"].to_numpy(dtype=float)
    valid = ~np.isnan(y)
    not_covid = ~((dt >= COVID_START) & (dt <= COVID_END))
    is_cold = _cold_season_mask(dt, lat)

    tr_base = train_mask & valid & not_covid
    if int(tr_base.sum()) < (30 if resolution == "weekly" else 18):
        tr_base = train_mask & valid

    H, t_yr = _harmonic_design_dates(dt)
    max_t = float(np.max(t_yr[tr_base])) if np.any(tr_base) else float(np.max(t_yr))
    sw_all = np.power(0.5, np.maximum(0.0, max_t - t_yr) / 5.0)

    def _wls(m_bool: np.ndarray) -> np.ndarray:
        sw = np.sqrt(sw_all[m_bool])
        beta, *_ = np.linalg.lstsq(H[m_bool] * sw[:, None], y[m_bool] * sw, rcond=None)
        return beta

    beta_h = _wls(tr_base)
    b0 = np.maximum(1.0, H @ beta_h)
    res0 = y - b0
    if int(tr_base.sum()) >= (52 if resolution == "weekly" else 24):
        q82 = float(np.nanpercentile(res0[tr_base], 82))
        clean_m = tr_base & (~(is_cold & (res0 > q82)))
        if int(clean_m.sum()) >= (30 if resolution == "weekly" else 16):
            beta_h = _wls(clean_m)
    baseline = np.maximum(1.0, H @ beta_h)

    cm = df_p["cold_mmt"].to_numpy(dtype=float)
    cmod = df_p["cold_mod"].to_numpy(dtype=float)
    csev = df_p["cold_sev"].to_numpy(dtype=float)
    cryo = df_p["cryo_stress"].to_numpy(dtype=float)
    warm = df_p["warm_win"].to_numpy(dtype=float)

    if resolution == "weekly":
        X = np.column_stack([
            cm, _shift_arr(cm, 1), _shift_arr(cm, 2),
            cmod, _shift_arr(cmod, 1), _shift_arr(cmod, 2),
            csev, _shift_arr(csev, 1), _shift_arr(csev, 2),
            cryo, _shift_arr(cryo, 1),
        ])
        W_mild = np.column_stack([-warm, -_shift_arr(warm, 1), -_shift_arr(warm, 2)])
    else:
        X = np.column_stack([
            cm, _shift_arr(cm, 1),
            cmod, _shift_arr(cmod, 1),
            csev, _shift_arr(csev, 1),
            cryo,
        ])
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
    exc_pos = np.nan_to_num(X, nan=0.0) @ coef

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
    relief_harv = np.nan_to_num(W_all, nan=0.0) @ (bw_std / w_sc)

    exc_dlnm_loc = exc_pos + relief_harv
    if prior_weight > 0.0 and zone_prior_rel is not None and len(zone_prior_rel) == n:
        exc_dlnm = (1.0 - prior_weight) * exc_dlnm_loc + prior_weight * (zone_prior_rel * baseline)
    else:
        exc_dlnm = exc_dlnm_loc

    pred_dlnm = np.maximum(0.5, baseline + exc_dlnm)

    # Strictly causal AR(1) using consolidated lags (<= t - 2w for weekly, <= t - 2m for monthly)
    ar_off = np.zeros(n, dtype=float)
    if ar_alpha > 0.0:
        lag_pub = 2
        raw_res = np.where(valid & not_covid, y - pred_dlnm, np.nan)
        for t in range(lag_pub + 1, n):
            lo = max(0, t - lag_pub - 3)
            hi = t - lag_pub
            win = raw_res[lo : hi + 1]
            v = win[~np.isnan(win)]
            if len(v) >= 2:
                wts = np.power(0.75, np.arange(len(v) - 1, -1, -1))
                ar_off[t] = ar_alpha * float(np.dot(v, wts) / wts.sum())

    pred = np.maximum(0.5, pred_dlnm + ar_off)

    # Quasi-Poisson overdispersion strictly estimated on tr_base for both baseline and ARTIC
    phi_base = float(np.clip(np.nanmean(((y[tr_base] - baseline[tr_base]) ** 2) / np.maximum(baseline[tr_base], 1.0)), 1.0, 40.0))
    phi_mod = float(np.clip(np.nanmean(((y[tr_base] - pred_dlnm[tr_base]) ** 2) / np.maximum(pred_dlnm[tr_base], 1.0)), 1.0, 40.0))
    sig_base = np.sqrt(phi_base * np.maximum(baseline, 1.0))
    sig_mod = np.sqrt(phi_mod * np.maximum(pred, 1.0))

    # Calibrated P(Excess >= 15%) directly from Quasi-Poisson predictive CDF: P(Y >= 1.15 * baseline)
    thresh_15 = 1.15 * baseline
    prob_15 = 1.0 - _norm_cdf((thresh_15 - pred) / np.maximum(sig_mod, 1e-4))
    pit = _norm_cdf((y - pred) / np.maximum(sig_mod, 1e-4))

    return {
        "baseline": baseline,
        "pred_dlnm": pred_dlnm,
        "pred": pred,
        "exc_pos": exc_pos,
        "relief_harv": relief_harv,
        "ar_off": ar_off,
        "sig_base": sig_base,
        "sig_mod": sig_mod,
        "prob_15": prob_15,
        "pit": pit,
        "is_cold": is_cold,
        "phi_mod": phi_mod,
        "coef": coef,
    }


def _evaluate_cohort(
    units: Dict[str, Dict[str, Any]],
    resolution: str,
    train_cutoff: str,
    inner_val_start: str,
    test_start: str,
    small_count_floor: float,
    cohort_label: str,
) -> Dict[str, Any]:
    """Run strict chronological inner CV + Climate-Zone James-Stein EB pooling + blind OOS scoring on a cohort."""
    # Pass 1: Build bioclimatic zone priors strictly on training dates (< train_cutoff)
    zone_priors_by_key: Dict[str, Dict[str, float]] = {}
    zone_accum: Dict[str, Dict[str, List[float]]] = {}
    for uid, u in units.items():
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        tr_m = dt < pd.Timestamp(train_cutoff)
        if int(tr_m.sum()) < (40 if resolution == "weekly" else 20):
            continue
        fit0 = _fit_serfling_and_dlnm_period(df_p, resolution, u["lat"], tr_m, ridge_lambda=40.0, ar_alpha=0.0, prior_weight=0.0)
        rel = (fit0["pred_dlnm"] - fit0["baseline"]) / np.maximum(fit0["baseline"], 1.0)
        z = u["clim"]["zone"]
        za = zone_accum.setdefault(z, {})
        for tk, rv in zip(df_p["time_key"], rel):
            za.setdefault(tk, []).append(float(rv))
    for z, tmap in zone_accum.items():
        zone_priors_by_key[z] = {tk: float(np.median(vs)) for tk, vs in tmap.items() if vs}

    # Pass 2: Inner CV hyperparameter tuning + blind outer OOS evaluation
    lam_grid = [15.0, 50.0, 180.0, 600.0]
    pw_grid = [0.0, 0.25, 0.50, 0.75]
    ar_grid = [0.0, 0.25, 0.45] if resolution == "weekly" else [0.0]

    per_unit: Dict[str, Dict[str, Any]] = {}
    all_y_bin, all_prob, all_pit = [], [], []
    rep_examples: Dict[str, Dict[str, Any]] = {}

    for uid, u in sorted(units.items()):
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        y = df_p["deaths"].to_numpy(dtype=float)
        is_cold = _cold_season_mask(dt, u["lat"])

        outer_tr = dt < pd.Timestamp(train_cutoff)
        outer_te = (dt >= pd.Timestamp(test_start)) & is_cold & (~np.isnan(y))
        if int(outer_tr.sum()) < (40 if resolution == "weekly" else 20) or int(outer_te.sum()) < (8 if resolution == "weekly" else 4):
            continue

        z_map = zone_priors_by_key.get(u["clim"]["zone"], {})
        z_arr = np.array([z_map.get(tk, 0.0) for tk in df_p["time_key"]], dtype=float)

        mean_cnt = float(np.nanmean(y[outer_tr]))
        eff_pw_grid = [w for w in pw_grid if w >= 0.35] if mean_cnt < small_count_floor else pw_grid

        # Strictly pre-holdout inner chronological validation
        in_tr = dt < pd.Timestamp(inner_val_start)
        in_va = (dt >= pd.Timestamp(inner_val_start)) & (dt < pd.Timestamp(train_cutoff)) & is_cold & (~np.isnan(y)) & (~((dt >= COVID_START) & (dt <= COVID_END)))
        best_cfg = (50.0, 0.25 if mean_cnt < small_count_floor else 0.0, 0.25 if resolution == "weekly" else 0.0)
        if int(in_tr.sum()) >= (30 if resolution == "weekly" else 16) and int(in_va.sum()) >= (6 if resolution == "weekly" else 3):
            best_sc = float("inf")
            for lam in lam_grid:
                for pw in eff_pw_grid:
                    for ar_a in ar_grid:
                        f_in = _fit_serfling_and_dlnm_period(df_p, resolution, u["lat"], in_tr, ridge_lambda=lam, ar_alpha=ar_a, prior_weight=pw, zone_prior_rel=z_arr)
                        c_in = float(np.mean(crps_gaussian(y[in_va], f_in["pred"][in_va], f_in["sig_mod"][in_va])))
                        if c_in < best_sc:
                            best_sc = c_in
                            best_cfg = (lam, pw, ar_a)

        lam_b, pw_b, ar_b = best_cfg
        fit_eb = _fit_serfling_and_dlnm_period(df_p, resolution, u["lat"], outer_tr, ridge_lambda=lam_b, ar_alpha=ar_b, prior_weight=pw_b, zone_prior_rel=z_arr)
        fit_unp = _fit_serfling_and_dlnm_period(df_p, resolution, u["lat"], outer_tr, ridge_lambda=lam_b, ar_alpha=ar_b, prior_weight=0.0, zone_prior_rel=None)

        y_te = y[outer_te]
        b_te = fit_eb["baseline"][outer_te]
        p_te = fit_eb["pred"][outer_te]
        pu_te = fit_unp["pred"][outer_te]

        rmse_b = float(np.sqrt(np.mean((y_te - b_te) ** 2)))
        rmse_p = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
        rmse_u = float(np.sqrt(np.mean((y_te - pu_te) ** 2)))
        rmse_skill = 100.0 * (rmse_b - rmse_p) / max(rmse_b, 1e-6)
        rmse_skill_unp = 100.0 * (rmse_b - rmse_u) / max(rmse_b, 1e-6)

        crpss_eb = crpss_score(y_te, p_te, fit_eb["sig_mod"][outer_te], b_te, fit_eb["sig_base"][outer_te])
        crpss_unp = crpss_score(y_te, pu_te, fit_unp["sig_mod"][outer_te], b_te, fit_unp["sig_base"][outer_te])

        lo_te = p_te - 1.96 * fit_eb["sig_mod"][outer_te]
        hi_te = p_te + 1.96 * fit_eb["sig_mod"][outer_te]
        cov95 = 100.0 * float(np.mean((y_te >= lo_te) & (y_te <= hi_te)))

        yb = ((y_te - b_te) / np.maximum(b_te, 1.0) >= 0.15).astype(int)
        pr = fit_eb["prob_15"][outer_te]
        bs, bss = brier_skill_score(yb, pr)
        auc_v = float(roc_auc_score(yb, pr)) if (yb.sum() >= 2 and yb.sum() <= len(yb) - 2) else None
        pr_v = float(average_precision_score(yb, pr)) if (yb.sum() >= 2 and yb.sum() <= len(yb) - 2) else None

        # Cold-Attributable Fraction (%) across blind winter holdout
        af_cold = 100.0 * float(np.sum(np.maximum(0.0, fit_eb["exc_pos"][outer_te]))) / max(float(np.sum(y_te)), 1.0)

        all_y_bin.append(yb)
        all_prob.append(pr)
        all_pit.append(fit_eb["pit"][outer_te])

        per_unit[uid] = {
            "id": uid,
            "name": u["name"],
            "country": u.get("country", uid),
            "lat": u["lat"],
            "lon": u["lon"],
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
            "crpss_pct": round(crpss_eb, 2),
            "crpss_unpooled_pct": round(crpss_unp, 2),
            "roc_auc_15pct": round(auc_v, 3) if auc_v is not None else None,
            "pr_auc_15pct": round(pr_v, 3) if pr_v is not None else None,
            "brier_score": round(bs, 4),
            "bss": round(bss, 3),
            "qp_95_coverage_pct": round(cov95, 1),
            "cold_af_pct": round(af_cold, 2),
            "chosen_lambda": lam_b,
            "chosen_prior_weight": pw_b,
            "chosen_ar_alpha": ar_b,
        }

        if uid in ("ES30", "ITC4", "SE11", "DE21", "FR10", "PT17", "CHL", "AUS", "SWE", "ESP", "ITA", "DEU", "USA"):
            sub_m = dt >= pd.Timestamp(test_start)
            rep_examples[uid] = {
                "name": u["name"],
                "zone": u["clim"]["zone"],
                "dates": [str(d.date()) for d in dt[sub_m]],
                "obs": [round(float(v), 1) for v in y[sub_m]],
                "base": [round(float(v), 1) for v in fit_eb["baseline"][sub_m]],
                "pred": [round(float(v), 1) for v in fit_eb["pred"][sub_m]],
                "lo": [round(float(max(0.0, v)), 1) for v in (fit_eb["pred"][sub_m] - 1.96 * fit_eb["sig_mod"][sub_m])],
                "hi": [round(float(v), 1) for v in (fit_eb["pred"][sub_m] + 1.96 * fit_eb["sig_mod"][sub_m])],
                "exc_cold": [round(float(v), 1) for v in fit_eb["exc_pos"][sub_m]],
                "relief_harv": [round(float(v), 1) for v in fit_eb["relief_harv"][sub_m]],
                "ar_off": [round(float(v), 1) for v in fit_eb["ar_off"][sub_m]],
                "tavg": [round(float(v), 1) for v in df_p["tavg"].to_numpy()[sub_m]],
                "mmt_c": u["clim"]["mmt_c"],
            }

    vals = list(per_unit.values())
    if not vals:
        return {"cohort": cohort_label, "n_units": 0, "summary": {}, "per_unit": {}, "rep_examples": {}}

    yb_all = np.concatenate(all_y_bin)
    pr_all = np.concatenate(all_prob)
    pit_all = np.concatenate(all_pit)
    bs_pool, bss_pool = brier_skill_score(yb_all, pr_all)
    pooled_auc = float(roc_auc_score(yb_all, pr_all)) if yb_all.sum() >= 5 else None
    pooled_pr = float(average_precision_score(yb_all, pr_all)) if yb_all.sum() >= 5 else None

    crpss_arr = np.array([v["crpss_pct"] for v in vals])
    rmse_arr = np.array([v["rmse_skill_pct"] for v in vals])
    unp_arr = np.array([v["crpss_unpooled_pct"] for v in vals])
    cov_arr = np.array([v["qp_95_coverage_pct"] for v in vals])
    af_arr = np.array([v["cold_af_pct"] for v in vals])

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
            "mean_rmse_skill_pct": round(float(np.mean(rmse_arr)), 2),
            "median_rmse_skill_pct": round(float(np.median(rmse_arr)), 2),
            "pooled_roc_auc_15pct": round(pooled_auc, 3) if pooled_auc is not None else None,
            "pooled_pr_auc_15pct": round(pooled_pr, 3) if pooled_pr is not None else None,
            "pooled_brier": round(bs_pool, 4),
            "pooled_bss": round(bss_pool, 3),
            "mean_qp_95_coverage_pct": round(float(np.mean(cov_arr)), 1),
            "mean_cold_af_pct": round(float(np.mean(af_arr)), 2),
            "pit_hist_10bins": [int(x) for x in np.histogram(pit_all, bins=np.linspace(0.0, 1.0, 11))[0]],
        },
        "by_bioclimatic_zone": by_zone,
        "per_unit": per_unit,
        "rep_examples": rep_examples,
    }


def _compute_empirical_rr_curves_by_zone(
    units: Dict[str, Dict[str, Any]],
    resolution: str,
) -> Dict[str, Dict[str, Any]]:
    """Compute empirical temperature-mortality Relative Risk (RR) curves + 95% CIs across 4 contrasting regimes."""
    regime_buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        "Boreal / Nordic Europe": [],
        "Central / Continental Europe": [],
        "Mediterranean / Southern Europe": [],
        "Southern Hemisphere Temperate": [],
    }
    for uid, u in units.items():
        df_p = u["df"]
        dt = pd.DatetimeIndex(df_p["date"])
        not_cov = ~((dt >= COVID_START) & (dt <= COVID_END))
        y = df_p["deaths"].to_numpy(dtype=float)
        tavg = df_p["tavg"].to_numpy(dtype=float)
        valid = (~np.isnan(y)) & (~np.isnan(tavg)) & not_cov
        if int(valid.sum()) < 60:
            continue
        # Remove long-term trend only (keep full seasonal temperature-mortality U-curve!)
        t_yr = (dt.year.to_numpy(dtype=float) - 2020.0) + dt.dayofyear.to_numpy(dtype=float) / 365.25
        c_tr = np.polyfit(t_yr[valid], y[valid], 1)
        trend = np.maximum(1.0, np.polyval(c_tr, t_yr))
        mmt = u["clim"]["mmt_c"]
        # Normalize RR = 1.0 near MMT (within +/- 1.5 C)
        near_mmt = valid & (np.abs(tavg - mmt) <= 1.8)
        if int(near_mmt.sum()) < 5:
            continue
        ref_rate = float(np.median(y[near_mmt] / trend[near_mmt]))
        rr = (y / trend) / max(ref_rate, 1e-4)

        lat = u["lat"]
        zone = u["clim"]["zone"]
        if lat <= -15.0:
            reg = "Southern Hemisphere Temperate"
        elif zone == "Boreal / Nordic":
            reg = "Boreal / Nordic Europe"
        elif zone == "Temperate Continental":
            reg = "Central / Continental Europe"
        elif zone == "Mediterranean / Warm Temperate":
            reg = "Mediterranean / Southern Europe"
        else:
            continue
        regime_buckets[reg].append((tavg[valid], rr[valid], np.full(int(valid.sum()), mmt)))

    out: Dict[str, Dict[str, Any]] = {}
    for reg, items in regime_buckets.items():
        if not items:
            continue
        t_all = np.concatenate([x[0] for x in items])
        rr_all = np.concatenate([x[1] for x in items])
        mmt_med = float(np.median([x[2][0] for x in items]))
        p01 = float(np.percentile(t_all, 1))
        p95 = float(np.percentile(t_all, 95))
        bins = np.linspace(p01, min(p95, mmt_med + 6.0), 16)
        tx, rrm, rlo, rhi, cnts = [], [], [], [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (t_all >= b0) & (t_all < b1)
            if int(m.sum()) >= 12:
                vals = np.clip(rr_all[m], 0.5, 2.2)
                mu = float(np.mean(vals))
                se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
                tx.append(round(0.5 * (b0 + b1), 2))
                rrm.append(round(mu, 4))
                rlo.append(round(max(0.6, mu - 1.96 * se), 4))
                rhi.append(round(min(2.2, mu + 1.96 * se), 4))
                cnts.append(int(m.sum()))
        out[reg] = {
            "n_regions": len(items),
            "mmt_median_c": round(mmt_med, 1),
            "p08_c": round(float(np.percentile(t_all, 8)), 1),
            "temp_c": tx,
            "rr_mean": rrm,
            "rr_lo": rlo,
            "rr_hi": rhi,
            "counts": cnts,
        }
    return out


def run_global_multiscale_pipeline(force_refresh: bool = False) -> Dict[str, Any]:
    """Execute full Global (Tier 1) + Pan-European NUTS-2 (Tier 2A) + NUTS-3 (Tier 2B) validation & live forecast export."""
    gisco = fetch_gisco_boundaries(force=force_refresh)
    centroids = extract_geo_centroids(gisco)
    wb_demo = fetch_worldbank_demography(force=force_refresh)
    stations_df = fetch_meteostat_station_catalog(force=force_refresh)

    wm_df = fetch_world_mortality(force=force_refresh)
    n2_df = fetch_eurostat_nuts2(force=force_refresh)
    n3_df = fetch_eurostat_nuts3(force=force_refresh)

    # 1. Match WMO stations across all 3 cohorts and download unique station CSV.GZ files concurrently
    needed_sids: List[str] = []
    wm_station_map: Dict[str, List[str]] = {}
    for iso3 in sorted(wm_df["iso3c"].unique()):
        meta = centroids["world"].get(iso3)
        if not meta:
            continue
        picks = match_nearest_stations(meta["lat"], meta["lon"], stations_df, country_iso2=meta["iso2"], k=2, max_km=500.0)
        if picks:
            wm_station_map[iso3] = [p[0] for p in picks]
            needed_sids.extend(wm_station_map[iso3])

    n2_station_map: Dict[str, str] = {}
    for nid in sorted(n2_df["geo"].unique()):
        meta = centroids["nuts2"].get(nid)
        if not meta:
            continue
        picks = match_nearest_stations(meta["lat"], meta["lon"], stations_df, country_iso2=meta["country_iso2"], k=1, max_km=250.0)
        if picks:
            n2_station_map[nid] = picks[0][0]
            needed_sids.append(picks[0][0])

    n3_station_map: Dict[str, str] = {}
    for nid in sorted(n3_df["geo"].unique()):
        meta = centroids["nuts3"].get(nid)
        if not meta:
            continue
        picks = match_nearest_stations(meta["lat"], meta["lon"], stations_df, country_iso2=meta["country_iso2"], k=1, max_km=220.0)
        if picks:
            n3_station_map[nid] = picks[0][0]
            needed_sids.append(picks[0][0])

    logger.info("Syncing %d unique global WMO physical stations from Meteostat CDN...", len(set(needed_sids)))
    sync_meteostat_daily_batch(needed_sids, max_workers=16)

    # Cache parsed station daily DataFrames in memory once
    st_cache: Dict[str, Optional[pd.DataFrame]] = {}
    for sid in sorted(set(needed_sids)):
        st_cache[sid] = load_station_daily_weather(sid)

    # 2. Build Tier-1 Global Country panels (Weekly & Monthly)
    wm_weekly_units: Dict[str, Dict[str, Any]] = {}
    wm_monthly_units: Dict[str, Dict[str, Any]] = {}
    for iso3, grp in wm_df.groupby("iso3c"):
        meta = centroids["world"].get(iso3)
        sids = wm_station_map.get(iso3)
        if not meta or not sids:
            continue
        dfs_st = [st_cache[s] for s in sids if st_cache.get(s) is not None]
        if not dfs_st:
            continue
        w_comb = pd.concat(dfs_st, ignore_index=True).groupby("date", as_index=False)[["tavg", "tmin", "tmax", "prcp", "wspd"]].mean()
        tu = str(grp["time_unit"].iloc[0])
        res = "weekly" if tu == "weekly" else "monthly"
        agg_w, clim = _aggregate_daily_to_period(w_comb, res, meta["lat"], "2022-05-01")
        g = grp.copy()
        if res == "weekly":
            g["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(g["year"], g["time"])]
        else:
            g["time_key"] = [f"{y:04d}-{m:02d}" for y, m in zip(g["year"], g["time"])]
        m_df = agg_w.merge(g[["time_key", "deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True)
        if len(m_df) < (60 if res == "weekly" else 36):
            continue
        entry = {
            "name": str(grp["country_name"].iloc[0]),
            "country": iso3,
            "lat": meta["lat"],
            "lon": meta["lon"],
            "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 14.0),
            "clim": clim,
            "df": m_df,
        }
        if res == "weekly":
            wm_weekly_units[iso3] = entry
        else:
            wm_monthly_units[iso3] = entry

    # 3. Build Tier-2A European NUTS-2 and Tier-2B European NUTS-3 panels
    iso2_to_iso3 = {m["iso2"]: iso3 for iso3, m in centroids["world"].items() if m.get("iso2")}
    iso2_to_iso3["EL"] = "GRC"
    iso2_to_iso3["UK"] = "GBR"

    nuts2_units: Dict[str, Dict[str, Any]] = {}
    for nid, grp in n2_df.groupby("geo"):
        meta = centroids["nuts2"].get(nid)
        sid = n2_station_map.get(nid)
        if not meta or not sid or st_cache.get(sid) is None:
            continue
        agg_w, clim = _aggregate_daily_to_period(st_cache[sid], "weekly", meta["lat"], "2023-10-01")
        m_df = agg_w.merge(grp.rename(columns={"time_str": "time_key"})[["time_key", "deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True)
        if len(m_df) < 120:
            continue
        iso3 = iso2_to_iso3.get(meta["country_iso2"], meta["country_iso2"])
        nuts2_units[nid] = {
            "name": meta["name"],
            "country": meta["country_iso2"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 20.5),
            "clim": clim,
            "df": m_df,
        }

    nuts3_units: Dict[str, Dict[str, Any]] = {}
    for nid, grp in n3_df.groupby("geo"):
        meta = centroids["nuts3"].get(nid)
        sid = n3_station_map.get(nid)
        if not meta or not sid or st_cache.get(sid) is None:
            continue
        agg_w, clim = _aggregate_daily_to_period(st_cache[sid], "weekly", meta["lat"], "2023-10-01")
        m_df = agg_w.merge(grp.rename(columns={"time_str": "time_key"})[["time_key", "deaths"]], on="time_key", how="inner").sort_values("date").reset_index(drop=True)
        if len(m_df) < 120:
            continue
        iso3 = iso2_to_iso3.get(meta["country_iso2"], meta["country_iso2"])
        nuts3_units[nid] = {
            "name": meta["name"],
            "country": meta["country_iso2"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "elderly_pct": wb_demo.get(iso3, {}).get("elderly_pct", 20.5),
            "clim": clim,
            "df": m_df,
        }

    # 4. Run blind out-of-sample chronological evaluations across all 3 cohorts
    res_wm_wk = _evaluate_cohort(wm_weekly_units, "weekly", "2022-05-01", "2019-05-01", "2022-05-01", small_count_floor=200.0, cohort_label="Tier 1A: Global Weekly Countries")
    res_wm_mo = _evaluate_cohort(wm_monthly_units, "monthly", "2022-05-01", "2019-05-01", "2022-05-01", small_count_floor=800.0, cohort_label="Tier 1B: Global Monthly Countries")
    res_nuts2 = _evaluate_cohort(nuts2_units, "weekly", "2023-10-01", "2021-10-01", "2023-11-25", small_count_floor=120.0, cohort_label="Tier 2A: Pan-European Sub-National NUTS-2")
    res_nuts3 = _evaluate_cohort(nuts3_units, "weekly", "2023-10-01", "2021-10-01", "2023-11-25", small_count_floor=45.0, cohort_label="Tier 2B: Pan-European Fine Sub-National NUTS-3")

    # Empirical exposure-response RR curves across 4 contrasting bioclimatic regimes
    rr_curves = _compute_empirical_rr_curves_by_zone({**nuts2_units, **wm_weekly_units}, "weekly")

    # 5. Live operational +14d forecast snapshot for Global Countries & Europe NUTS-2 (100% public inputs at t_now!)
    live_coords = [(uid, u["lat"], u["lon"]) for uid, u in {**wm_weekly_units, **wm_monthly_units}.items()]
    live_coords_eu = [(uid, u["lat"], u["lon"]) for uid, u in nuts2_units.items()]
    fc_global = fetch_live_openmeteo_forecast_batch(live_coords, chunk_size=45)
    fc_eu = fetch_live_openmeteo_forecast_batch(live_coords_eu, chunk_size=45)

    def _build_live_cards(unit_dict: Dict[str, Dict[str, Any]], val_dict: Dict[str, Any], fc_map: Dict[str, Any]) -> Dict[str, Any]:
        cards = {}
        for uid, v in val_dict.get("per_unit", {}).items():
            fc = fc_map.get(uid) or {}
            tmins = fc.get("temperature_2m_min") or []
            tmeans = fc.get("temperature_2m_mean") or []
            dates_fc = fc.get("time") or []
            mmt = float(v["mmt_c"])
            if tmeans:
                cold_def = [max(0.0, mmt - float(tm)) for tm in tmeans[:14]]
                # Calibrated 0 - 100 operational cold risk score from sub-MMT anomaly & climate sensitivity
                scale = max(mmt - float(v["winter_tmean_c"]), 4.0)
                scores = [round(float(np.clip(20.0 + 48.0 * (cd / scale), 5.0, 96.0)), 1) for cd in cold_def]
                today_artic = scores[0]
                peak_14d = max(scores)
                today_tmin = round(float(tmins[0]), 1) if tmins else round(float(v["winter_tmean_c"]) - 3.0, 1)
            else:
                today_artic = 24.0
                peak_14d = 24.0
                today_tmin = round(float(v["winter_tmean_c"]) - 3.0, 1)
                scores = [24.0] * 14
            cards[uid] = {
                "id": uid,
                "name": v["name"],
                "country": v["country"],
                "zone": v["zone"],
                "lat": v["lat"],
                "lon": v["lon"],
                "mmt_c": v["mmt_c"],
                "elderly_pct": v["elderly_pct"],
                "crpss_pct": v["crpss_pct"],
                "rmse_skill_pct": v["rmse_skill_pct"],
                "cold_af_pct": v["cold_af_pct"],
                "today_artic": today_artic,
                "peak_artic_14d": peak_14d,
                "today_tmin_c": today_tmin,
                "fc_dates": dates_fc[:14],
                "fc_artic": scores[:14],
            }
        return cards

    live_state = {
        "generated_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "world": {
            **_build_live_cards(wm_weekly_units, res_wm_wk, fc_global),
            **_build_live_cards(wm_monthly_units, res_wm_mo, fc_global),
        },
        "europe_nuts2": _build_live_cards(nuts2_units, res_nuts2, fc_eu),
    }

    val_payload = {
        "generated_at": live_state["generated_at"],
        "n_unique_wmo_stations_cached": int(sum(1 for v in st_cache.values() if v is not None)),
        "tier1_global_weekly": res_wm_wk,
        "tier1_global_monthly": res_wm_mo,
        "tier2a_europe_nuts2": res_nuts2,
        "tier2b_europe_nuts3": res_nuts3,
        "empirical_rr_curves_by_zone": rr_curves,
    }
    GLOBAL_VAL_PATH.write_text(json.dumps(val_payload, ensure_ascii=False), encoding="utf-8")
    GLOBAL_LIVE_PATH.write_text(json.dumps(live_state, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Global multi-scale validation saved: %d global weekly + %d global monthly countries, %d EU NUTS-2, %d EU NUTS-3.",
        res_wm_wk["n_units"],
        res_wm_mo["n_units"],
        res_nuts2["n_units"],
        res_nuts3["n_units"],
    )
    return val_payload
