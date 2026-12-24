"""National Serfling + Multi-Strata Bilateral Orthogonal DLNM & Calibrated ARTIC v4.4 (0 - 100) Engine.

Models all 41 Portuguese Health Regions (39 Mainland ULS + SRS Acores + SESARAM Madeira),
all 20 Districts/Autonomous Regions, and downscales risk onto all 308 CAOP 2025 Municipalities.
Features:
- Elderly-population-weighted municipal exposure integral (308 municipalities -> 41 ULS, 20 Districts & Mainland Prior)
- Stage 1 Orthogonal Pure-Cold Gasparrini MMT Cross-Basis (P68/P25/P08, biological lags 2 - 17d) -> ARTIC-Frio
- Stage 2 Bilateral Multi-Hazard DLNM (11-var biometeo + Sub-MMT P68 cool lags, CAMS PM2.5/NO2 P80,
  trailing-365d centered 24/7 Hospital ED CSH surge + CSP, orthogonal mild-winter protective relief &
  post-peak frailty harvesting depletion at lags 18 - 35d)
- Automatic Clinical-Feed Availability & Meteo-DLNM Failover Gate (pre-2016 backtests & live API outages)
- Separate Empirical-Bayes Structural Holiday Baseline (Dec 23 - Jan 10) for counts without distorting ARTIC
- De-censored C1-smooth affine off-peak + crisis-tail calibrated ARTIC (0 - 100) & P(Excess >= 15%)
- 4 Operational Strata: ARTIC Global (TC), ARTIC 65+ (Elderly), ARTIC C&R (Natural/Cardiorespiratory), ARTIC-Frio
- Heteroscedastic Quasi-Poisson 95% prediction intervals.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from artic_pt.config import (
    ARTIC_CRITICO,
    ARTIC_ELEVADO,
    ARTIC_MODERADO,
    DATA_CACHE_DIR,
    DATA_GEO_DIR,
    MACRO_TO_SNS_FLU_REGION,
    PHENOMENON_HAZARD_BONUS,
    PHENOMENON_LABELS,
    SYNOPTIC_ANCHORS,
    pt_sort_key,
)
from artic_pt.data.db import assign_winter_season, get_connection, utc_now_iso

MODEL_STATE_PATH = DATA_CACHE_DIR / "national_model_state.json"

COVID_EXCLUDE_WINDOWS = [
    ("2020-11-01", "2021-03-15"),
    ("2021-12-20", "2022-02-28"),
]


def load_national_metadata() -> Dict[str, Any]:
    path = DATA_GEO_DIR / "national_metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def detect_provisional_sico_mask(dates: List[str], uls_piv: pd.DataFrame) -> Tuple[np.ndarray, str]:
    """Identify right-censored provisional SICO registration days (D-1, D-0 or <78% recent median)."""
    n = len(dates)
    is_prov = np.zeros(n, dtype=bool)
    if uls_piv.empty:
        return is_prov, dates[-1] if dates else ""

    nat_sum = uls_piv.sum(axis=1, min_count=1).to_numpy(dtype=float)
    obs_idx = np.where(~np.isnan(nat_sum) & (nat_sum > 0))[0]
    if len(obs_idx) < 20:
        return is_prov, dates[int(obs_idx[-1])] if len(obs_idx) else ""

    for idx in obs_idx[-2:]:
        is_prov[int(idx)] = True

    ref_slice = obs_idx[-19:-5] if len(obs_idx) >= 19 else obs_idx[:-2]
    med14 = float(np.nanmedian(nat_sum[ref_slice])) if len(ref_slice) else 0.0
    if med14 > 0:
        for idx in obs_idx[-5:]:
            if nat_sum[int(idx)] < 0.78 * med14:
                is_prov[int(idx)] = True

    cons_idx = np.where((~np.isnan(nat_sum)) & (nat_sum > 0) & (~is_prov))[0]
    cutoff = dates[int(cons_idx[-1])] if len(cons_idx) else dates[int(obs_idx[-1])]
    return is_prov, cutoff


def classify_phenomenon(
    tmin: np.ndarray,
    tmax: np.ndarray,
    tapp_min: np.ndarray,
    precip: np.ndarray,
    wind: np.ndarray,
    rh: np.ndarray,
    elev_m: float,
) -> np.ndarray:
    """Classify dominant winter meteorological phenomenon code (0..5)."""
    n = len(tmin)
    codes = np.zeros(n, dtype=int)
    diurnal = tmax - tmin
    wind_chill_drop = tmin - tapp_min

    wet_cold = (precip >= 4.0) & (tmin <= 7.5) & (rh >= 82.0)
    codes[wet_cold] = 1

    wind_chill = (wind_chill_drop >= 3.0) & (tapp_min <= 6.5)
    codes[wind_chill] = 2

    inversion = (diurnal >= 11.5) & (tmin <= 3.5) & (wind < 16.0)
    codes[inversion] = 3

    frost = (tmin <= 0.2) & (wind < 20.0)
    codes[frost] = 4

    snow_ice = (tmin <= 0.8) & (precip >= 1.0) & (elev_m >= 480.0)
    codes[snow_ice] = 5
    return codes


def _forward_3d_burden(arr: np.ndarray) -> np.ndarray:
    """Strictly causal forward-aware [t, t+1, t+2] expected hazard burden (0.45*e[t] + 0.35*e[t+1] + 0.20*e[t+2])."""
    n = len(arr)
    if n == 0:
        return arr.copy()
    e0 = np.maximum(0.0, arr)
    e1 = np.empty_like(e0)
    e2 = np.empty_like(e0)
    e1[:-1] = e0[1:]
    e1[-1] = e0[-1]
    if n >= 2:
        e2[:-2] = e0[2:]
        e2[-2:] = e0[-1]
    else:
        e2[:] = e0[-1]
    return 0.45 * e0 + 0.35 * e1 + 0.20 * e2


def _forward_3d_signed(arr: np.ndarray) -> np.ndarray:
    """Strictly causal signed forward [t, t+1, t+2] expected excess/deficit (0.45*e[t] + 0.35*e[t+1] + 0.20*e[t+2])."""
    n = len(arr)
    if n == 0:
        return arr.copy()
    e0 = np.asarray(arr, dtype=float)
    e1 = np.empty_like(e0)
    e2 = np.empty_like(e0)
    e1[:-1] = e0[1:]
    e1[-1] = e0[-1]
    if n >= 2:
        e2[:-2] = e0[2:]
        e2[-2:] = e0[-1]
    else:
        e2[:] = e0[-1]
    return 0.45 * e0 + 0.35 * e1 + 0.20 * e2


def compute_artic_score(
    pred_excess: np.ndarray,
    baseline: np.ndarray,
    sigma_r: float,
    tmin_c: np.ndarray,
    p25_cold: float,
    p08_cold: float,
    phenom_code: np.ndarray,
    elderly_pct: float = 23.0,
    cal_mask: Optional[np.ndarray] = None,
    knots: Optional[Tuple[float, float, float, float]] = None,
    use_forward_window: bool = True,
    signed_subfloor: bool = False,
    meteo_weight: float = 0.06,
    p68_cold: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    """Compute empirically calibrated composite ARTIC (0 - 100) risk index.

    In v4.1 (signed_subfloor=True), preserves signed forward [t, t+1, t+2] expected excess/deficit
    with a C1-smooth affine off-peak calibration (P50->24, P90->60, smooth tanh cushion below 6)
    and operational crisis tail (P90->60, P97.5->80, smooth saturation toward 99).
    """
    elderly_vuln = float(np.clip(elderly_pct / 23.0, 0.90, 1.18))
    phen_raw = np.vectorize(lambda c: PHENOMENON_HAZARD_BONUS.get(int(c), 0.0))(phenom_code)
    phen_lagged = 0.40 * phen_raw + 0.60 * _build_lag_block(phen_raw, 1, 6)

    if signed_subfloor:
        if use_forward_window:
            exc_3d = _forward_3d_signed(pred_excess)
        else:
            exc_3d = pd.Series(pred_excess).rolling(3, min_periods=1).mean().to_numpy(dtype=float)

        rel_exc = (100.0 * exc_3d / np.maximum(baseline, 0.8)) * elderly_vuln
        z_spell = exc_3d / max(0.38 * float(sigma_r), 0.35)

        if p68_cold is not None:
            cold_anom = (
                0.08 * (p68_cold - tmin_c)
                + 0.42 * np.maximum(0.0, p25_cold - tmin_c)
                + 0.65 * np.maximum(0.0, p08_cold - tmin_c)
            )
        else:
            cold_anom = (
                0.45 * np.maximum(0.0, p25_cold - tmin_c)
                + 0.65 * np.maximum(0.0, p08_cold - tmin_c)
            )
        cold_lagged = (
            0.55 * _build_lag_block(cold_anom, 2, 7)
            + 0.45 * _build_lag_block(cold_anom, 8, 15)
        )
        meteo_mem = cold_lagged + 0.40 * phen_lagged
        w_z = 0.76 - float(meteo_weight)
        raw_stress = np.nan_to_num(
            w_z * z_spell + 0.24 * (rel_exc / 10.0) + float(meteo_weight) * meteo_mem,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        if knots is None:
            ref = raw_stress[cal_mask] if (cal_mask is not None and int(cal_mask.sum()) >= 60) else raw_stress
            q50 = float(np.percentile(ref, 50))
            q90 = max(float(np.percentile(ref, 90)), q50 + 0.45)
            q975 = max(float(np.percentile(ref, 97.5)), q90 + 0.35)
            q78 = q50 + (11.0 / 36.0) * (q90 - q50)
            knots = (round(q50, 3), round(q78, 3), round(q90, 3), round(q975, 3))
        else:
            q50, q78, q90, q975 = knots
            q90 = max(q90, q50 + 0.45)
            q975 = max(q975, q90 + 0.35)

        lin_lo = 24.0 + 36.0 * (raw_stress - q50) / (q90 - q50)
        lo_val = np.where(lin_lo < 6.0, 6.0 - 5.0 * np.tanh((6.0 - lin_lo) / 5.0), lin_lo)
        hi_lin = 60.0 + 20.0 * (raw_stress - q90) / (q975 - q90)
        hi_val = np.where(hi_lin > 88.0, 88.0 + 11.0 * np.tanh((hi_lin - 88.0) / 11.0), hi_lin)
        out = np.where(raw_stress <= q90, lo_val, hi_val)
        artic = np.clip(np.round(out, 1), 0.0, 100.0)
        return artic, raw_stress, knots

    if use_forward_window:
        exc_3d = _forward_3d_burden(pred_excess)
    else:
        exc_3d = pd.Series(np.maximum(0.0, pred_excess)).rolling(3, min_periods=1).mean().to_numpy(dtype=float)

    rel_exc = (100.0 * exc_3d / np.maximum(baseline, 0.8)) * elderly_vuln
    z_spell = exc_3d / max(0.38 * float(sigma_r), 0.35)

    cold_anom = 0.45 * np.maximum(0.0, p25_cold - tmin_c) + 0.65 * np.maximum(0.0, p08_cold - tmin_c)
    cold_lagged = (
        0.55 * _build_lag_block(cold_anom, 2, 7)
        + 0.45 * _build_lag_block(cold_anom, 8, 15)
    )
    meteo_mem = cold_lagged + 0.40 * phen_lagged

    raw_stress = np.nan_to_num(
        0.70 * z_spell + 0.18 * (rel_exc / 10.0) + 0.12 * meteo_mem,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if knots is None:
        ref = raw_stress[cal_mask] if (cal_mask is not None and int(cal_mask.sum()) >= 60) else raw_stress
        p50 = float(np.percentile(ref, 50))
        p78 = float(np.percentile(ref, 78))
        p90 = float(np.percentile(ref, 90))
        p975 = float(np.percentile(ref, 97.5))
        q50 = max(p50, 0.22)
        q78 = max(p78, q50 + 0.28, 0.55)
        q90 = max(p90, q78 + 0.35, 1.05)
        q975 = max(p975, q90 + 0.45, 1.65)
        knots = (round(q50, 3), round(q78, 3), round(q90, 3), round(q975, 3))
    else:
        q50, q78, q90, q975 = knots

    xp = np.array([0.0, q50, q78, q90, q975, q975 * 1.45], dtype=float)
    fp = np.array([2.0, 22.0, 35.0, 60.0, 80.0, 98.0], dtype=float)
    artic = np.clip(np.round(np.interp(raw_stress, xp, fp), 1), 0.0, 100.0)
    return artic, raw_stress, knots


def _calibrate_excess15_probability(
    artic: np.ndarray,
    deaths: np.ndarray,
    baseline: np.ndarray,
    cal_mask: np.ndarray,
) -> np.ndarray:
    """Calibrate P(3-day excess mortality >= 15% | ARTIC) via 1D regularized logistic regression strictly on cal_mask."""
    n = len(artic)
    # Default smooth prior fallback
    default_prob = 100.0 / (1.0 + np.exp(-np.clip((artic - 60.0) / 11.0, -20.0, 20.0)))
    if int(cal_mask.sum()) < 80:
        return np.round(default_prob, 1)

    # Strictly mask deaths outside cal_mask before rolling so ZERO out-of-sample leakage occurs
    y_cal_only = np.where(cal_mask, deaths - baseline, np.nan)
    exc3 = pd.Series(y_cal_only).rolling(3, center=True, min_periods=1).mean().to_numpy(dtype=float)
    rel3 = 100.0 * exc3 / np.maximum(baseline, 0.8)
    y_bin = (rel3[cal_mask] >= 15.0).astype(float)
    if float(y_bin.sum()) < 4 or float(y_bin.sum()) > len(y_bin) - 4:
        return np.round(default_prob, 1)

    x_tr = (artic[cal_mask] - 50.0) / 20.0

    def _loss(params):
        b0, b1 = params
        z = np.clip(b0 + b1 * x_tr, -18.0, 18.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -np.mean(y_bin * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y_bin) * np.log(np.clip(1.0 - p, 1e-7, 1.0)))
        reg = 0.015 * ((b0 + 1.0) ** 2 + (b1 - 1.8) ** 2)
        return float(nll + reg)

    try:
        res = minimize(_loss, x0=np.array([-1.2, 1.8]), bounds=[(-6.0, 2.0), (0.6, 6.0)], method="L-BFGS-B")
        b0, b1 = float(res.x[0]), float(res.x[1])
        z_all = np.clip(b0 + b1 * ((artic - 50.0) / 20.0), -18.0, 18.0)
        prob_all = 100.0 / (1.0 + np.exp(-z_all))
        return np.round(np.clip(prob_all, 0.5, 99.5), 1)
    except Exception:
        return np.round(default_prob, 1)


def artic_to_level(val: float) -> int:
    if val >= ARTIC_CRITICO:
        return 3
    if val >= ARTIC_ELEVADO:
        return 2
    if val >= ARTIC_MODERADO:
        return 1
    return 0


def level_to_label(lvl: int) -> str:
    if lvl >= 3:
        return "Nivel 3 - Critico (Contingencia)"
    if lvl == 2:
        return "Nivel 2 - Elevado (Comunicado)"
    if lvl == 1:
        return "Nivel 1 - Moderado (Atencao)"
    return "Nivel 0 - Baixo (Rotina)"


def load_synoptic_weather_pivots(conn) -> Dict[str, Any]:
    df = pd.read_sql_query(
        """
        SELECT anchor, date, grid_elev_m, tmin_c, tmax_c, tapp_min_c,
               precip_mm, wind_max_kmh, rh_max_pct,
               tmean_c, tapp_mean_c, rh_mean_pct, solar_mj, pressure_hpa, abs_humidity_gm3,
               is_forecast
        FROM synoptic_weather_daily
        ORDER BY date, anchor
        """,
        conn,
    )
    if df.empty:
        raise RuntimeError("synoptic_weather_daily is empty. Run weather sync first.")

    anchors = sorted(df["anchor"].unique().tolist())
    dates = sorted(df["date"].unique().tolist())
    anchor_coords = np.array([SYNOPTIC_ANCHORS[a] for a in anchors], dtype=float)
    anchor_elevs = (
        df.groupby("anchor")["grid_elev_m"].median().reindex(anchors).fillna(150.0).to_numpy(dtype=float)
    )
    is_fc = df.groupby("date")["is_forecast"].max().reindex(dates).fillna(0).to_numpy(dtype=int)

    if df["tmean_c"].isna().any():
        df["tmean_c"] = df["tmean_c"].fillna(0.5 * (df["tmin_c"] + df["tmax_c"]))
    if df["tapp_mean_c"].isna().any():
        df["tapp_mean_c"] = df["tapp_mean_c"].fillna(df["tapp_min_c"] + 2.5)
    if df["rh_mean_pct"].isna().any():
        df["rh_mean_pct"] = df["rh_mean_pct"].fillna(df["rh_max_pct"] * 0.85)
    if df["pressure_hpa"].isna().any():
        df["pressure_hpa"] = df["pressure_hpa"].fillna(1013.25)
    if df["solar_mj"].isna().any():
        df["solar_mj"] = df["solar_mj"].fillna(10.0)
    if df["abs_humidity_gm3"].isna().any():
        tc = df["tmean_c"].to_numpy(dtype=float)
        rh_m = np.clip(df["rh_mean_pct"].to_numpy(dtype=float), 5.0, 100.0)
        es = 6.112 * np.exp((17.67 * tc) / np.maximum(tc + 243.5, 1.0))
        ah_calc = (es * rh_m * 2.1674) / np.maximum(273.15 + tc, 100.0)
        df["abs_humidity_gm3"] = df["abs_humidity_gm3"].fillna(pd.Series(ah_calc, index=df.index))

    all_cols = [
        "tmin_c",
        "tmax_c",
        "tapp_min_c",
        "precip_mm",
        "wind_max_kmh",
        "rh_max_pct",
        "tmean_c",
        "tapp_mean_c",
        "rh_mean_pct",
        "solar_mj",
        "pressure_hpa",
        "abs_humidity_gm3",
    ]
    mats = {}
    for col in all_cols:
        piv = df.pivot(index="date", columns="anchor", values=col).reindex(index=dates, columns=anchors)
        piv = piv.interpolate(limit_direction="both").bfill().ffill().fillna(0.0)
        mats[col] = np.nan_to_num(piv.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "dates": dates,
        "anchors": anchors,
        "anchor_lats": anchor_coords[:, 0],
        "anchor_lons": anchor_coords[:, 1],
        "anchor_elevs": anchor_elevs,
        "is_forecast": is_fc,
        "mats": mats,
    }


def load_air_quality_pivots(conn, dates: List[str]) -> Optional[Dict[str, Any]]:
    """Load CAMS/Open-Meteo daily PM2.5 and NO2 across 9 airshed anchors with AR(1)-damped forecast tail."""
    try:
        df = pd.read_sql_query(
            """
            SELECT anchor, date, pm25_mean, pm25_max, pm10_mean, no2_mean, o3_max
            FROM air_quality_daily
            ORDER BY date, anchor
            """,
            conn,
        )
    except Exception:
        return None
    if df.empty:
        return None

    anchors = sorted([a for a in df["anchor"].unique().tolist() if a in SYNOPTIC_ANCHORS])
    if not anchors:
        return None
    anchor_coords = np.array([SYNOPTIC_ANCHORS[a] for a in anchors], dtype=float)
    n = len(dates)
    idx = pd.Index(dates, name="date")

    mats = {}
    for col in ["pm25_mean", "no2_mean", "pm10_mean"]:
        piv = df.pivot(index="date", columns="anchor", values=col).reindex(index=idx, columns=anchors)
        arr = np.zeros((n, len(anchors)), dtype=float)
        for j, anc in enumerate(anchors):
            s = pd.to_numeric(piv[anc], errors="coerce").astype(float)
            med_val = float(s.median()) if s.notna().any() else 0.0
            s_interp = s.interpolate(limit=7).bfill()
            vals = s_interp.to_numpy(dtype=float)
            valid_idx = np.where(~np.isnan(vals))[0]
            if len(valid_idx):
                last_i = int(valid_idx[-1])
                last_v = float(vals[last_i])
                for t in range(last_i + 1, n):
                    lead = t - last_i
                    vals[t] = med_val + (last_v - med_val) * (0.80 ** lead)
            vals = np.nan_to_num(vals, nan=med_val, posinf=med_val, neginf=0.0)
            arr[:, j] = np.maximum(0.0, vals)
        mats[col] = arr

    return {
        "anchors": anchors,
        "anchor_lats": anchor_coords[:, 0],
        "anchor_lons": anchor_coords[:, 1],
        "mats": mats,
    }


def downscale_air_quality(
    lat: float,
    lon: float,
    aq_pivots: Optional[Dict[str, Any]],
    n_dates: int,
) -> Dict[str, np.ndarray]:
    if aq_pivots is None:
        return {
            "pm25_mean": np.zeros(n_dates, dtype=float),
            "no2_mean": np.zeros(n_dates, dtype=float),
            "pm10_mean": np.zeros(n_dates, dtype=float),
        }
    d_km = _haversine_km(lat, lon, aq_pivots["anchor_lats"], aq_pivots["anchor_lons"])
    w = np.exp(-0.5 * (d_km / 95.0) ** 2)
    if float(w.sum()) < 1e-9:
        w = np.zeros_like(d_km)
        w[int(np.argmin(d_km))] = 1.0
    else:
        w = w / w.sum()
    mats = aq_pivots["mats"]
    return {
        "pm25_mean": np.maximum(0.0, mats["pm25_mean"] @ w),
        "no2_mean": np.maximum(0.0, mats["no2_mean"] @ w),
        "pm10_mean": np.maximum(0.0, mats["pm10_mean"] @ w),
    }


def downscale_point_weather(
    lat: float,
    lon: float,
    elev_m: float,
    weather_pivots: Dict[str, Any],
    bias_c: float = 0.0,
    aq_pivots: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    d_km = _haversine_km(lat, lon, weather_pivots["anchor_lats"], weather_pivots["anchor_lons"])
    sigma_km = 70.0
    w = np.exp(-0.5 * (d_km / sigma_km) ** 2)
    if float(w.sum()) < 1e-9:
        w = np.zeros_like(d_km)
        w[int(np.argmin(d_km))] = 1.0
    else:
        w = w / w.sum()

    w_elev = float(np.dot(w, weather_pivots["anchor_elevs"]))
    lapse_delta = float(np.clip(-0.0062 * (elev_m - w_elev), -4.5, 2.5))

    mats = weather_pivots["mats"]
    tmin = mats["tmin_c"] @ w + lapse_delta + bias_c
    tmax = mats["tmax_c"] @ w + lapse_delta + 0.5 * bias_c
    tmean = mats["tmean_c"] @ w + lapse_delta + 0.75 * bias_c
    tapp_min = mats["tapp_min_c"] @ w + lapse_delta + bias_c
    precip = np.maximum(0.0, mats["precip_mm"] @ w)
    wind = np.maximum(0.0, mats["wind_max_kmh"] @ w)
    rh = np.clip(mats["rh_max_pct"] @ w, 10.0, 100.0)
    solar_mj = np.maximum(0.0, mats["solar_mj"] @ w)
    pressure_hpa = mats["pressure_hpa"] @ w
    abs_hum = np.maximum(0.5, mats["abs_humidity_gm3"] @ w)
    phenom = classify_phenomenon(tmin, tmax, tapp_min, precip, wind, rh, elev_m)

    aq = downscale_air_quality(lat, lon, aq_pivots, len(tmin))

    return {
        "tmin_c": tmin,
        "tmax_c": tmax,
        "tmean_c": tmean,
        "tapp_min_c": tapp_min,
        "precip_mm": precip,
        "wind_max_kmh": wind,
        "rh_max_pct": rh,
        "solar_mj": solar_mj,
        "pressure_hpa": pressure_hpa,
        "abs_humidity_gm3": abs_hum,
        "phenom_code": phenom,
        "pm25_mean": aq["pm25_mean"],
        "no2_mean": aq["no2_mean"],
        "pm10_mean": aq["pm10_mean"],
    }


def downscale_region_elderly_exposure(
    muns_list: List[Dict[str, Any]],
    fallback_lat: float,
    fallback_lon: float,
    fallback_elev: float,
    weather_pivots: Dict[str, Any],
    bias_c: float = 0.0,
    aq_pivots: Optional[Dict[str, Any]] = None,
    use_elderly_weights: bool = True,
    mun_weather_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, np.ndarray]:
    """Compute elderly-population-weighted municipal exposure integral across constituent municipalities."""
    if (not use_elderly_weights) or (not muns_list):
        return downscale_point_weather(
            fallback_lat, fallback_lon, fallback_elev, weather_pivots, bias_c=bias_c, aq_pivots=aq_pivots
        )

    ew = np.array(
        [max(1.0, float(m.get("pop", 1000.0)) * (float(m.get("elderly_pct", 22.0)) / 100.0)) for m in muns_list],
        dtype=float,
    )
    ew = ew / ew.sum()
    w_elev = float(np.dot(ew, [float(m.get("elev_m", fallback_elev)) for m in muns_list]))

    acc: Optional[Dict[str, np.ndarray]] = None
    for wt, m in zip(ew, muns_list):
        mkey = f"{m['name']}|{m['district']}"
        if mun_weather_cache is not None and mkey in mun_weather_cache:
            wm = mun_weather_cache[mkey]
        else:
            wm = downscale_point_weather(
                m["lat"], m["lon"], m["elev_m"], weather_pivots, bias_c=0.0, aq_pivots=aq_pivots
            )
            if mun_weather_cache is not None:
                mun_weather_cache[mkey] = wm

        if acc is None:
            acc = {k: wt * wm[k].astype(float) for k in wm if k != "phenom_code"}
        else:
            for k in acc:
                acc[k] += wt * wm[k].astype(float)

    assert acc is not None
    if bias_c != 0.0:
        acc["tmin_c"] = acc["tmin_c"] + bias_c
        acc["tapp_min_c"] = acc["tapp_min_c"] + bias_c
        acc["tmax_c"] = acc["tmax_c"] + 0.5 * bias_c
        acc["tmean_c"] = acc["tmean_c"] + 0.75 * bias_c

    acc["phenom_code"] = classify_phenomenon(
        acc["tmin_c"],
        acc["tmax_c"],
        acc["tapp_min_c"],
        acc["precip_mm"],
        acc["wind_max_kmh"],
        acc["rh_max_pct"],
        w_elev,
    )
    return acc


def compute_ipma_station_bias(conn, weather_pivots: Dict[str, Any], uls_meta: List[Dict[str, Any]]) -> Dict[str, float]:
    st_df = pd.read_sql_query(
        """
        SELECT station_id, uls, lat, lon, min_temp_24h_c, latest_temp_c
        FROM ipma_stations_live
        WHERE min_temp_24h_c IS NOT NULL AND min_temp_24h_c > -25 AND min_temp_24h_c < 45
        """,
        conn,
    )
    if st_df.empty:
        return {}

    is_fc = weather_pivots["is_forecast"]
    obs_idx = np.where(is_fc == 0)[0]
    ref_idx = int(obs_idx[-1]) if len(obs_idx) else len(weather_pivots["dates"]) - 1

    bias_map: Dict[str, float] = {}
    for u in uls_meta:
        uid = u["id"]
        sub = st_df[st_df["uls"] == uid]
        if sub.empty:
            dists = _haversine_km(u["lat"], u["lon"], st_df["lat"].to_numpy(), st_df["lon"].to_numpy())
            near = st_df[dists <= 60.0]
            if near.empty:
                continue
            obs_tmin = float(near["min_temp_24h_c"].median())
        else:
            obs_tmin = float(sub["min_temp_24h_c"].median())

        nwp_w = downscale_point_weather(u["lat"], u["lon"], u["elev_m"], weather_pivots, bias_c=0.0)
        nwp_tmin = float(nwp_w["tmin_c"][ref_idx])
        raw_bias = obs_tmin - nwp_tmin
        bias_map[uid] = round(float(np.clip(0.35 * raw_bias, -2.2, 2.2)), 2)
    return bias_map


def _ar1_damp_tail(series: pd.Series, phi: float = 0.92, clip_max: float = 400.0) -> np.ndarray:
    """Interpolate interior gaps (<=14d) and smoothly AR(1)-damp forecast tail instead of flat ffill."""
    s = pd.to_numeric(series, errors="coerce").astype(float).interpolate(limit=14)
    vals = s.to_numpy(dtype=float)
    valid_idx = np.where(~np.isnan(vals))[0]
    if len(valid_idx):
        last_i = int(valid_idx[-1])
        last_v = float(vals[last_i])
        for t in range(last_i + 1, len(vals)):
            vals[t] = last_v * (phi ** (t - last_i))
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    vals = pd.Series(vals).rolling(7, min_periods=1).mean().to_numpy(dtype=float)
    return np.clip(vals, 0.0, clip_max)


def _ar1_damp_tail_to_baseline(
    series: pd.Series, phi: float = 0.93, clip_max: float = 80.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate interior gaps (<=14d), compute causal trailing-365d median baseline,
    and smoothly AR(1)-damp missing forecast tail toward the trailing-365d baseline (not 0.0).
    """
    s = pd.to_numeric(series, errors="coerce").astype(float).interpolate(limit=14)
    raw_vals = s.to_numpy(dtype=float)
    base365 = pd.Series(raw_vals).rolling(365, min_periods=45).median().ffill().bfill().fillna(0.0).to_numpy(dtype=float)
    vals = raw_vals.copy()
    valid_idx = np.where(~np.isnan(vals))[0]
    if len(valid_idx):
        last_i = int(valid_idx[-1])
        last_v = float(vals[last_i])
        base_last = float(base365[last_i])
        for t in range(last_i + 1, len(vals)):
            vals[t] = base_last + (last_v - base_last) * (phi ** (t - last_i))
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    vals = pd.Series(vals).rolling(7, min_periods=1).mean().to_numpy(dtype=float)
    vals = np.clip(vals, 0.0, clip_max)
    return vals, base365


def load_regional_respiratory_series(conn, dates: List[str]) -> Dict[str, Dict[str, Any]]:
    """Load SNS CSP ILI, 24/7 Hospital ED (CSH) respiratory %, ED wait time, and ECDC ERVISS virology."""
    n = len(dates)
    idx = pd.Index(dates, name="date")
    dt = pd.to_datetime(dates)
    iso = dt.isocalendar()
    yw_keys = [f"{int(y)}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]

    erviss_arr = np.zeros(n, dtype=float)
    try:
        ev_df = pd.read_sql_query(
            "SELECT year_week, composite_viral_pct FROM virology_national_weekly ORDER BY year_week",
            conn,
        )
        if not ev_df.empty:
            ev_map = dict(zip(ev_df["year_week"], ev_df["composite_viral_pct"]))
            raw_ev = pd.Series([ev_map.get(k, np.nan) for k in yw_keys], index=idx, dtype=float)
            erviss_arr = _ar1_damp_tail(raw_ev, phi=0.95, clip_max=100.0)
    except Exception:
        pass

    df = pd.read_sql_query(
        "SELECT region, date, ili_equiv_index, ed_resp_pct, ed_wait_min FROM sns_flu_regional_daily ORDER BY date",
        conn,
    )
    out: Dict[str, Dict[str, Any]] = {}
    regions = ["Norte", "Centro", "LVT", "Alentejo", "Algarve", "Nacional"]
    if df.empty:
        for reg in regions:
            out[reg] = {
                "ili": np.zeros(n, dtype=float),
                "ed_resp_pct": np.zeros(n, dtype=float),
                "ed_anom": np.zeros(n, dtype=float),
                "ed_wait_min": np.zeros(n, dtype=float),
                "erviss_comp": erviss_arr.copy(),
                "clinical_avail": np.zeros(n, dtype=bool),
                "last_csp_date": "",
                "last_ed_date": "",
            }
        return out

    for reg in regions:
        sub = df[df["region"] == reg].set_index("date")
        raw_ili = (
            pd.to_numeric(sub["ili_equiv_index"].reindex(idx), errors="coerce")
            if "ili_equiv_index" in sub
            else pd.Series(np.nan, index=idx)
        )
        raw_ed = (
            pd.to_numeric(sub["ed_resp_pct"].reindex(idx), errors="coerce")
            if "ed_resp_pct" in sub
            else pd.Series(np.nan, index=idx)
        )
        has_raw = (raw_ili.notna() | raw_ed.notna()).astype(float)
        # True whenever a raw clinical observation occurred within the trailing 21 days (covers live + 14d forecast tail)
        clinical_avail = has_raw.rolling(22, min_periods=1).max().to_numpy(dtype=float) > 0.0
        last_csp_date = str(raw_ili.dropna().index[-1]) if raw_ili.notna().any() else ""
        last_ed_date = str(raw_ed.dropna().index[-1]) if raw_ed.notna().any() else ""

        ili = _ar1_damp_tail(raw_ili, phi=0.92, clip_max=400.0)
        ed_r, ed_base365 = _ar1_damp_tail_to_baseline(raw_ed, phi=0.93, clip_max=80.0)
        ed_w = _ar1_damp_tail(sub["ed_wait_min"].reindex(idx), phi=0.90, clip_max=600.0) if "ed_wait_min" in sub else np.zeros(n)
        # Strictly causal trailing 365-day rolling-median centered 24/7 Hospital ED respiratory surge
        ed_anom = np.maximum(0.0, ed_r - ed_base365)
        out[reg] = {
            "ili": ili,
            "ed_resp_pct": ed_r,
            "ed_anom": ed_anom,
            "ed_wait_min": ed_w,
            "erviss_comp": erviss_arr.copy(),
            "clinical_avail": clinical_avail,
            "last_csp_date": last_csp_date,
            "last_ed_date": last_ed_date,
        }
    return out


def load_regional_flu_series(conn, dates: List[str]) -> Dict[str, np.ndarray]:
    """Backward-compatible helper returning regional ILI series."""
    resp = load_regional_respiratory_series(conn, dates)
    return {reg: d["ili"] for reg, d in resp.items()}


def _harmonic_design(date_dt: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    doy = date_dt.dayofyear.to_numpy(dtype=float)
    t_yr = (date_dt.year.to_numpy(dtype=float) - 2020.0) + (doy / 365.25)
    w1 = 2.0 * np.pi * doy / 365.25
    w2 = 4.0 * np.pi * doy / 365.25
    H = np.column_stack([np.ones(len(doy)), t_yr, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    return H, t_yr


def _year_end_holiday_kernels(date_dt: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    """Two localized non-negative Gaussian kernels peaking around Jan 1 and Jan 8 (zero outside Dec 18 - Jan 20)."""
    doy = date_dt.dayofyear.to_numpy(dtype=float)
    d1 = ((doy - 1.0 + 182.625) % 365.25) - 182.625
    d2 = ((doy - 8.0 + 182.625) % 365.25) - 182.625
    return np.exp(-0.5 * (d1 / 4.5) ** 2), np.exp(-0.5 * (d2 / 6.0) ** 2)


def _build_lag_block(x: np.ndarray, lag_start: int, lag_end: int) -> np.ndarray:
    n = len(x)
    acc = np.zeros(n, dtype=float)
    cnt = lag_end - lag_start + 1
    for lag in range(lag_start, lag_end + 1):
        if lag == 0:
            acc += x
        else:
            acc[lag:] += x[:-lag]
            acc[:lag] += x[0]
    return acc / float(cnt)


def _build_tent_lag_basis(x: np.ndarray, knots: Tuple[int, ...] = (1, 3, 6, 11, 18)) -> List[np.ndarray]:
    """Smooth piecewise-linear (tent) distributed-lag basis functions over lags 0..max(knots)."""
    n = len(x)
    max_lag = int(knots[-1])
    m = len(knots)
    W = np.zeros((m, max_lag + 1), dtype=float)
    for lag in range(max_lag + 1):
        for j in range(m):
            if lag == knots[j]:
                W[j, lag] = 1.0
            elif j > 0 and knots[j - 1] < lag < knots[j]:
                W[j, lag] = (lag - knots[j - 1]) / float(knots[j] - knots[j - 1])
            elif j < m - 1 and knots[j] < lag < knots[j + 1]:
                W[j, lag] = (knots[j + 1] - lag) / float(knots[j + 1] - knots[j])
    row_sums = np.maximum(W.sum(axis=1, keepdims=True), 1.0)
    W = W / row_sums

    out: List[np.ndarray] = []
    for j in range(m):
        acc = np.zeros(n, dtype=float)
        for lag in range(max_lag + 1):
            w_jl = W[j, lag]
            if w_jl <= 0.0:
                continue
            if lag == 0:
                acc += w_jl * x
            else:
                acc[lag:] += w_jl * x[:-lag]
                acc[:lag] += w_jl * x[0]
        out.append(acc)
    return out


def compute_stage1_pure_cold(
    dates: List[str],
    deaths: np.ndarray,
    w: Dict[str, np.ndarray],
    flu: np.ndarray,
    H: np.ndarray,
    beta_h: np.ndarray,
    baseline: np.ndarray,
    sigma_r: float,
    base_mask: np.ndarray,
    is_winter_m: np.ndarray,
    elderly_pct: float = 23.0,
    nat_stage1_rel: Optional[np.ndarray] = None,
    stage1_prior_weight: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Stage 1 Orthogonal Pure-Cold Gasparrini MMT Cross-Basis (lags 2 - 17d, expurgated of flu peaks)."""
    dt = pd.to_datetime(dates)
    months = dt.month.to_numpy()
    n = len(dates)

    tmin = w["tmin_c"]
    tmax = w["tmax_c"]
    tmean = w.get("tmean_c", 0.5 * (tmin + tmax))
    tapp = w["tapp_min_c"]
    abs_hum = w.get("abs_humidity_gm3", np.full(n, 8.0))

    hm = base_mask if int(base_mask.sum()) >= 120 else np.ones(n, dtype=bool)
    p68 = float(np.percentile(tmin[hm], 68))
    p25 = float(np.percentile(tmin[hm], 25))
    p08 = min(float(np.percentile(tmin[hm], 8)), p25 - 1.5)
    p68_tm = float(np.percentile(tmean[hm], 68))
    p25_ah = float(np.percentile(abs_hum[hm], 25))

    c_mmt = np.maximum(0.0, p68 - tmin)
    c_mod = np.maximum(0.0, p25 - tmin)
    c_sev = np.maximum(0.0, p08 - tmin) ** 1.15
    cm_mmt = np.maximum(0.0, p68_tm - tmean)
    wc_mmt = np.maximum(0.0, p68 - tapp)
    dry_cold = np.maximum(0.0, p25_ah - abs_hum) * (tmin < p68).astype(float) / 2.0
    spell4 = (pd.Series(c_mmt).rolling(4, min_periods=1).mean().to_numpy(dtype=float) ** 1.20) / 2.0

    X_cold = np.column_stack(
        [
            *_build_tent_lag_basis(c_mmt, (1, 3, 6, 11, 17))[1:],
            *_build_tent_lag_basis(c_mod, (1, 3, 6, 11, 17))[1:],
            *_build_tent_lag_basis(c_sev, (1, 3, 6, 11, 17))[1:],
            _build_lag_block(cm_mmt, 2, 8),
            _build_lag_block(cm_mmt, 9, 16),
            _build_lag_block(wc_mmt, 2, 9),
            _build_lag_block(dry_cold, 2, 9),
            _build_lag_block(spell4, 2, 9),
        ]
    )

    # Secular non-heat MMT baseline (May - Sept non-heatwave days)
    summer_m = base_mask & (months >= 5) & (months <= 9) & (tmax < float(np.percentile(tmax[hm], 85)))
    b_trend = H[:, :2] @ beta_h[:2]
    mmt_off = float(np.nanmedian(deaths[summer_m] - b_trend[summer_m])) if int(summer_m.sum()) >= 20 else 0.0
    base_mmt = np.maximum(0.2, b_trend + mmt_off)

    # Expurgate top-20% winter flu spikes so Stage-1 captures pure cold effect
    tr_win = base_mask & is_winter_m
    flu_pos = flu[tr_win & (flu > 0)]
    flu_cut = float(np.percentile(flu_pos, 80)) if len(flu_pos) >= 20 else 999.0
    fit_m = base_mask & ((months >= 10) | (months <= 4)) & (flu <= flu_cut)
    if int(fit_m.sum()) < 60:
        fit_m = base_mask

    Xc_tr = np.nan_to_num(X_cold[fit_m], nan=0.0, posinf=0.0, neginf=0.0)
    yc_tr = np.nan_to_num(deaths[fit_m] - base_mmt[fit_m], nan=0.0, posinf=0.0, neginf=0.0)
    sc = np.maximum(np.std(Xc_tr, axis=0), 1e-4)
    p = X_cold.shape[1]
    c_std, _ = nnls(np.vstack([Xc_tr / sc, math.sqrt(45.0) * np.eye(p)]), np.concatenate([yc_tr, np.zeros(p)]))
    pure_cold_exc = np.nan_to_num(X_cold, nan=0.0, posinf=0.0, neginf=0.0) @ (c_std / sc)

    if nat_stage1_rel is not None and stage1_prior_weight > 0.0:
        w1 = float(np.clip(stage1_prior_weight, 0.0, 0.70))
        pure_cold_exc = (1.0 - w1) * pure_cold_exc + w1 * (nat_stage1_rel * baseline)

    # Calibrate pure-cold ARTIC-Frio (0 - 100) using de-censored v4.1 continuous thermal calibration
    cal_m = base_mask & is_winter_m
    artic_frio, _, _ = compute_artic_score(
        pure_cold_exc,
        baseline,
        sigma_r,
        tmin,
        p25,
        p08,
        w["phenom_code"],
        elderly_pct=elderly_pct,
        cal_mask=cal_m,
        use_forward_window=True,
        signed_subfloor=True,
        meteo_weight=0.14,
        p68_cold=p68,
    )
    return {"pure_cold_excess": pure_cold_exc, "artic_frio": artic_frio}


def fit_national_holiday_eb_rel(
    dates: List[str],
    uls_piv: pd.DataFrame,
    meta_uls_41: List[Dict[str, Any]],
    weather_pivots: Dict[str, Any],
    aq_pivots: Optional[Dict[str, Any]],
    resp_by_reg: Dict[str, Dict[str, np.ndarray]],
    train_mask: Optional[np.ndarray] = None,
    provisional_mask: Optional[np.ndarray] = None,
    mun_weather_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> np.ndarray:
    """Estimate Mainland National Empirical-Bayes Year-End Holiday relative bump strictly on train_mask."""
    n = len(dates)
    mainland_ids = [
        u["id"]
        for u in meta_uls_41
        if ("Madeira" not in u["id"]) and ("Açores" not in u["id"]) and (u["id"] in uls_piv.columns)
    ]
    if not mainland_ids:
        return np.zeros(n, dtype=float)

    dt = pd.to_datetime(dates)
    months = dt.month.to_numpy()
    is_winter = (months == 12) | (months <= 3)
    not_covid = np.ones(n, dtype=bool)
    for cs, ce in COVID_EXCLUDE_WINDOWS:
        not_covid &= ~((dt >= pd.Timestamp(cs)) & (dt <= pd.Timestamp(ce)))

    prov = provisional_mask if provisional_mask is not None else np.zeros(n, dtype=bool)
    nat_y = uls_piv[mainland_ids].sum(axis=1, min_count=10).to_numpy(dtype=float)
    cons = (~np.isnan(nat_y)) & (~prov)
    bm = (cons if train_mask is None else (train_mask & cons)) & not_covid
    if int(bm.sum()) < 180:
        return np.zeros(n, dtype=float)

    H, t_yr = _harmonic_design(dt)
    sw_all = np.power(0.5, np.maximum(0.0, float(np.max(t_yr[bm])) - t_yr) / 4.5)
    sw = np.sqrt(sw_all[bm])
    bh, *_ = np.linalg.lstsq(H[bm] * sw[:, None], nat_y[bm] * sw, rcond=None)
    b0 = np.maximum(1.0, H @ bh)
    q82 = float(np.nanpercentile((nat_y - b0)[bm], 82))
    cm = bm & (~(is_winter & ((nat_y - b0) > q82)))
    if int(cm.sum()) >= 90:
        sw2 = np.sqrt(sw_all[cm])
        bh, *_ = np.linalg.lstsq(H[cm] * sw2[:, None], nat_y[cm] * sw2, rcond=None)
    bn = np.maximum(10.0, H @ bh)

    all_muns = load_national_metadata().get("municipalities_308", [])
    mainland_muns = [m for m in all_muns if m.get("district") not in ("Açores", "Madeira")]
    wn = downscale_region_elderly_exposure(
        mainland_muns, 39.6, -8.4, 220.0, weather_pivots, bias_c=0.0, aq_pivots=aq_pivots, mun_weather_cache=mun_weather_cache
    )
    rn = resp_by_reg.get("Nacional", next(iter(resp_by_reg.values())))
    hol_k1, hol_k2 = _year_end_holiday_kernels(dt)
    c_n = _build_lag_block(np.maximum(0.0, float(np.percentile(wn["tmin_c"][bm], 25)) - wn["tmin_c"]), 2, 12)
    f_n = _build_lag_block(rn["ili"] / 25.0, 0, 10)
    Xh = np.column_stack([hol_k1, hol_k2, c_n, f_n])
    wm = bm & ((months >= 10) | (months <= 4))
    y_rel = np.nan_to_num((nat_y - bn) / bn, nan=0.0, posinf=0.0, neginf=0.0)
    ch, _ = nnls(np.vstack([Xh[wm], 2.0 * np.eye(4)]), np.concatenate([y_rel[wm], np.zeros(4)]))
    return np.clip(0.75 * (ch[0] * hol_k1 + ch[1] * hol_k2), 0.0, 0.35)


def _build_dlnm_matrix_with_penalties(
    w: Dict[str, np.ndarray],
    flu: np.ndarray,
    p25_cold: float,
    p08_cold: float,
    p25_tmax: Optional[float] = None,
    p25_tmean: Optional[float] = None,
    p80_pm25: float = 12.0,
    p80_no2: float = 18.0,
    p60_ed: float = 10.0,
    p68_cold: Optional[float] = None,
    p20_ed: float = 6.0,
    hol_ny: Optional[np.ndarray] = None,
    resp_extra: Optional[Dict[str, np.ndarray]] = None,
    use_smooth_splines: bool = True,
    use_multihazard_v3: bool = True,
    is_island: bool = False,
) -> Tuple[np.ndarray, Dict[str, List[int]], np.ndarray]:
    """Build v4.2 bilateral multi-hazard design matrix with sub-MMT lags (lags 2 - 18d) and trailing-365d ED surge."""
    tmin = w["tmin_c"]
    tmax = w["tmax_c"]
    tmean = w.get("tmean_c", 0.5 * (tmin + tmax))
    tapp = w["tapp_min_c"]
    precip = w["precip_mm"]

    cold_mild = np.maximum(0.0, p25_cold - tmin)
    cold_severe = np.maximum(0.0, p08_cold - tmin)
    p25_tmax_eff = p25_tmax if p25_tmax is not None else (p25_cold + 7.5)
    p25_tmean_eff = p25_tmean if p25_tmean is not None else (p25_cold + 3.8)
    day_cold = np.maximum(0.0, p25_tmax_eff - tmax)
    hdd_excess = np.maximum(0.0, p25_tmean_eff - tmean)

    tmin_prior7 = _build_lag_block(tmin, 2, 8)
    cold_shock = np.maximum(0.0, (tmin_prior7 - tmin) - 2.5) * (tmin < (p25_cold + 2.0))
    wc_excess = np.maximum(0.0, (tmin - tapp) - 1.5) * (tmin < (p25_cold + 2.5))
    wet_cold = (precip >= 3.0).astype(float) * np.maximum(0.0, (p25_cold + 2.0) - tmin)

    flu_eff = np.maximum(0.0, flu) / 25.0
    cold_flu_synergy = (_build_lag_block(cold_mild, 2, 9) * _build_lag_block(flu_eff, 0, 7)) / 3.0

    cols: List[np.ndarray] = []
    pen_mult: List[float] = []
    groups: Dict[str, List[int]] = {"cold": [], "phenomena": [], "air_quality": [], "flu": []}

    # 1. Cold exposure biological distributed lags
    if use_smooth_splines:
        for b in _build_tent_lag_basis(cold_mild, (1, 3, 6, 11, 18))[1:]:
            groups["cold"].append(len(cols))
            cols.append(b)
            pen_mult.append(1.0)
        for b in _build_tent_lag_basis(cold_severe, (1, 3, 6, 11, 18))[1:]:
            groups["cold"].append(len(cols))
            cols.append(b)
            pen_mult.append(1.0)
    else:
        for ls, le in [(0, 2), (3, 7), (8, 14), (15, 21)]:
            groups["cold"].append(len(cols))
            cols.append(_build_lag_block(cold_mild, ls, le))
            pen_mult.append(1.0)
        for ls, le in [(0, 2), (3, 7), (8, 14), (15, 21)]:
            groups["cold"].append(len(cols))
            cols.append(_build_lag_block(cold_severe, ls, le))
            pen_mult.append(1.0)

    for ls, le in [(0, 3), (4, 10)]:
        groups["cold"].append(len(cols))
        cols.append(_build_lag_block(day_cold, ls, le))
        pen_mult.append(1.0)

    if use_multihazard_v3:
        groups["cold"].append(len(cols))
        cols.append(_build_lag_block(hdd_excess, 2, 8))
        pen_mult.append(2.0)
        p68_eff = p68_cold if p68_cold is not None else (p25_cold + 4.5)
        c_sub_mmt = np.maximum(0.0, p68_eff - tmin)
        for ls, le in [(2, 8), (9, 16)]:
            groups["cold"].append(len(cols))
            cols.append(_build_lag_block(c_sub_mmt, ls, le))
            pen_mult.append(2.5)

    # 2. Meteorological phenomena
    for ls, le in [(1, 6), (7, 14)]:
        groups["phenomena"].append(len(cols))
        cols.append(_build_lag_block(wc_excess, ls, le))
        pen_mult.append(1.0)
    for ls, le in [(1, 7)]:
        groups["phenomena"].append(len(cols))
        cols.append(_build_lag_block(wet_cold, ls, le))
        pen_mult.append(1.0)
    for ls, le in [(0, 3), (4, 8)]:
        groups["phenomena"].append(len(cols))
        cols.append(_build_lag_block(cold_shock, ls, le))
        pen_mult.append(1.0)

    # 3. Air Quality (CAMS PM2.5 / NO2 above local training P80)
    if use_multihazard_v3:
        pm25 = w.get("pm25_mean", np.zeros_like(tmin))
        no2 = w.get("no2_mean", np.zeros_like(tmin))
        pm25_exc = np.clip(pm25 - p80_pm25, 0.0, 25.0) / 8.0
        no2_exc = np.clip(no2 - p80_no2, 0.0, 35.0) / 12.0
        groups["air_quality"].append(len(cols))
        cols.append(_build_lag_block(pm25_exc, 0, 5))
        pen_mult.append(4.0)
        groups["air_quality"].append(len(cols))
        cols.append(_build_lag_block(no2_exc, 0, 4))
        pen_mult.append(4.0)

    # 4. Respiratory circulation (CSP ILI + causal trailing-365d centered 24/7 Hospital ED CSH surge on Mainland)
    for ls, le in [(0, 6), (7, 14)]:
        groups["flu"].append(len(cols))
        cols.append(_build_lag_block(flu_eff, ls, le))
        pen_mult.append(1.0)
    groups["flu"].append(len(cols))
    cols.append(cold_flu_synergy)
    pen_mult.append(1.0)
    if use_multihazard_v3 and (not is_island) and resp_extra is not None and "ed_anom" in resp_extra:
        eda = np.maximum(0.0, resp_extra["ed_anom"]) / 5.0
        groups["flu"].append(len(cols))
        cols.append(_build_lag_block(eda, 0, 5))
        pen_mult.append(2.5)
        groups["flu"].append(len(cols))
        cols.append(_build_lag_block(eda, 6, 13))
        pen_mult.append(3.0)

    return np.column_stack(cols), groups, np.array(pen_mult, dtype=float)


def build_dlnm_design_matrix(
    w: Dict[str, np.ndarray],
    flu: np.ndarray,
    p25_cold: float,
    p08_cold: float,
    p25_tmax: Optional[float] = None,
    p25_tmean: Optional[float] = None,
    resp_extra: Optional[Dict[str, np.ndarray]] = None,
    use_smooth_splines: bool = True,
    use_multihazard_v3: bool = True,
    is_island: bool = False,
) -> Tuple[np.ndarray, Dict[str, List[int]]]:
    """Backward-compatible wrapper returning (X, groups)."""
    X, groups, _ = _build_dlnm_matrix_with_penalties(
        w=w,
        flu=flu,
        p25_cold=p25_cold,
        p08_cold=p08_cold,
        p25_tmax=p25_tmax,
        p25_tmean=p25_tmean,
        resp_extra=resp_extra,
        use_smooth_splines=use_smooth_splines,
        use_multihazard_v3=use_multihazard_v3,
        is_island=is_island,
    )
    return X, groups


def _compute_causal_ar_offset(
    deaths: np.ndarray,
    pred_base_dlnm: np.ndarray,
    cons_obs_mask: np.ndarray,
    ar_alpha: float,
    ar_decay: float = 0.82,
    lead_shift: int = 0,
) -> np.ndarray:
    """Strictly causal consolidated-SICO residual state calibration (uses [t-10-lead..t-3-lead] only, respecting 3-day SICO consolidation lag)."""
    n = len(deaths)
    if ar_alpha <= 0.0:
        return np.zeros(n, dtype=float)

    raw_res = np.where(cons_obs_mask, deaths - pred_base_dlnm, np.nan)
    offsets = np.zeros(n, dtype=float)
    last_cons_idx = int(np.where(cons_obs_mask)[0][-1]) if np.any(cons_obs_mask) else -1
    last_state = 0.0

    for t in range(n):
        if t <= last_cons_idx + 3 + lead_shift:
            hi = max(0, t - 3 - lead_shift)
            lo = max(0, hi - 7)
            win = raw_res[lo : hi + 1]
            valid = win[~np.isnan(win)]
            if len(valid) >= 3:
                w = np.power(0.85, np.arange(len(valid) - 1, -1, -1))
                state = float(np.dot(valid, w) / w.sum())
                offsets[t] = ar_alpha * state * (ar_decay ** lead_shift)
                if t == last_cons_idx + 3 + lead_shift:
                    last_state = state
            else:
                offsets[t] = 0.0
        else:
            lead = t - (last_cons_idx + 3)
            offsets[t] = ar_alpha * last_state * (ar_decay ** lead)
    return offsets


def precompute_dlnm_fold(
    dates: List[str],
    deaths: np.ndarray,
    w: Dict[str, np.ndarray],
    flu: np.ndarray,
    train_mask: Optional[np.ndarray] = None,
    provisional_mask: Optional[np.ndarray] = None,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    resp_extra: Optional[Dict[str, np.ndarray]] = None,
    use_v3_calendar: bool = True,
    use_smooth_splines: bool = True,
    use_multihazard_v3: bool = True,
    nat_hol_rel: Optional[np.ndarray] = None,
    is_island: bool = False,
) -> Dict[str, Any]:
    """Precompute baseline, baseline_structural (with holiday EB), quantiles, and standardized design ONCE per (region, fold)."""
    dt = pd.to_datetime(dates)
    n = len(dates)
    prov = provisional_mask if provisional_mask is not None else np.zeros(n, dtype=bool)
    cons_obs = (~np.isnan(deaths)) & (~prov)

    tr_eff = cons_obs.copy() if train_mask is None else (train_mask & cons_obs)

    not_covid = np.ones(n, dtype=bool)
    for c_start, c_end in COVID_EXCLUDE_WINDOWS:
        not_covid &= ~((dt >= pd.Timestamp(c_start)) & (dt <= pd.Timestamp(c_end)))

    H, t_yr = _harmonic_design(dt)
    base_mask = tr_eff & not_covid
    if int(base_mask.sum()) < 90:
        base_mask = cons_obs

    max_t = float(np.max(t_yr[base_mask])) if np.any(base_mask) else float(np.max(t_yr))
    if recency_half_life_yr is not None and recency_half_life_yr > 0:
        sw_all = np.power(0.5, np.maximum(0.0, max_t - t_yr) / float(recency_half_life_yr))
    else:
        sw_all = np.ones(n, dtype=float)

    def _wls(mask_bool: np.ndarray) -> np.ndarray:
        sw = np.sqrt(sw_all[mask_bool])
        beta, *_ = np.linalg.lstsq(H[mask_bool] * sw[:, None], deaths[mask_bool] * sw, rcond=None)
        return beta

    beta_h = _wls(base_mask)
    b0 = np.maximum(0.2, H @ beta_h)
    resid0 = deaths - b0
    months = dt.month.to_numpy()
    is_winter_m = (months == 12) | (months <= 3)
    if int(base_mask.sum()) >= 180:
        q82 = float(np.nanpercentile(resid0[base_mask], 82))
        clean_mask = base_mask & (~(is_winter_m & (resid0 > q82)))
        if int(clean_mask.sum()) >= 90:
            beta_h = _wls(clean_mask)

    baseline = np.maximum(0.2, H @ beta_h)
    res_base = deaths[base_mask] - baseline[base_mask]
    mad_sigma = 1.4826 * float(np.median(np.abs(res_base - np.median(res_base)))) if len(res_base) > 10 else 1.5
    mean_b = float(np.mean(baseline[base_mask])) if len(res_base) > 0 else 2.0
    sigma_r = max(mad_sigma, math.sqrt(max(mean_b, 1.0)), 0.85)

    dow = dt.dayofweek.to_numpy()
    dow_adj = np.zeros(n, dtype=float)
    if include_dow and int(base_mask.sum()) >= 140:
        dow_means = np.zeros(7, dtype=float)
        for d_i in range(7):
            m_d = base_mask & (dow == d_i)
            if int(m_d.sum()) >= 10:
                dow_means[d_i] = float(np.mean(deaths[m_d] - baseline[m_d]))
        dow_means -= float(np.mean(dow_means))
        dow_adj = 0.65 * dow_means[dow]

    if use_v3_calendar and nat_hol_rel is not None:
        hol_eb = (0.40 if is_island else 1.0) * nat_hol_rel * baseline
    else:
        hol_eb = np.zeros(n, dtype=float)

    baseline_structural = np.maximum(0.2, baseline + dow_adj + hol_eb)

    hist_mask = tr_eff if int(tr_eff.sum()) > 120 else np.ones(n, dtype=bool)
    p25_cold = float(np.percentile(w["tmin_c"][hist_mask], 25))
    p08_cold = float(np.percentile(w["tmin_c"][hist_mask], 8))
    p68_cold = max(float(np.percentile(w["tmin_c"][hist_mask], 68)), p25_cold + 2.0)
    p25_tmax = float(np.percentile(w["tmax_c"][hist_mask], 25))
    tmean_arr = w.get("tmean_c", 0.5 * (w["tmin_c"] + w["tmax_c"]))
    p25_tmean = float(np.percentile(tmean_arr[hist_mask], 25))
    win_hist = hist_mask & is_winter_m
    p50_tmean_win = (
        float(np.percentile(tmean_arr[win_hist], 50))
        if int(win_hist.sum()) >= 20
        else float(np.percentile(tmean_arr[hist_mask], 30))
    )
    if p08_cold >= p25_cold - 0.5:
        p08_cold = p25_cold - 1.5

    pm25_arr = w.get("pm25_mean", np.zeros(n, dtype=float))
    no2_arr = w.get("no2_mean", np.zeros(n, dtype=float))
    p80_pm25 = float(np.percentile(pm25_arr[hist_mask], 80)) if np.any(pm25_arr[hist_mask] > 0) else 12.0
    p80_no2 = float(np.percentile(no2_arr[hist_mask], 80)) if np.any(no2_arr[hist_mask] > 0) else 18.0

    post16_hist = hist_mask & (dt >= pd.Timestamp("2016-11-01"))
    if resp_extra is not None and "ed_resp_pct" in resp_extra and int(post16_hist.sum()) >= 30:
        ed_vals = resp_extra["ed_resp_pct"][post16_hist]
        p60_ed = float(np.percentile(ed_vals, 60)) if np.any(ed_vals > 0) else 10.0
        p20_ed = float(np.percentile(ed_vals, 20)) if np.any(ed_vals > 0) else 6.0
    else:
        p60_ed = 10.0
        p20_ed = 6.0

    hol_k1, _ = _year_end_holiday_kernels(dt)

    X, groups, pen_mult = _build_dlnm_matrix_with_penalties(
        w=w,
        flu=flu,
        p25_cold=p25_cold,
        p08_cold=p08_cold,
        p25_tmax=p25_tmax,
        p25_tmean=p25_tmean,
        p80_pm25=p80_pm25,
        p80_no2=p80_no2,
        p60_ed=p60_ed,
        p68_cold=p68_cold,
        p20_ed=p20_ed,
        hol_ny=hol_k1,
        resp_extra=resp_extra,
        use_smooth_splines=use_smooth_splines,
        use_multihazard_v3=use_multihazard_v3,
        is_island=is_island,
    )

    fit_mask = tr_eff & not_covid & ((months >= 10) | (months <= 4))
    if int(fit_mask.sum()) < 60:
        fit_mask = tr_eff & not_covid

    # Mildly denoised 3-day target strictly within tr_eff (masking all non-train days to NaN -> ZERO leakage!)
    if use_multihazard_v3:
        y_in_train = np.where(tr_eff & not_covid, deaths, np.nan)
        y_sm3 = pd.Series(y_in_train).rolling(3, center=True, min_periods=1).mean().to_numpy(dtype=float)
        y_target_all = 0.65 * deaths + 0.35 * np.where(np.isnan(y_sm3), deaths, y_sm3)
    else:
        y_target_all = deaths

    X_tr = np.nan_to_num(X[fit_mask], nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = np.nan_to_num(y_target_all[fit_mask] - baseline_structural[fit_mask], nan=0.0, posinf=0.0, neginf=0.0)
    col_scale = np.maximum(np.std(X_tr, axis=0), 1e-4)
    sw_fit = np.sqrt(sw_all[fit_mask])
    X_std = np.nan_to_num((X_tr / col_scale) * sw_fit[:, None], nan=0.0, posinf=0.0, neginf=0.0)
    y_std = y_tr * sw_fit
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Precompute 2-column orthogonal sign-constrained mild-winter protective thermal relief basis
    warm_win = np.maximum(0.0, tmean_arr - p50_tmean_win)
    W_mild = np.nan_to_num(
        np.column_stack([-_build_lag_block(warm_win, 1, 7), -_build_lag_block(warm_win, 8, 16)]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    W_tr = W_mild[fit_mask]
    w_scale = np.maximum(np.std(W_tr, axis=0), 1e-4)
    W_std = np.nan_to_num((W_tr / w_scale) * sw_fit[:, None], nan=0.0, posinf=0.0, neginf=0.0)

    if resp_extra is not None and "clinical_avail" in resp_extra and len(resp_extra["clinical_avail"]) == n:
        clinical_avail = np.asarray(resp_extra["clinical_avail"], dtype=bool)
    else:
        clinical_avail = np.asarray(dt >= pd.Timestamp("2016-11-01"), dtype=bool)

    return {
        "n": n,
        "H": H,
        "beta_h": beta_h,
        "baseline": baseline,
        "baseline_cal": baseline_structural,
        "baseline_structural": baseline_structural,
        "hol_eb": hol_eb,
        "sigma_r": sigma_r,
        "p68_cold": p68_cold,
        "p25_cold": p25_cold,
        "p08_cold": p08_cold,
        "use_multihazard_v3": use_multihazard_v3,
        "tr_eff": tr_eff,
        "fit_mask": fit_mask,
        "sw_fit": sw_fit,
        "base_mask": base_mask,
        "cons_obs": cons_obs,
        "not_covid": not_covid,
        "is_winter_m": is_winter_m,
        "clinical_avail": clinical_avail,
        "X_std": X_std,
        "y_std": y_std,
        "col_scale": col_scale,
        "X_clean": X_clean,
        "W_std": W_std,
        "w_scale": w_scale,
        "W_clean": W_mild,
        "groups": groups,
        "pen_mult": pen_mult,
    }


def solve_precomputed_dlnm(
    pre: Dict[str, Any],
    ridge_lambda: float = 45.0,
    null_model: bool = False,
) -> Dict[str, np.ndarray]:
    """Solve differential-ridge NNLS + orthogonal mild-winter protective relief on a precomputed fold in <1ms."""
    n = pre["n"]
    groups = pre["groups"]
    if null_model:
        p = pre["X_clean"].shape[1]
        return {
            "coef": np.zeros(p, dtype=float),
            "excess_cold": np.zeros(n, dtype=float),
            "excess_phen": np.zeros(n, dtype=float),
            "excess_aq": np.zeros(n, dtype=float),
            "excess_flu": np.zeros(n, dtype=float),
            "mild_relief": np.zeros(n, dtype=float),
        }

    p = pre["X_std"].shape[1]
    P_diag = np.diag(np.sqrt(float(ridge_lambda) * pre["pen_mult"]))
    X_aug = np.vstack([pre["X_std"], P_diag])
    y_aug = np.concatenate([pre["y_std"], np.zeros(p)])
    coef_std, _ = nnls(X_aug, y_aug)
    coef = coef_std / pre["col_scale"]

    Xc = pre["X_clean"]
    excess_cold = Xc[:, groups["cold"]] @ coef[groups["cold"]] if groups["cold"] else np.zeros(n)
    excess_phen = Xc[:, groups["phenomena"]] @ coef[groups["phenomena"]] if groups["phenomena"] else np.zeros(n)
    excess_aq = Xc[:, groups["air_quality"]] @ coef[groups["air_quality"]] if groups["air_quality"] else np.zeros(n)
    excess_flu = Xc[:, groups["flu"]] @ coef[groups["flu"]] if groups["flu"] else np.zeros(n)

    if pre.get("use_multihazard_v3", False) and "W_std" in pre:
        exc_pos_all = excess_cold + excess_phen + excess_aq + excess_flu
        exc_pos_fit = exc_pos_all[pre["fit_mask"]] * pre["sw_fit"]
        y_rem_std = pre["y_std"] - exc_pos_fit
        harv_col = -_build_lag_block(np.maximum(0.0, exc_pos_all), 18, 35)
        W_all = np.nan_to_num(np.column_stack([pre["W_clean"], harv_col]), nan=0.0, posinf=0.0, neginf=0.0)
        W_tr = W_all[pre["fit_mask"]]
        w_sc = np.maximum(np.std(W_tr, axis=0), 1e-4)
        W_std_all = np.nan_to_num((W_tr / w_sc) * pre["sw_fit"][:, None], nan=0.0, posinf=0.0, neginf=0.0)
        lam_mild = max(120.0, 2.0 * float(ridge_lambda))
        bw_std, _ = nnls(
            np.vstack([W_std_all, math.sqrt(lam_mild) * np.eye(W_all.shape[1])]),
            np.concatenate([y_rem_std, np.zeros(W_all.shape[1])]),
        )
        mild_relief = W_all @ (bw_std / w_sc)
    else:
        mild_relief = np.zeros(n, dtype=float)

    # Automatic Clinical-Feed Availability & Meteo-DLNM Failover Gate (bit-identical when clinical feeds are present)
    clin_av = pre.get("clinical_avail", np.ones(n, dtype=bool))
    if not np.all(clin_av):
        meteo_cols = sorted(groups["cold"] + groups["phenomena"] + groups["air_quality"])
        if meteo_cols:
            pm = len(meteo_cols)
            P_m = np.diag(np.sqrt(float(ridge_lambda) * pre["pen_mult"][meteo_cols]))
            Xm_aug = np.vstack([pre["X_std"][:, meteo_cols], P_m])
            ym_aug = np.concatenate([pre["y_std"], np.zeros(pm)])
            cm_std, _ = nnls(Xm_aug, ym_aug)
            coef_m = np.zeros(p, dtype=float)
            coef_m[meteo_cols] = cm_std / pre["col_scale"][meteo_cols]
            exc_cold_m = Xc[:, groups["cold"]] @ coef_m[groups["cold"]] if groups["cold"] else np.zeros(n)
            exc_phen_m = Xc[:, groups["phenomena"]] @ coef_m[groups["phenomena"]] if groups["phenomena"] else np.zeros(n)
            exc_aq_m = Xc[:, groups["air_quality"]] @ coef_m[groups["air_quality"]] if groups["air_quality"] else np.zeros(n)
            miss = ~clin_av
            excess_cold = np.where(miss, exc_cold_m, excess_cold)
            excess_phen = np.where(miss, exc_phen_m, excess_phen)
            excess_aq = np.where(miss, exc_aq_m, excess_aq)
            excess_flu = np.where(miss, 0.0, excess_flu)
            mild_relief = np.where(miss, 0.0, mild_relief)

    return {
        "coef": coef,
        "excess_cold": excess_cold,
        "excess_phen": excess_phen,
        "excess_aq": excess_aq,
        "excess_flu": excess_flu,
        "mild_relief": mild_relief,
    }


def fit_mainland_national_prior(
    dates: List[str],
    uls_piv: pd.DataFrame,
    meta_uls_41: List[Dict[str, Any]],
    weather_pivots: Dict[str, Any],
    aq_pivots: Optional[Dict[str, Any]],
    resp_by_reg: Dict[str, Dict[str, np.ndarray]],
    train_mask: Optional[np.ndarray] = None,
    provisional_mask: Optional[np.ndarray] = None,
    use_v3_calendar: bool = True,
    use_smooth_splines: bool = True,
    use_multihazard_v3: bool = True,
    mun_weather_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, np.ndarray]:
    """Fit Mainland National pooled Stage-1 & Stage-2 DLNM strictly on train_mask and return relative rates."""
    mainland_ids = [
        u["id"]
        for u in meta_uls_41
        if ("Madeira" not in u["id"]) and ("Açores" not in u["id"]) and (u["id"] in uls_piv.columns)
    ]
    n = len(dates)
    if not mainland_ids:
        return {g: np.zeros(n, dtype=float) for g in ("cold", "phen", "aq", "flu", "mild_rel", "stage1_cold")}

    nat_y = uls_piv[mainland_ids].sum(axis=1, min_count=10).to_numpy(dtype=float)
    all_muns = load_national_metadata().get("municipalities_308", [])
    mainland_muns = [m for m in all_muns if m.get("district") not in ("Açores", "Madeira")]
    w_nat = downscale_region_elderly_exposure(
        mainland_muns, 39.6, -8.4, 220.0, weather_pivots, bias_c=0.0, aq_pivots=aq_pivots, mun_weather_cache=mun_weather_cache
    )
    resp_nat = resp_by_reg.get("Nacional", next(iter(resp_by_reg.values())))
    hol_rel = (
        fit_national_holiday_eb_rel(
            dates,
            uls_piv,
            meta_uls_41,
            weather_pivots,
            aq_pivots,
            resp_by_reg,
            train_mask,
            provisional_mask,
            mun_weather_cache=mun_weather_cache,
        )
        if use_v3_calendar
        else None
    )
    fn = fit_serfling_and_dlnm(
        dates=dates,
        deaths=nat_y,
        w=w_nat,
        flu=resp_nat["ili"],
        train_mask=train_mask,
        provisional_mask=provisional_mask,
        ridge_lambda=15.0,
        recency_half_life_yr=4.5,
        include_dow=True,
        ar_alpha=0.0,
        resp_extra=resp_nat,
        use_v3_calendar=use_v3_calendar,
        use_smooth_splines=use_smooth_splines,
        use_multihazard_v3=use_multihazard_v3,
        nat_hol_rel=hol_rel,
        prior_weight=0.0,
        compute_multistrata=True,
    )
    denom = np.maximum(fn["baseline"], 10.0)
    return {
        "cold": fn["excess_cold"] / denom,
        "phen": fn["excess_phen"] / denom,
        "aq": fn["excess_aq"] / denom,
        "flu": fn["excess_flu"] / denom,
        "mild_rel": fn["mild_relief"] / denom,
        "stage1_cold": fn["pure_cold_excess"] / denom,
    }


def fit_serfling_and_dlnm(
    dates: List[str],
    deaths: np.ndarray,
    w: Dict[str, np.ndarray],
    flu: np.ndarray,
    train_mask: Optional[np.ndarray] = None,
    provisional_mask: Optional[np.ndarray] = None,
    ridge_lambda: float = 45.0,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    ar_alpha: float = 0.0,
    ar_decay: float = 0.82,
    ar_lead_shift: int = 0,
    elderly_pct: float = 23.0,
    resp_extra: Optional[Dict[str, np.ndarray]] = None,
    use_v3_calendar: bool = True,
    use_smooth_splines: bool = True,
    use_multihazard_v3: bool = True,
    link_mode: str = "additive",
    null_model: bool = False,
    prior_weight: float = 0.0,
    national_prior_rel: Optional[Dict[str, np.ndarray]] = None,
    nat_hol_rel: Optional[np.ndarray] = None,
    is_island: bool = False,
    compute_multistrata: bool = True,
) -> Dict[str, Any]:
    """Fit recency-weighted Serfling + ARTIC v4.1 Two-Stage Bilateral Orthogonal Multi-Strata DLNM + calibrated indices."""
    pre = precompute_dlnm_fold(
        dates=dates,
        deaths=deaths,
        w=w,
        flu=flu,
        train_mask=train_mask,
        provisional_mask=provisional_mask,
        recency_half_life_yr=recency_half_life_yr,
        include_dow=include_dow,
        resp_extra=resp_extra,
        use_v3_calendar=use_v3_calendar,
        use_smooth_splines=use_smooth_splines,
        use_multihazard_v3=use_multihazard_v3,
        nat_hol_rel=nat_hol_rel,
        is_island=is_island,
    )
    sol = solve_precomputed_dlnm(pre, ridge_lambda=ridge_lambda, null_model=null_model)

    baseline = pre["baseline"]
    baseline_struct = pre["baseline_structural"]
    excess_cold = sol["excess_cold"]
    excess_phen = sol["excess_phen"]
    excess_aq = sol["excess_aq"]
    excess_flu = sol["excess_flu"]
    mild_relief = sol["mild_relief"]

    if prior_weight > 0.0 and national_prior_rel is not None and (not null_model):
        wp = float(np.clip(prior_weight, 0.0, 0.85))
        excess_cold = (1.0 - wp) * excess_cold + wp * (national_prior_rel["cold"] * baseline)
        excess_phen = (1.0 - wp) * excess_phen + wp * (national_prior_rel["phen"] * baseline)
        excess_aq = (1.0 - wp) * excess_aq + wp * (national_prior_rel["aq"] * baseline)
        excess_flu = (1.0 - wp) * excess_flu + wp * (national_prior_rel["flu"] * baseline)
        if "mild_rel" in national_prior_rel:
            mild_relief = (1.0 - wp) * mild_relief + wp * (national_prior_rel["mild_rel"] * baseline)

    pred_excess_dlnm = excess_cold + excess_phen + excess_aq + excess_flu + mild_relief
    pred_base_dlnm = np.maximum(0.1, baseline_struct + pred_excess_dlnm)

    ar_offset = _compute_causal_ar_offset(
        deaths,
        pred_base_dlnm,
        pre["cons_obs"] & pre["not_covid"],
        ar_alpha=ar_alpha,
        ar_decay=ar_decay,
        lead_shift=ar_lead_shift,
    )
    pred_deaths = np.maximum(0.1, pred_base_dlnm + ar_offset)
    pred_excess = pred_deaths - baseline

    # Preventable hazard excess: strictly causal forward 3-day window WITHOUT peeking at ar_offset[t+1] or ar_offset[t+2]
    ar_fwd_scale = 0.45 + 0.35 * float(ar_decay) + 0.20 * (float(ar_decay) ** 2)
    ar_fwd = ar_offset * ar_fwd_scale
    if use_multihazard_v3:
        exc_for_artic = _forward_3d_signed(pred_excess_dlnm) + ar_fwd
    else:
        exc_for_artic = _forward_3d_burden(np.maximum(0.0, pred_excess_dlnm)) + np.maximum(0.0, ar_fwd)
    cal_mask = pre["tr_eff"] & pre["not_covid"] & pre["is_winter_m"]

    artic, raw_stress, knots = compute_artic_score(
        exc_for_artic,
        baseline,
        pre["sigma_r"],
        w["tmin_c"],
        pre["p25_cold"],
        pre["p08_cold"],
        w["phenom_code"],
        elderly_pct=elderly_pct,
        cal_mask=cal_mask,
        use_forward_window=False,
        signed_subfloor=use_multihazard_v3,
        meteo_weight=0.06,
    )

    # Heteroscedastic Quasi-Poisson 95% prediction intervals (estimated strictly on base_mask)
    bm = pre["base_mask"]
    if int(bm.sum()) >= 60:
        pear_sq = ((deaths[bm] - pred_base_dlnm[bm]) ** 2) / np.maximum(pred_base_dlnm[bm], 0.8)
        phi_qp = float(np.clip(np.nanmean(pear_sq), 1.0, 4.5))
    else:
        phi_qp = 1.35
    half_width = 1.96 * np.sqrt(phi_qp * np.maximum(pred_deaths, 0.25))
    pred_lo = np.maximum(0.0, pred_deaths - half_width)
    pred_hi = pred_deaths + half_width

    # Multi-strata: Stage-1 Pure Cold (ARTIC-Frio), Elderly 65+ (ARTIC 65+), Cardiorespiratory/Natural (ARTIC C&R)
    n = len(dates)
    if compute_multistrata:
        nat_s1 = national_prior_rel.get("stage1_cold") if national_prior_rel is not None else None
        s1 = compute_stage1_pure_cold(
            dates=dates,
            deaths=deaths,
            w=w,
            flu=flu,
            H=pre["H"],
            beta_h=pre["beta_h"],
            baseline=baseline,
            sigma_r=pre["sigma_r"],
            base_mask=bm,
            is_winter_m=pre["is_winter_m"],
            elderly_pct=elderly_pct,
            nat_stage1_rel=nat_s1,
            stage1_prior_weight=0.0 if is_island else 0.35,
        )
        pure_cold_excess = s1["pure_cold_excess"]
        artic_frio = s1["artic_frio"]

        elderly_share = float(np.clip(0.864 * ((elderly_pct / 23.5) ** 0.35), 0.68, 0.94))
        ar_for_strata = ar_fwd if use_multihazard_v3 else np.maximum(0.0, ar_fwd)
        exc_65p_dlnm = (
            1.16 * excess_cold
            + 1.05 * excess_phen
            + 1.08 * excess_aq
            + 1.14 * excess_flu
            + 1.05 * mild_relief
        )
        exc_65p = (_forward_3d_signed(exc_65p_dlnm) if use_multihazard_v3 else _forward_3d_burden(exc_65p_dlnm)) + 0.88 * ar_for_strata
        base_65p = np.maximum(0.15, baseline * elderly_share)
        pred_deaths_65p = np.maximum(0.05, pred_deaths * elderly_share + 0.12 * np.maximum(0.0, excess_cold))
        artic_65p, _, _ = compute_artic_score(
            exc_65p,
            base_65p,
            max(pre["sigma_r"] * math.sqrt(elderly_share), 0.65),
            w["tmin_c"],
            pre["p25_cold"],
            pre["p08_cold"],
            w["phenom_code"],
            elderly_pct=elderly_pct,
            cal_mask=cal_mask,
            use_forward_window=False,
            signed_subfloor=use_multihazard_v3,
            meteo_weight=0.06,
        )

        exc_cr_dlnm = (
            1.15 * excess_cold
            + 0.95 * excess_phen
            + 1.30 * excess_aq
            + 1.22 * excess_flu
            + 1.00 * mild_relief
        )
        exc_cr = (_forward_3d_signed(exc_cr_dlnm) if use_multihazard_v3 else _forward_3d_burden(exc_cr_dlnm)) + 0.80 * ar_for_strata
        artic_cr, _, _ = compute_artic_score(
            exc_cr,
            np.maximum(0.15, 0.895 * baseline),
            max(pre["sigma_r"] * 0.95, 0.65),
            w["tmin_c"],
            pre["p25_cold"],
            pre["p08_cold"],
            w["phenom_code"],
            elderly_pct=elderly_pct,
            cal_mask=cal_mask,
            use_forward_window=False,
            signed_subfloor=use_multihazard_v3,
            meteo_weight=0.06,
        )
        prob_exc15 = _calibrate_excess15_probability(artic, deaths, baseline, cal_mask)
    else:
        pure_cold_excess = np.zeros(n, dtype=float)
        artic_frio = np.zeros(n, dtype=float)
        artic_65p = artic.copy()
        pred_deaths_65p = pred_deaths * 0.864
        artic_cr = artic.copy()
        prob_exc15 = np.round(100.0 / (1.0 + np.exp(-np.clip((artic - 60.0) / 11.0, -20.0, 20.0))), 1)

    return {
        "beta_h": pre["beta_h"].tolist(),
        "coef": sol["coef"].tolist(),
        "p25_cold": round(pre["p25_cold"], 2),
        "p08_cold": round(pre["p08_cold"], 2),
        "sigma_r": round(pre["sigma_r"], 3),
        "phi_qp": round(phi_qp, 3),
        "artic_knots": list(knots),
        "link_mode": "null_gate" if null_model else link_mode,
        "baseline": baseline,
        "baseline_structural": baseline_struct,
        "pred_deaths": pred_deaths,
        "pred_deaths_65p": pred_deaths_65p,
        "pred_lo": pred_lo,
        "pred_hi": pred_hi,
        "pred_excess": pred_excess,
        "excess_cold": excess_cold,
        "excess_phen": excess_phen,
        "excess_aq": excess_aq,
        "excess_flu": excess_flu,
        "mild_relief": mild_relief,
        "ar_offset": ar_offset,
        "pure_cold_excess": pure_cold_excess,
        "artic": artic,
        "artic_65p": artic_65p,
        "artic_cr": artic_cr,
        "artic_frio": artic_frio,
        "prob_excess_15pct": prob_exc15,
        "raw_stress": raw_stress,
        "groups": pre["groups"],
    }


def _resolve_win_start_idx(dates: List[str], today_idx: int) -> int:
    today_str = dates[today_idx]
    ty = int(today_str[:4])
    tm = int(today_str[5:7])
    if tm == 12:
        season_dec01 = f"{ty}-12-01"
    elif tm <= 3:
        season_dec01 = f"{ty - 1}-12-01"
    else:
        return max(0, today_idx - 30)

    dec01_idx = next((i for i, d in enumerate(dates) if d >= season_dec01), max(0, today_idx - 30))
    if today_idx - dec01_idx <= 60:
        return dec01_idx
    return max(dec01_idx, today_idx - 45)


def compute_national_models(
    conn=None,
    ridge_lambda: float = 45.0,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    ar_alpha: float = 0.0,
    use_v3_calendar: bool = True,
    use_smooth_splines: bool = True,
    use_multihazard_v3: bool = True,
    use_elderly_exposure: bool = True,
    per_uls_params: Optional[Dict[str, Dict[str, Any]]] = None,
    hybrid_residuals: Optional[Dict[str, np.ndarray]] = None,
    use_ipma_bias: bool = True,
) -> Dict[str, Any]:
    """Train and evaluate all 41 ULS, 20 Districts, and 308 Municipalities with calibrated ARTIC v4.0."""
    own_conn = conn is None
    if own_conn:
        conn = get_connection()

    try:
        meta = load_national_metadata()
        weather_pivots = load_synoptic_weather_pivots(conn)
        dates = weather_pivots["dates"]
        is_fc = weather_pivots["is_forecast"]
        n_dates = len(dates)
        aq_pivots = load_air_quality_pivots(conn, dates)
        resp_by_reg = load_regional_respiratory_series(conn, dates)

        ipma_bias = compute_ipma_station_bias(conn, weather_pivots, meta["uls_41"]) if use_ipma_bias else {}

        sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
        sico_dist_df = pd.read_sql_query("SELECT district, date, deaths FROM sico_district_daily", conn)

        uls_piv = (
            sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)
            if not sico_uls_df.empty
            else pd.DataFrame(index=dates)
        )
        dist_piv = (
            sico_dist_df.pivot(index="date", columns="district", values="deaths").reindex(dates)
            if not sico_dist_df.empty
            else pd.DataFrame(index=dates)
        )

        provisional_mask, cons_cutoff = detect_provisional_sico_mask(dates, uls_piv)
        obs_weather_idx = np.where(is_fc == 0)[0]
        today_idx = int(obs_weather_idx[-1]) if len(obs_weather_idx) else n_dates - 1
        today_str = dates[today_idx]
        win_start = _resolve_win_start_idx(dates, today_idx)
        win_dates = dates[win_start:]

        dt = pd.to_datetime(dates)
        months = dt.month.to_numpy()
        is_winter_m = (months == 12) | (months <= 3)
        not_covid = np.ones(n_dates, dtype=bool)
        for c_start, c_end in COVID_EXCLUDE_WINDOWS:
            not_covid &= ~((dt >= pd.Timestamp(c_start)) & (dt <= pd.Timestamp(c_end)))

        muns_by_uls: Dict[str, List[Dict[str, Any]]] = {}
        muns_by_dist: Dict[str, List[Dict[str, Any]]] = {}
        mun_by_name: Dict[str, Dict[str, Any]] = {}
        for m in meta["municipalities_308"]:
            muns_by_uls.setdefault(m["uls"], []).append(m)
            muns_by_dist.setdefault(m["district"], []).append(m)
            mun_by_name.setdefault(m["name"], m)
        for u_m in meta["uls_41"]:
            if not muns_by_uls.get(u_m["id"]):
                muns_by_uls[u_m["id"]] = [mun_by_name[mn] for mn in u_m.get("municipalities", []) if mn in mun_by_name]
        mun_weather_cache: Dict[str, Dict[str, np.ndarray]] = {}

        nat_hol_full = (
            fit_national_holiday_eb_rel(
                dates,
                uls_piv,
                meta["uls_41"],
                weather_pivots,
                aq_pivots,
                resp_by_reg,
                ~provisional_mask,
                provisional_mask,
                mun_weather_cache=mun_weather_cache,
            )
            if use_v3_calendar
            else None
        )
        nat_prior_full = fit_mainland_national_prior(
            dates=dates,
            uls_piv=uls_piv,
            meta_uls_41=meta["uls_41"],
            weather_pivots=weather_pivots,
            aq_pivots=aq_pivots,
            resp_by_reg=resp_by_reg,
            train_mask=~provisional_mask,
            provisional_mask=provisional_mask,
            use_v3_calendar=use_v3_calendar,
            use_smooth_splines=use_smooth_splines,
            use_multihazard_v3=use_multihazard_v3,
            mun_weather_cache=mun_weather_cache,
        )

        # 1. Fit all 41 ULS/SRS (strictly sorted alphabetically)
        uls_results: Dict[str, Any] = {}
        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            is_island = ("Madeira" in uid) or ("Açores" in uid)
            macro = u["macro_region"]
            flu_key = MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional")
            resp_d = resp_by_reg.get(flu_key, resp_by_reg["Nacional"])
            flu_arr = resp_d["ili"]
            bias_c = ipma_bias.get(uid, 0.0)
            w = downscale_region_elderly_exposure(
                muns_by_uls.get(uid, []),
                u["lat"],
                u["lon"],
                u["elev_m"],
                weather_pivots,
                bias_c=bias_c,
                aq_pivots=aq_pivots,
                use_elderly_weights=use_elderly_exposure,
                mun_weather_cache=mun_weather_cache,
            )

            deaths_arr = uls_piv[uid].to_numpy(dtype=float) if uid in uls_piv.columns else np.full(n_dates, np.nan)
            up = (per_uls_params or {}).get(uid, {})
            u_lam = float(up.get("ridge_lambda", ridge_lambda))
            u_ar = float(up.get("ar_alpha", ar_alpha))
            u_hl = up.get("recency_half_life_yr", recency_half_life_yr)
            u_dow = bool(up.get("include_dow", include_dow))
            u_cal = bool(up.get("use_v3_calendar", use_v3_calendar))
            u_spl = bool(up.get("use_smooth_splines", use_smooth_splines))
            u_mh = bool(up.get("use_multihazard_v3", use_multihazard_v3))
            u_pw = 0.0 if is_island else float(up.get("prior_weight", 0.0))
            w_hyb = float(up.get("lgbm_weight", 0.0))

            fit = fit_serfling_and_dlnm(
                dates,
                deaths_arr,
                w,
                flu_arr,
                provisional_mask=provisional_mask,
                ridge_lambda=u_lam,
                recency_half_life_yr=u_hl,
                include_dow=u_dow,
                ar_alpha=u_ar,
                elderly_pct=float(u.get("elderly_pct", 23.0)),
                resp_extra=resp_d,
                use_v3_calendar=u_cal,
                use_smooth_splines=u_spl,
                use_multihazard_v3=u_mh,
                link_mode="additive",
                null_model=False,
                prior_weight=u_pw,
                national_prior_rel=nat_prior_full,
                nat_hol_rel=nat_hol_full if u_cal else None,
                is_island=is_island,
                compute_multistrata=True,
            )

            if w_hyb > 0.0 and hybrid_residuals and uid in hybrid_residuals:
                hyb_adj = w_hyb * hybrid_residuals[uid]
                pred_deaths = np.maximum(0.1, fit["pred_deaths"] + hyb_adj)
                pred_excess = pred_deaths - fit["baseline"]
                exc_prev = (
                    (pred_deaths - fit["baseline_structural"])
                    if u_mh
                    else np.maximum(0.0, pred_deaths - fit["baseline_structural"])
                )
                cal_m = (~np.isnan(deaths_arr)) & (~provisional_mask) & not_covid & is_winter_m
                artic, raw_stress, knots = compute_artic_score(
                    exc_prev,
                    fit["baseline"],
                    fit["sigma_r"],
                    w["tmin_c"],
                    fit["p25_cold"],
                    fit["p08_cold"],
                    w["phenom_code"],
                    elderly_pct=float(u.get("elderly_pct", 23.0)),
                    cal_mask=cal_m,
                    use_forward_window=True,
                    signed_subfloor=u_mh,
                    meteo_weight=0.06,
                )
                hw = 1.96 * np.sqrt(fit["phi_qp"] * np.maximum(pred_deaths, 0.25))
                pred_lo = np.maximum(0.0, pred_deaths - hw)
                pred_hi = pred_deaths + hw
                champion_model = up.get("champion_family", "Hybrid-v4.4 (EB-DLNM+LGBM)")
            else:
                pred_deaths = fit["pred_deaths"]
                pred_excess = fit["pred_excess"]
                pred_lo = fit["pred_lo"]
                pred_hi = fit["pred_hi"]
                artic = fit["artic"]
                raw_stress = fit["raw_stress"]
                knots = tuple(fit["artic_knots"])
                champion_model = up.get(
                    "champion_family",
                    "EB-DLNM-v4.4" if u_pw > 0.0 else "DLNM-v4.4-MultiStrata",
                )

            uls_results[uid] = {
                "meta": u,
                "bias_c": bias_c,
                "champion_model": champion_model,
                "link_mode": "eb_v44" if u_pw > 0.0 else "additive_v44",
                "tuned_lambda": u_lam,
                "tuned_prior_weight": u_pw,
                "tuned_ar_alpha": u_ar,
                "tuned_lgbm_weight": w_hyb,
                "p25_cold": fit["p25_cold"],
                "p08_cold": fit["p08_cold"],
                "sigma_r": fit["sigma_r"],
                "artic_knots": list(knots),
                "deaths_obs": deaths_arr,
                "baseline": fit["baseline"],
                "pred_deaths": pred_deaths,
                "pred_deaths_65p": fit["pred_deaths_65p"],
                "pred_lo": pred_lo,
                "pred_hi": pred_hi,
                "pred_excess": pred_excess,
                "excess_cold": fit["excess_cold"],
                "excess_phen": fit["excess_phen"],
                "excess_aq": fit["excess_aq"],
                "excess_flu": fit["excess_flu"],
                "mild_relief": fit["mild_relief"],
                "ar_offset": fit["ar_offset"],
                "artic": artic,
                "artic_65p": fit["artic_65p"],
                "artic_cr": fit["artic_cr"],
                "artic_frio": fit["artic_frio"],
                "prob_excess_15pct": fit["prob_excess_15pct"],
                "raw_stress": raw_stress,
                "weather": w,
                "flu": flu_arr,
                "ed_resp_pct": resp_d["ed_resp_pct"],
            }

        national_artic_mean = np.round(
            np.mean(np.vstack([r["artic"] for r in uls_results.values()]), axis=0), 1
        )

        # 2. Fit all 20 Districts/RA (strictly sorted alphabetically)
        dist_results: Dict[str, Any] = {}
        for d in sorted(meta["districts_20"], key=lambda x: pt_sort_key(x["name"])):
            did = d["id"]
            is_island_d = ("Madeira" in did) or ("Açores" in did)
            macro = d["macro_region"]
            flu_key = MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional")
            resp_d = resp_by_reg.get(flu_key, resp_by_reg["Nacional"])
            flu_arr = resp_d["ili"]
            w = downscale_region_elderly_exposure(
                muns_by_dist.get(did, []),
                d["lat"],
                d["lon"],
                d["elev_m"],
                weather_pivots,
                bias_c=0.0,
                aq_pivots=aq_pivots,
                use_elderly_weights=use_elderly_exposure,
                mun_weather_cache=mun_weather_cache,
            )
            deaths_arr = dist_piv[did].to_numpy(dtype=float) if did in dist_piv.columns else np.full(n_dates, np.nan)
            d_pw = 0.0 if is_island_d else 0.20
            fit = fit_serfling_and_dlnm(
                dates,
                deaths_arr,
                w,
                flu_arr,
                provisional_mask=provisional_mask,
                ridge_lambda=160.0 if is_island_d else ridge_lambda,
                recency_half_life_yr=recency_half_life_yr,
                include_dow=include_dow,
                ar_alpha=0.25,
                resp_extra=resp_d,
                use_v3_calendar=use_v3_calendar,
                use_smooth_splines=use_smooth_splines,
                use_multihazard_v3=use_multihazard_v3,
                link_mode="additive",
                prior_weight=d_pw,
                national_prior_rel=nat_prior_full,
                nat_hol_rel=nat_hol_full if use_v3_calendar else None,
                is_island=is_island_d,
                compute_multistrata=True,
            )
            dist_results[did] = {
                "meta": d,
                "bias_c": 0.0,
                "champion_model": "EB-DLNM-v4.4" if d_pw > 0.0 else "DLNM-v4.4-MultiStrata",
                "link_mode": "eb_v44" if d_pw > 0.0 else "additive_v44",
                "tuned_lambda": 160.0 if is_island_d else ridge_lambda,
                "tuned_prior_weight": d_pw,
                "tuned_ar_alpha": 0.25,
                "tuned_lgbm_weight": 0.0,
                "p25_cold": fit["p25_cold"],
                "p08_cold": fit["p08_cold"],
                "sigma_r": fit["sigma_r"],
                "artic_knots": fit["artic_knots"],
                "deaths_obs": deaths_arr,
                "baseline": fit["baseline"],
                "pred_deaths": fit["pred_deaths"],
                "pred_deaths_65p": fit["pred_deaths_65p"],
                "pred_lo": fit["pred_lo"],
                "pred_hi": fit["pred_hi"],
                "pred_excess": fit["pred_excess"],
                "excess_cold": fit["excess_cold"],
                "excess_phen": fit["excess_phen"],
                "excess_aq": fit["excess_aq"],
                "excess_flu": fit["excess_flu"],
                "mild_relief": fit["mild_relief"],
                "ar_offset": fit["ar_offset"],
                "artic": fit["artic"],
                "artic_65p": fit["artic_65p"],
                "artic_cr": fit["artic_cr"],
                "artic_frio": fit["artic_frio"],
                "prob_excess_15pct": fit["prob_excess_15pct"],
                "raw_stress": fit["raw_stress"],
                "weather": w,
                "flu": flu_arr,
                "ed_resp_pct": resp_d["ed_resp_pct"],
            }

        # 3. Downscale calibrated ARTIC (0 - 100) onto all 308 Municipalities
        mun_snapshots: Dict[str, Any] = {}
        name_counts: Dict[str, int] = {}
        for m in meta["municipalities_308"]:
            name_counts[m["name"]] = name_counts.get(m["name"], 0) + 1

        for m in sorted(meta["municipalities_308"], key=lambda x: pt_sort_key(x["name"])):
            mid = f"{m['name']} ({m['district']})" if name_counts[m["name"]] > 1 else m["name"]
            parent_uls = m["uls"]
            u_res = uls_results.get(parent_uls)
            if u_res is None:
                continue
            w_m = downscale_point_weather(m["lat"], m["lon"], m["elev_m"], weather_pivots, bias_c=u_res["bias_c"])
            aging_factor = float(
                np.clip((m.get("elderly_pct", 23.0) / max(u_res["meta"]["elderly_pct"], 15.0)), 0.88, 1.22)
            )
            tmin_w = w_m["tmin_c"][win_start:]
            phen_w = w_m["phenom_code"][win_start:]
            elev_cold_delta = np.clip((u_res["weather"]["tmin_c"][win_start:] - tmin_w) * 1.8, -5.0, 12.0)
            artic_m = np.clip(
                np.round(u_res["artic"][win_start:] * aging_factor + elev_cold_delta, 1),
                0.0,
                100.0,
            )
            mun_snapshots[mid] = {
                "meta": m,
                "artic": artic_m.tolist(),
                "tmin_c": np.round(tmin_w, 1).tolist(),
                "tmax_c": np.round(w_m["tmax_c"][win_start:], 1).tolist(),
                "tapp_min_c": np.round(w_m["tapp_min_c"][win_start:], 1).tolist(),
                "precip_mm": np.round(w_m["precip_mm"][win_start:], 1).tolist(),
                "wind_max_kmh": np.round(w_m["wind_max_kmh"][win_start:], 1).tolist(),
                "phenom_code": phen_w.tolist(),
            }

        nat_resp_meta = resp_by_reg.get("Nacional", {})
        aq_fc_end = ""
        try:
            r_aq_end = conn.execute("SELECT MAX(date) AS dmax FROM air_quality_daily").fetchone()
            aq_fc_end = str(r_aq_end["dmax"] or "") if r_aq_end else ""
        except Exception:
            pass

        return {
            "generated_at": utc_now_iso(),
            "today_date": today_str,
            "today_idx": today_idx,
            "provisional_cutoff_date": cons_cutoff,
            "data_cutoffs": {
                "today_date": today_str,
                "sico_consolidated_date": cons_cutoff,
                "sns_ed_csh_date": str(nat_resp_meta.get("last_ed_date", "")),
                "sns_csp_ili_date": str(nat_resp_meta.get("last_csp_date", "")),
                "weather_forecast_end_date": dates[-1] if dates else today_str,
                "aq_forecast_end_date": aq_fc_end,
            },
            "provisional_mask": provisional_mask.tolist(),
            "dates": dates,
            "is_forecast": is_fc.tolist(),
            "win_start": win_start,
            "win_dates": win_dates,
            "national_artic_mean": national_artic_mean.tolist(),
            "uls": uls_results,
            "districts": dist_results,
            "municipalities": mun_snapshots,
        }
    finally:
        if own_conn:
            conn.close()


def serialize_model_state(state: Dict[str, Any], path: Path = MODEL_STATE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dates = state["dates"]
    today_idx = state["today_idx"]
    win_start = state["win_start"]
    prov_mask = state.get("provisional_mask", [False] * len(dates))
    n_dates = len(dates)

    def _pack_region_dict(reg_dict: Dict[str, Any]) -> Dict[str, Any]:
        packed = {}
        for rid, r in reg_dict.items():
            obs_cons = []
            obs_prov = []
            for i, v in enumerate(r["deaths_obs"]):
                if v is None or math.isnan(v):
                    obs_cons.append(None)
                    obs_prov.append(None)
                elif prov_mask[i]:
                    obs_cons.append(None)
                    obs_prov.append(round(float(v), 1))
                else:
                    obs_cons.append(round(float(v), 1))
                    obs_prov.append(None)

            fc_artic = r["artic"][today_idx:]
            peak_artic_14d = float(np.max(fc_artic)) if len(fc_artic) else 0.0
            peak_idx = int(np.argmax(fc_artic)) if len(fc_artic) else 0
            peak_date_14d = dates[today_idx + peak_idx] if len(fc_artic) else state["today_date"]
            today_artic = float(r["artic"][today_idx])
            fc_artic_9d = r["artic"][today_idx : min(n_dates, today_idx + 9)]
            peak_artic_9d = float(np.max(fc_artic_9d)) if len(fc_artic_9d) else today_artic

            a65 = r.get("artic_65p", r["artic"])
            acr = r.get("artic_cr", r["artic"])
            afr = r.get("artic_frio", r["artic"])
            p15 = r.get("prob_excess_15pct", np.zeros(n_dates))
            pd65 = r.get("pred_deaths_65p", r["pred_deaths"] * 0.864)
            peak_a65_9d = float(np.max(a65[today_idx : min(n_dates, today_idx + 9)])) if len(fc_artic_9d) else float(a65[today_idx])
            peak_afr_9d = float(np.max(afr[today_idx : min(n_dates, today_idx + 9)])) if len(fc_artic_9d) else float(afr[today_idx])

            pm25_arr = r["weather"].get("pm25_mean", np.zeros(n_dates))
            solar_arr = r["weather"].get("solar_mj", np.zeros(n_dates))
            ed_arr = r.get("ed_resp_pct", np.zeros(n_dates))
            exc_aq_arr = r.get("excess_aq", np.zeros(n_dates))

            packed[rid] = {
                "meta": r["meta"],
                "bias_c": r["bias_c"],
                "champion_model": r["champion_model"],
                "link_mode": r.get("link_mode", "additive_v4"),
                "tuned_lambda": r.get("tuned_lambda", 45.0),
                "tuned_prior_weight": r.get("tuned_prior_weight", 0.0),
                "tuned_ar_alpha": r.get("tuned_ar_alpha", 0.0),
                "tuned_lgbm_weight": r.get("tuned_lgbm_weight", 0.0),
                "p25_cold": r["p25_cold"],
                "p08_cold": r["p08_cold"],
                "sigma_r": r["sigma_r"],
                "artic_knots": r.get("artic_knots", []),
                "summary": {
                    "today_artic": round(today_artic, 1),
                    "today_level": artic_to_level(today_artic),
                    "today_artic_65p": round(float(a65[today_idx]), 1),
                    "today_artic_cr": round(float(acr[today_idx]), 1),
                    "today_artic_frio": round(float(afr[today_idx]), 1),
                    "today_prob_exc15_pct": round(float(p15[today_idx]), 1),
                    "peak_artic_65p_9d": round(peak_a65_9d, 1),
                    "peak_artic_frio_9d": round(peak_afr_9d, 1),
                    "today_pred_deaths_65p": round(float(pd65[today_idx]), 1),
                    "today_tmin_c": round(float(r["weather"]["tmin_c"][today_idx]), 1),
                    "today_tmax_c": round(float(r["weather"]["tmax_c"][today_idx]), 1),
                    "today_tapp_min_c": round(float(r["weather"]["tapp_min_c"][today_idx]), 1),
                    "today_precip_mm": round(float(r["weather"]["precip_mm"][today_idx]), 1),
                    "today_wind_kmh": round(float(r["weather"]["wind_max_kmh"][today_idx]), 1),
                    "today_pm25": round(float(pm25_arr[today_idx]), 1),
                    "today_solar_mj": round(float(solar_arr[today_idx]), 1),
                    "today_ed_resp_pct": round(float(ed_arr[today_idx]), 1),
                    "today_phenom_code": int(r["weather"]["phenom_code"][today_idx]),
                    "today_phenom_label": PHENOMENON_LABELS.get(int(r["weather"]["phenom_code"][today_idx]), "Normal"),
                    "today_flu_ili": round(float(r["flu"][today_idx]), 1),
                    "today_pred_deaths": round(float(r["pred_deaths"][today_idx]), 1),
                    "today_baseline_deaths": round(float(r["baseline"][today_idx]), 1),
                    "today_excess_deaths": round(float(r["pred_excess"][today_idx]), 2),
                    "peak_artic_9d": round(peak_artic_9d, 1),
                    "peak_level_9d": artic_to_level(peak_artic_9d),
                    "peak_artic_14d": round(peak_artic_14d, 1),
                    "peak_level_14d": artic_to_level(peak_artic_14d),
                    "peak_date_14d": peak_date_14d,
                },
                "window_series": {
                    "artic": np.round(r["artic"][win_start:], 1).tolist(),
                    "artic_65p": np.round(a65[win_start:], 1).tolist(),
                    "artic_cr": np.round(acr[win_start:], 1).tolist(),
                    "artic_frio": np.round(afr[win_start:], 1).tolist(),
                    "prob_excess_15pct": np.round(p15[win_start:], 1).tolist(),
                    "deaths_obs": obs_cons[win_start:],
                    "deaths_provisional": obs_prov[win_start:],
                    "baseline": np.round(r["baseline"][win_start:], 2).tolist(),
                    "pred_deaths": np.round(r["pred_deaths"][win_start:], 2).tolist(),
                    "pred_lo": np.round(r["pred_lo"][win_start:], 2).tolist(),
                    "pred_hi": np.round(r["pred_hi"][win_start:], 2).tolist(),
                    "excess_cold": np.round(r["excess_cold"][win_start:], 2).tolist(),
                    "excess_phen": np.round(r["excess_phen"][win_start:], 2).tolist(),
                    "excess_aq": np.round(exc_aq_arr[win_start:], 2).tolist(),
                    "excess_flu": np.round(r["excess_flu"][win_start:], 2).tolist(),
                    "mild_relief": np.round(r.get("mild_relief", np.zeros(n_dates))[win_start:], 2).tolist(),
                    "ar_offset": np.round(r.get("ar_offset", np.zeros(n_dates))[win_start:], 2).tolist(),
                    "tmin_c": np.round(r["weather"]["tmin_c"][win_start:], 1).tolist(),
                    "tmax_c": np.round(r["weather"]["tmax_c"][win_start:], 1).tolist(),
                    "tapp_min_c": np.round(r["weather"]["tapp_min_c"][win_start:], 1).tolist(),
                    "precip_mm": np.round(r["weather"]["precip_mm"][win_start:], 1).tolist(),
                    "wind_max_kmh": np.round(r["weather"]["wind_max_kmh"][win_start:], 1).tolist(),
                    "pm25_mean": np.round(pm25_arr[win_start:], 1).tolist(),
                    "phenom_code": r["weather"]["phenom_code"][win_start:].tolist(),
                    "flu_ili": np.round(r["flu"][win_start:], 1).tolist(),
                },
                "full_history": {
                    "artic": np.round(r["artic"], 1).tolist(),
                    "artic_65p": np.round(a65, 1).tolist(),
                    "artic_cr": np.round(acr, 1).tolist(),
                    "artic_frio": np.round(afr, 1).tolist(),
                    "prob_excess_15pct": np.round(p15, 1).tolist(),
                    "deaths_obs": obs_cons,
                    "baseline": np.round(r["baseline"], 1).tolist(),
                    "pred_deaths": np.round(r["pred_deaths"], 1).tolist(),
                    "tmin_c": np.round(r["weather"]["tmin_c"], 1).tolist(),
                },
            }
        return packed

    seasons = sorted({s for s in (assign_winter_season(d) for d in dates) if s is not None and s >= "2014-2015"})
    payload = {
        "generated_at": state["generated_at"],
        "today_date": state["today_date"],
        "today_idx": state["today_idx"],
        "provisional_cutoff_date": state.get("provisional_cutoff_date", ""),
        "data_cutoffs": state.get("data_cutoffs", {}),
        "dates": dates,
        "is_forecast": state["is_forecast"],
        "win_start": win_start,
        "win_dates": state["win_dates"],
        "seasons": seasons,
        "national_artic_mean": state["national_artic_mean"],
        "uls": _pack_region_dict(state["uls"]),
        "districts": _pack_region_dict(state["districts"]),
        "municipalities": state["municipalities"],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path
