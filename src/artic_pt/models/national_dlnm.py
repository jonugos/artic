"""National Serfling + Multi-Hazard Distributed-Lag Non-Linear Model & Calibrated ARTIC (0 - 100) Index (v3.0).

Models all 41 Portuguese Health Regions (39 Mainland ULS + SRS Acores + SESARAM Madeira),
all 20 Districts/Autonomous Regions, and downscales risk onto all 308 CAOP 2025 Municipalities.
Integrates 11-var biometeorology, CAMS/Open-Meteo Air Quality (PM2.5/NO2), SNS 24/7 ED (CSH) + CSP,
ECDC ERVISS lab virology, and DGS eVM/SICO mortality with 3-harmonic/holiday calendar calibration,
smooth log-knot lag splines, and additive vs quasi-Poisson log-link selection.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls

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
    """Identify right-censored provisional SICO registration days (D-1, D-0 or <78% recent median).

    Returns (is_provisional_bool_array, last_consolidated_date_str).
    """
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
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    """Compute empirically calibrated composite ARTIC (0 - 100) risk index.

    Combines strictly causal 3-day trailing expected mortality burden (85% weight,
    elderly-vulnerability adjusted) with distributed-lag thermal & phenomenon memory
    (15% weight, lags 0 - 14d so post-cold-spell warm-up days do not prematurely drop).
    Anchors regional winter (Dec - Mar) training quantiles with physical excess floors.
    """
    exc_3d = pd.Series(np.maximum(0.0, pred_excess)).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    elderly_vuln = float(np.clip(elderly_pct / 23.0, 0.90, 1.18))
    rel_exc = (100.0 * exc_3d / np.maximum(baseline, 0.8)) * elderly_vuln
    z_spell = exc_3d / max(0.38 * float(sigma_r), 0.35)

    cold_anom = 0.45 * np.maximum(0.0, p25_cold - tmin_c) + 0.65 * np.maximum(0.0, p08_cold - tmin_c)
    cold_lagged = (
        0.30 * _build_lag_block(cold_anom, 0, 2)
        + 0.45 * _build_lag_block(cold_anom, 3, 7)
        + 0.25 * _build_lag_block(cold_anom, 8, 14)
    )
    phen_raw = np.vectorize(lambda c: PHENOMENON_HAZARD_BONUS.get(int(c), 0.0))(phenom_code)
    phen_lagged = 0.50 * phen_raw + 0.50 * _build_lag_block(phen_raw, 1, 5)
    meteo_mem = cold_lagged + 0.45 * phen_lagged

    raw_stress = np.nan_to_num(
        0.68 * z_spell + 0.17 * (rel_exc / 10.0) + 0.15 * meteo_mem,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if knots is None:
        ref = raw_stress[cal_mask] if (cal_mask is not None and int(cal_mask.sum()) >= 60) else raw_stress
        p50 = float(np.percentile(ref, 50))
        p82 = float(np.percentile(ref, 82))
        p95 = float(np.percentile(ref, 95))
        p99 = float(np.percentile(ref, 99))
        q50 = max(p50, 0.35)
        q82 = max(p82, q50 + 0.45, 0.95)
        q95 = max(p95, q82 + 0.55, 1.65)
        q99 = max(p99, q95 + 0.65, 2.40)
        knots = (round(q50, 3), round(q82, 3), round(q95, 3), round(q99, 3))
    else:
        q50, q82, q95, q99 = knots

    xp = np.array([0.0, q50, q82, q95, q99, q99 * 1.45], dtype=float)
    fp = np.array([2.0, 22.0, 35.0, 60.0, 80.0, 98.0], dtype=float)
    artic = np.clip(np.round(np.interp(raw_stress, xp, fp), 1), 0.0, 100.0)
    return artic, raw_stress, knots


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

    # Compute sensible fallbacks if any extended biometeorology column is partially null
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
            s = piv[anc]
            med_val = float(s.median()) if s.notna().any() else 0.0
            s_interp = s.interpolate(limit=7).bfill()
            vals = s_interp.to_numpy(dtype=float)
            # AR(1) damp forward beyond last observed/forecast AQ day (+5d .. +14d) toward anchor median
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


def _ar1_damp_tail(series: pd.Series, phi: float = 0.92, clip_max: float = 400.0) -> np.ndarray:
    """Interpolate interior gaps (<=14d) and smoothly AR(1)-damp forecast tail instead of flat ffill."""
    s = series.interpolate(limit=14)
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


def load_regional_respiratory_series(conn, dates: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """Load SNS CSP ILI, 24/7 Hospital ED (CSH) respiratory %, ED wait time, and ECDC ERVISS virology."""
    n = len(dates)
    idx = pd.Index(dates, name="date")
    dt = pd.to_datetime(dates)
    iso = dt.isocalendar()
    yw_keys = [f"{int(y)}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]

    # ECDC ERVISS weekly Portugal virology mapped to daily dates
    erviss_arr = np.zeros(n, dtype=float)
    try:
        ev_df = pd.read_sql_query(
            "SELECT year_week, composite_viral_pct FROM virology_national_weekly ORDER BY year_week",
            conn,
        )
        if not ev_df.empty:
            ev_map = dict(zip(ev_df["year_week"], ev_df["composite_viral_pct"]))
            raw_ev = pd.Series([ev_map.get(k, np.nan) for k in yw_keys], index=idx)
            erviss_arr = _ar1_damp_tail(raw_ev, phi=0.95, clip_max=100.0)
    except Exception:
        pass

    df = pd.read_sql_query(
        "SELECT region, date, ili_equiv_index, ed_resp_pct, ed_wait_min FROM sns_flu_regional_daily ORDER BY date",
        conn,
    )
    out: Dict[str, Dict[str, np.ndarray]] = {}
    regions = ["Norte", "Centro", "LVT", "Alentejo", "Algarve", "Nacional"]
    if df.empty:
        for reg in regions:
            out[reg] = {
                "ili": np.zeros(n, dtype=float),
                "ed_resp_pct": np.zeros(n, dtype=float),
                "ed_wait_min": np.zeros(n, dtype=float),
                "erviss_comp": erviss_arr.copy(),
            }
        return out

    for reg in regions:
        sub = df[df["region"] == reg].set_index("date")
        ili = _ar1_damp_tail(sub["ili_equiv_index"].reindex(idx), phi=0.92, clip_max=400.0) if "ili_equiv_index" in sub else np.zeros(n)
        ed_r = _ar1_damp_tail(sub["ed_resp_pct"].reindex(idx), phi=0.93, clip_max=80.0) if "ed_resp_pct" in sub else np.zeros(n)
        ed_w = _ar1_damp_tail(sub["ed_wait_min"].reindex(idx), phi=0.90, clip_max=600.0) if "ed_wait_min" in sub else np.zeros(n)
        out[reg] = {
            "ili": ili,
            "ed_resp_pct": ed_r,
            "ed_wait_min": ed_w,
            "erviss_comp": erviss_arr.copy(),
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


def _v3_calendar_basis(date_dt: pd.DatetimeIndex) -> np.ndarray:
    """3rd seasonal harmonic + periodic year-end holiday surge kernels (Dec 24 - Jan 15)."""
    doy = date_dt.dayofyear.to_numpy(dtype=float)
    w3 = 6.0 * np.pi * doy / 365.25
    # Periodic distance to Jan 1 (doy=1) and Jan 10 (doy=10)
    dist_ny = ((doy - 1.0 + 182.625) % 365.25) - 182.625
    dist_post_ny = ((doy - 10.0 + 182.625) % 365.25) - 182.625
    hol_peak1 = np.exp(-0.5 * (dist_ny / 5.0) ** 2)
    hol_peak2 = np.exp(-0.5 * (dist_post_ny / 7.5) ** 2)
    return np.column_stack([np.sin(w3), np.cos(w3), hol_peak1, hol_peak2])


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


def _build_tent_lag_basis(x: np.ndarray, knots: Tuple[int, ...] = (0, 2, 6, 13, 21)) -> List[np.ndarray]:
    """Smooth piecewise-linear (tent) distributed-lag basis functions over lags 0..max(knots)."""
    n = len(x)
    max_lag = int(knots[-1])
    k_arr = np.array(knots, dtype=float)
    m = len(knots)
    # Precompute lag matrix weights (m x (max_lag + 1))
    W = np.zeros((m, max_lag + 1), dtype=float)
    for lag in range(max_lag + 1):
        for j in range(m):
            if lag == knots[j]:
                W[j, lag] = 1.0
            elif j > 0 and knots[j - 1] < lag < knots[j]:
                W[j, lag] = (lag - knots[j - 1]) / float(knots[j] - knots[j - 1])
            elif j < m - 1 and knots[j] < lag < knots[j + 1]:
                W[j, lag] = (knots[j + 1] - lag) / float(knots[j + 1] - knots[j])
    # Normalize each tent so scale matches average exposure per day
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
) -> Tuple[np.ndarray, Dict[str, List[int]]]:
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
    flu_norm = np.maximum(0.0, flu) / 25.0

    ed_resp = resp_extra.get("ed_resp_pct") if resp_extra else None
    erviss_c = resp_extra.get("erviss_comp") if resp_extra else None
    ed_norm = np.maximum(0.0, ed_resp) / 10.0 if ed_resp is not None else np.zeros_like(flu_norm)
    erviss_norm = np.maximum(0.0, erviss_c) / 15.0 if erviss_c is not None else np.zeros_like(flu_norm)

    flu_signal = np.maximum(flu_norm, ed_norm) if use_multihazard_v3 else flu_norm
    cold_flu_synergy = (_build_lag_block(cold_mild, 0, 7) * _build_lag_block(flu_signal, 0, 7)) / 3.0

    cols: List[np.ndarray] = []
    groups: Dict[str, List[int]] = {"cold": [], "phenomena": [], "air_quality": [], "flu": []}

    # 1. Cold exposure distributed lags
    if use_smooth_splines:
        for b in _build_tent_lag_basis(cold_mild, (0, 2, 6, 13, 21)):
            groups["cold"].append(len(cols))
            cols.append(b)
        for b in _build_tent_lag_basis(cold_severe, (0, 2, 6, 13, 21)):
            groups["cold"].append(len(cols))
            cols.append(b)
        for b in _build_tent_lag_basis(hdd_excess, (0, 4, 12)):
            groups["cold"].append(len(cols))
            cols.append(b)
    else:
        for ls, le in [(0, 2), (3, 7), (8, 14), (15, 21)]:
            groups["cold"].append(len(cols))
            cols.append(_build_lag_block(cold_mild, ls, le))
        for ls, le in [(0, 2), (3, 7), (8, 14), (15, 21)]:
            groups["cold"].append(len(cols))
            cols.append(_build_lag_block(cold_severe, ls, le))

    for ls, le in [(0, 3), (4, 10)]:
        groups["cold"].append(len(cols))
        cols.append(_build_lag_block(day_cold, ls, le))

    # 2. Meteorological phenomena & extended biometeorology
    for ls, le in [(0, 2), (3, 7), (8, 14)]:
        groups["phenomena"].append(len(cols))
        cols.append(_build_lag_block(wc_excess, ls, le))
    for ls, le in [(0, 3), (4, 10)]:
        groups["phenomena"].append(len(cols))
        cols.append(_build_lag_block(wet_cold, ls, le))
    for ls, le in [(0, 2), (3, 6)]:
        groups["phenomena"].append(len(cols))
        cols.append(_build_lag_block(cold_shock, ls, le))

    if use_multihazard_v3:
        solar_mj = w.get("solar_mj", np.full_like(tmin, 10.0))
        abs_hum = w.get("abs_humidity_gm3", np.full_like(tmin, 8.0))
        low_solar_cold = np.maximum(0.0, 6.5 - solar_mj) * (tmin < (p25_cold + 2.0)) / 3.0
        dry_cold_air = np.maximum(0.0, 6.0 - abs_hum) * (tmin < (p25_cold + 2.0)) / 2.0
        for ls, le in [(0, 3), (4, 10)]:
            groups["phenomena"].append(len(cols))
            cols.append(_build_lag_block(low_solar_cold, ls, le))
        for ls, le in [(0, 4), (5, 12)]:
            groups["phenomena"].append(len(cols))
            cols.append(_build_lag_block(dry_cold_air, ls, le))

        # 3. Air Quality (CAMS PM2.5 / NO2 WHO 24h thresholds)
        pm25 = w.get("pm25_mean", np.zeros_like(tmin))
        no2 = w.get("no2_mean", np.zeros_like(tmin))
        pm25_exc = np.maximum(0.0, pm25 - 15.0) / 10.0
        no2_exc = np.maximum(0.0, no2 - 25.0) / 15.0
        pm25_cold = pm25_exc * (tmin < (p25_cold + 2.0)).astype(float)
        for ls, le in [(0, 2), (3, 6), (7, 12)]:
            groups["air_quality"].append(len(cols))
            cols.append(_build_lag_block(pm25_exc, ls, le))
        for ls, le in [(0, 2), (3, 6)]:
            groups["air_quality"].append(len(cols))
            cols.append(_build_lag_block(no2_exc, ls, le))
        groups["air_quality"].append(len(cols))
        cols.append(_build_lag_block(pm25_cold, 0, 5))

    # 4. Respiratory / Virological circulation (CSP ILI + 24/7 Hospital ED + ECDC ERVISS)
    for ls, le in [(0, 6), (7, 14)]:
        groups["flu"].append(len(cols))
        cols.append(_build_lag_block(flu_norm, ls, le))
    if use_multihazard_v3:
        for ls, le in [(0, 5), (6, 12)]:
            groups["flu"].append(len(cols))
            cols.append(_build_lag_block(ed_norm, ls, le))
        for ls, le in [(0, 7), (8, 14)]:
            groups["flu"].append(len(cols))
            cols.append(_build_lag_block(erviss_norm, ls, le))
    groups["flu"].append(len(cols))
    cols.append(cold_flu_synergy)

    return np.column_stack(cols), groups


def _compute_causal_ar_offset(
    deaths: np.ndarray,
    pred_base_dlnm: np.ndarray,
    cons_obs_mask: np.ndarray,
    ar_alpha: float,
    ar_decay: float = 0.82,
) -> np.ndarray:
    """Strictly causal consolidated-SICO residual state calibration (uses [t-9..t-2] only)."""
    n = len(deaths)
    if ar_alpha <= 0.0:
        return np.zeros(n, dtype=float)

    raw_res = np.where(cons_obs_mask, deaths - pred_base_dlnm, np.nan)
    offsets = np.zeros(n, dtype=float)
    last_cons_idx = int(np.where(cons_obs_mask)[0][-1]) if np.any(cons_obs_mask) else -1
    last_state = 0.0

    for t in range(n):
        if t <= last_cons_idx + 2:
            lo = max(0, t - 9)
            hi = max(0, t - 2)
            win = raw_res[lo : hi + 1]
            valid = win[~np.isnan(win)]
            if len(valid) >= 3:
                w = np.power(0.85, np.arange(len(valid) - 1, -1, -1))
                state = float(np.dot(valid, w) / w.sum())
                offsets[t] = ar_alpha * state
                if t == last_cons_idx + 2:
                    last_state = state
            else:
                offsets[t] = 0.0
        else:
            lead = t - (last_cons_idx + 2)
            offsets[t] = ar_alpha * last_state * (ar_decay ** lead)
    return offsets


def fit_serfling_and_dlnm(
    dates: List[str],
    deaths: np.ndarray,
    w: Dict[str, np.ndarray],
    flu: np.ndarray,
    train_mask: Optional[np.ndarray] = None,
    provisional_mask: Optional[np.ndarray] = None,
    ridge_lambda: float = 12.0,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    ar_alpha: float = 0.0,
    ar_decay: float = 0.82,
    elderly_pct: float = 23.0,
    resp_extra: Optional[Dict[str, np.ndarray]] = None,
    use_v3_calendar: bool = True,
    use_smooth_splines: bool = True,
    use_multihazard_v3: bool = True,
    link_mode: str = "additive",
    null_model: bool = False,
) -> Dict[str, Any]:
    """Fit recency-weighted Serfling baseline + v3.0 Multi-Hazard DLNM + optional causal AR + calibrated ARTIC."""
    dt = pd.to_datetime(dates)
    n = len(dates)
    prov = provisional_mask if provisional_mask is not None else np.zeros(n, dtype=bool)
    cons_obs = (~np.isnan(deaths)) & (~prov)

    if train_mask is None:
        tr_eff = cons_obs.copy()
    else:
        tr_eff = train_mask & cons_obs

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

    # Centered day-of-week effect (estimated strictly on training set)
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

    # v3.0 Calendar refinement: 3rd harmonic + Dec 24 - Jan 15 holiday surge kernel (regularized WLS on tr_eff)
    hol_adj = np.zeros(n, dtype=float)
    if use_v3_calendar and int(base_mask.sum()) >= 180:
        C_mat = _v3_calendar_basis(dt)
        sw_c = np.sqrt(sw_all[base_mask])
        C_tr = C_mat[base_mask] * sw_c[:, None]
        y_c = (deaths[base_mask] - baseline[base_mask] - dow_adj[base_mask]) * sw_c
        # Ridge penalty keeps small ULS stable while capturing strong holiday surge in larger ULS
        lam_cal = 12.0
        gram = C_tr.T @ C_tr + lam_cal * np.eye(C_mat.shape[1])
        rhs = C_tr.T @ y_c
        try:
            beta_c = np.linalg.solve(gram, rhs)
            # Holiday kernels (cols 2, 3) are non-negative (prevent artifactual negative dips)
            beta_c[2] = max(0.0, float(beta_c[2]))
            beta_c[3] = max(0.0, float(beta_c[3]))
            hol_adj = C_mat @ beta_c
        except Exception:
            hol_adj = np.zeros(n, dtype=float)

    calendar_adj = dow_adj + hol_adj
    baseline_cal = np.maximum(0.2, baseline + calendar_adj)

    hist_mask = tr_eff if int(tr_eff.sum()) > 120 else np.ones(n, dtype=bool)
    p25_cold = float(np.percentile(w["tmin_c"][hist_mask], 25))
    p08_cold = float(np.percentile(w["tmin_c"][hist_mask], 8))
    p25_tmax = float(np.percentile(w["tmax_c"][hist_mask], 25))
    tmean_arr = w.get("tmean_c", 0.5 * (w["tmin_c"] + w["tmax_c"]))
    p25_tmean = float(np.percentile(tmean_arr[hist_mask], 25))
    if p08_cold >= p25_cold - 0.5:
        p08_cold = p25_cold - 1.5

    X, groups = build_dlnm_design_matrix(
        w,
        flu,
        p25_cold,
        p08_cold,
        p25_tmax=p25_tmax,
        p25_tmean=p25_tmean,
        resp_extra=resp_extra,
        use_smooth_splines=use_smooth_splines,
        use_multihazard_v3=use_multihazard_v3,
    )
    p = X.shape[1]

    if null_model:
        coef = np.zeros(p, dtype=float)
        excess_cold = np.zeros(n, dtype=float)
        excess_phen = np.zeros(n, dtype=float)
        excess_aq = np.zeros(n, dtype=float)
        excess_flu = np.zeros(n, dtype=float)
        pred_base_dlnm = baseline_cal.copy()
    else:
        fit_mask = tr_eff & not_covid & ((months >= 10) | (months <= 4))
        if int(fit_mask.sum()) < 60:
            fit_mask = tr_eff & not_covid

        X_tr = np.nan_to_num(X[fit_mask], nan=0.0, posinf=0.0, neginf=0.0)
        col_scale = np.maximum(np.std(X_tr, axis=0), 1e-4)
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if link_mode == "log_poisson":
            # Multiplicative Quasi-Poisson log-link: log((y + 0.5) / (mu_cal + 0.5)) = X * beta, beta >= 0
            mu_tr = np.maximum(0.5, baseline_cal[fit_mask])
            y_log_tr = np.log(np.maximum(0.5, deaths[fit_mask] + 0.5) / (mu_tr + 0.5))
            # Variance weighting proportional to mu_tr * recency_weight
            w_pois = np.sqrt(sw_all[fit_mask] * (mu_tr / max(float(np.mean(mu_tr)), 1.0)))
            X_std = np.nan_to_num((X_tr / col_scale) * w_pois[:, None], nan=0.0, posinf=0.0, neginf=0.0)
            y_std = np.nan_to_num(y_log_tr * w_pois, nan=0.0, posinf=0.0, neginf=0.0)
            X_aug = np.vstack([X_std, math.sqrt(ridge_lambda) * np.eye(p)])
            y_aug = np.concatenate([y_std, np.zeros(p)])
            coef_std, _ = nnls(X_aug, y_aug)
            coef = coef_std / col_scale

            eta_cold = X_clean[:, groups["cold"]] @ coef[groups["cold"]] if groups["cold"] else np.zeros(n)
            eta_phen = X_clean[:, groups["phenomena"]] @ coef[groups["phenomena"]] if groups["phenomena"] else np.zeros(n)
            eta_aq = X_clean[:, groups["air_quality"]] @ coef[groups["air_quality"]] if groups["air_quality"] else np.zeros(n)
            eta_flu = X_clean[:, groups["flu"]] @ coef[groups["flu"]] if groups["flu"] else np.zeros(n)
            eta_tot = np.clip(eta_cold + eta_phen + eta_aq + eta_flu, 0.0, 1.35)
            pred_base_dlnm = np.maximum(0.1, baseline_cal * np.exp(eta_tot))
            pred_excess_dlnm = np.maximum(0.0, pred_base_dlnm - baseline_cal)
            denom = np.maximum(eta_cold + eta_phen + eta_aq + eta_flu, 1e-9)
            excess_cold = pred_excess_dlnm * (eta_cold / denom)
            excess_phen = pred_excess_dlnm * (eta_phen / denom)
            excess_aq = pred_excess_dlnm * (eta_aq / denom)
            excess_flu = pred_excess_dlnm * (eta_flu / denom)
        else:
            y_tr = np.nan_to_num(deaths[fit_mask] - baseline_cal[fit_mask], nan=0.0, posinf=0.0, neginf=0.0)
            sw_fit = np.sqrt(sw_all[fit_mask])
            X_std = np.nan_to_num((X_tr / col_scale) * sw_fit[:, None], nan=0.0, posinf=0.0, neginf=0.0)
            y_std = y_tr * sw_fit
            X_aug = np.vstack([X_std, math.sqrt(ridge_lambda) * np.eye(p)])
            y_aug = np.concatenate([y_std, np.zeros(p)])
            coef_std, _ = nnls(X_aug, y_aug)
            coef = coef_std / col_scale

            excess_cold = X_clean[:, groups["cold"]] @ coef[groups["cold"]] if groups["cold"] else np.zeros(n)
            excess_phen = X_clean[:, groups["phenomena"]] @ coef[groups["phenomena"]] if groups["phenomena"] else np.zeros(n)
            excess_aq = X_clean[:, groups["air_quality"]] @ coef[groups["air_quality"]] if groups["air_quality"] else np.zeros(n)
            excess_flu = X_clean[:, groups["flu"]] @ coef[groups["flu"]] if groups["flu"] else np.zeros(n)
            pred_excess_dlnm = excess_cold + excess_phen + excess_aq + excess_flu
            pred_base_dlnm = np.maximum(0.1, baseline_cal + pred_excess_dlnm)

    ar_offset = _compute_causal_ar_offset(deaths, pred_base_dlnm, cons_obs & not_covid, ar_alpha=ar_alpha, ar_decay=ar_decay)
    pred_deaths = np.maximum(0.1, pred_base_dlnm + ar_offset)
    pred_excess = pred_deaths - baseline

    cal_mask = tr_eff & not_covid & is_winter_m
    artic, raw_stress, knots = compute_artic_score(
        pred_excess,
        baseline,
        sigma_r,
        w["tmin_c"],
        p25_cold,
        p08_cold,
        w["phenom_code"],
        elderly_pct=elderly_pct,
        cal_mask=cal_mask,
    )

    pred_lo = np.maximum(0.0, pred_deaths - 1.645 * sigma_r)
    pred_hi = pred_deaths + 1.645 * sigma_r

    return {
        "beta_h": beta_h.tolist(),
        "coef": coef.tolist(),
        "p25_cold": round(p25_cold, 2),
        "p08_cold": round(p08_cold, 2),
        "sigma_r": round(sigma_r, 3),
        "artic_knots": list(knots),
        "link_mode": "null_gate" if null_model else link_mode,
        "baseline": baseline,
        "pred_deaths": pred_deaths,
        "pred_lo": pred_lo,
        "pred_hi": pred_hi,
        "pred_excess": pred_excess,
        "excess_cold": excess_cold,
        "excess_phen": excess_phen,
        "excess_aq": excess_aq,
        "excess_flu": excess_flu,
        "artic": artic,
        "raw_stress": raw_stress,
        "groups": groups,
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
    ridge_lambda: float = 12.0,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    ar_alpha: float = 0.0,
    use_v3_calendar: bool = True,
    use_smooth_splines: bool = True,
    use_multihazard_v3: bool = True,
    per_uls_params: Optional[Dict[str, Dict[str, Any]]] = None,
    hybrid_residuals: Optional[Dict[str, np.ndarray]] = None,
    use_ipma_bias: bool = True,
) -> Dict[str, Any]:
    """Train and evaluate all 41 ULS, 20 Districts, and 308 Municipalities with calibrated ARTIC v3.0 (0 - 100)."""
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

        # 1. Fit all 41 ULS/SRS (strictly sorted alphabetically)
        uls_results: Dict[str, Any] = {}
        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            macro = u["macro_region"]
            flu_key = MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional")
            resp_d = resp_by_reg.get(flu_key, resp_by_reg["Nacional"])
            flu_arr = resp_d["ili"]
            bias_c = ipma_bias.get(uid, 0.0)
            w = downscale_point_weather(
                u["lat"], u["lon"], u["elev_m"], weather_pivots, bias_c=bias_c, aq_pivots=aq_pivots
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
            u_link = str(up.get("link_mode", "additive"))
            u_null = bool(up.get("null_model", False))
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
                link_mode=u_link,
                null_model=u_null,
            )

            if w_hyb > 0.0 and hybrid_residuals and uid in hybrid_residuals:
                hyb_adj = w_hyb * hybrid_residuals[uid]
                pred_deaths = np.maximum(0.1, fit["pred_deaths"] + hyb_adj)
                pred_excess = pred_deaths - fit["baseline"]
                cal_m = (~np.isnan(deaths_arr)) & (~provisional_mask) & not_covid & is_winter_m
                artic, raw_stress, knots = compute_artic_score(
                    pred_excess,
                    fit["baseline"],
                    fit["sigma_r"],
                    w["tmin_c"],
                    fit["p25_cold"],
                    fit["p08_cold"],
                    w["phenom_code"],
                    elderly_pct=float(u.get("elderly_pct", 23.0)),
                    cal_mask=cal_m,
                )
                pred_lo = np.maximum(0.0, pred_deaths - 1.645 * fit["sigma_r"])
                pred_hi = pred_deaths + 1.645 * fit["sigma_r"]
                champion_model = up.get("champion_family", "Hybrid-Stack v3.0 (DLNM+AR+LGBM)")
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
                    "Serfling-NullGate" if u_null else ("DLNM-LogPoisson" if u_link == "log_poisson" else "DLNM-StateCalibrated"),
                )

            uls_results[uid] = {
                "meta": u,
                "bias_c": bias_c,
                "champion_model": champion_model,
                "link_mode": fit["link_mode"],
                "tuned_lambda": u_lam,
                "tuned_ar_alpha": u_ar,
                "tuned_lgbm_weight": w_hyb,
                "p25_cold": fit["p25_cold"],
                "p08_cold": fit["p08_cold"],
                "sigma_r": fit["sigma_r"],
                "artic_knots": list(knots),
                "deaths_obs": deaths_arr,
                "baseline": fit["baseline"],
                "pred_deaths": pred_deaths,
                "pred_lo": pred_lo,
                "pred_hi": pred_hi,
                "pred_excess": pred_excess,
                "excess_cold": fit["excess_cold"],
                "excess_phen": fit["excess_phen"],
                "excess_aq": fit["excess_aq"],
                "excess_flu": fit["excess_flu"],
                "artic": artic,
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
            macro = d["macro_region"]
            flu_key = MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional")
            resp_d = resp_by_reg.get(flu_key, resp_by_reg["Nacional"])
            flu_arr = resp_d["ili"]
            w = downscale_point_weather(
                d["lat"], d["lon"], d["elev_m"], weather_pivots, bias_c=0.0, aq_pivots=aq_pivots
            )
            deaths_arr = dist_piv[did].to_numpy(dtype=float) if did in dist_piv.columns else np.full(n_dates, np.nan)
            fit = fit_serfling_and_dlnm(
                dates,
                deaths_arr,
                w,
                flu_arr,
                provisional_mask=provisional_mask,
                ridge_lambda=ridge_lambda,
                recency_half_life_yr=recency_half_life_yr,
                include_dow=include_dow,
                ar_alpha=0.25,
                resp_extra=resp_d,
                use_v3_calendar=use_v3_calendar,
                use_smooth_splines=use_smooth_splines,
                use_multihazard_v3=use_multihazard_v3,
            )
            dist_results[did] = {
                "meta": d,
                "bias_c": 0.0,
                "champion_model": "DLNM-v3.0-StateCalibrated",
                "link_mode": fit["link_mode"],
                "tuned_lambda": ridge_lambda,
                "tuned_ar_alpha": 0.25,
                "tuned_lgbm_weight": 0.0,
                "p25_cold": fit["p25_cold"],
                "p08_cold": fit["p08_cold"],
                "sigma_r": fit["sigma_r"],
                "artic_knots": fit["artic_knots"],
                "deaths_obs": deaths_arr,
                "baseline": fit["baseline"],
                "pred_deaths": fit["pred_deaths"],
                "pred_lo": fit["pred_lo"],
                "pred_hi": fit["pred_hi"],
                "pred_excess": fit["pred_excess"],
                "excess_cold": fit["excess_cold"],
                "excess_phen": fit["excess_phen"],
                "excess_aq": fit["excess_aq"],
                "excess_flu": fit["excess_flu"],
                "artic": fit["artic"],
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

        return {
            "generated_at": utc_now_iso(),
            "today_date": today_str,
            "today_idx": today_idx,
            "provisional_cutoff_date": cons_cutoff,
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

            pm25_arr = r["weather"].get("pm25_mean", np.zeros(n_dates))
            solar_arr = r["weather"].get("solar_mj", np.zeros(n_dates))
            ed_arr = r.get("ed_resp_pct", np.zeros(n_dates))
            exc_aq_arr = r.get("excess_aq", np.zeros(n_dates))

            packed[rid] = {
                "meta": r["meta"],
                "bias_c": r["bias_c"],
                "champion_model": r["champion_model"],
                "link_mode": r.get("link_mode", "additive"),
                "tuned_lambda": r.get("tuned_lambda", 12.0),
                "tuned_ar_alpha": r.get("tuned_ar_alpha", 0.0),
                "tuned_lgbm_weight": r.get("tuned_lgbm_weight", 0.0),
                "p25_cold": r["p25_cold"],
                "p08_cold": r["p08_cold"],
                "sigma_r": r["sigma_r"],
                "artic_knots": r.get("artic_knots", []),
                "summary": {
                    "today_artic": round(today_artic, 1),
                    "today_level": artic_to_level(today_artic),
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
