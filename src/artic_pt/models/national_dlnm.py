"""National Serfling + Two-Kink Distributed-Lag Non-Linear Model & ARTIC (0 - 100) Risk Index.

Models all 41 Portuguese Health Regions (39 Mainland ULS + SRS Acores + SESARAM Madeira),
all 20 Districts/Autonomous Regions, and downscales risk onto all 308 CAOP 2025 Municipalities.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from artic_pt.config import (
    DATA_CACHE_DIR,
    DATA_GEO_DIR,
    ARTIC_CRITICO,
    ARTIC_ELEVADO,
    ARTIC_MODERADO,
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
    sigma_r: float,
    tmin_c: np.ndarray,
    p25_cold: float,
    phenom_code: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute composite ARTIC (Índice ARTIC - Alerta de Risco Térmico e Impacto Climático, 0 - 100).

    Returns (artic, score_epi, h_meteo).
    """
    z_epi = np.maximum(0.0, pred_excess) / max(float(sigma_r), 0.5)
    score_epi = np.where(
        z_epi <= 1.645,
        60.0 * (z_epi / 1.645),
        60.0 + 20.0 * ((z_epi - 1.645) / (2.326 - 1.645)),
    )
    cold_anom = np.minimum(10.5, 1.4 * np.maximum(0.0, p25_cold - tmin_c))
    phen_bonus = np.vectorize(lambda c: PHENOMENON_HAZARD_BONUS.get(int(c), 0.0))(phenom_code)
    h_meteo = cold_anom + phen_bonus
    artic = np.clip(np.round(0.82 * score_epi + h_meteo, 1), 0.0, 100.0)
    return artic, score_epi, h_meteo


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
    """Load synoptic weather table as fast aligned numpy arrays indexed by date x anchor."""
    df = pd.read_sql_query(
        """
        SELECT anchor, date, grid_elev_m, tmin_c, tmax_c, tapp_min_c,
               precip_mm, wind_max_kmh, rh_max_pct, is_forecast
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

    mats = {}
    for col in ["tmin_c", "tmax_c", "tapp_min_c", "precip_mm", "wind_max_kmh", "rh_max_pct"]:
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


def compute_ipma_station_bias(conn, weather_pivots: Dict[str, Any], uls_meta: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute live temperature bias (IPMA physical station observed 24h min vs NWP downscaled) per ULS."""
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
) -> Dict[str, np.ndarray]:
    """Gaussian IDW downscaling from 22 synoptic anchors + elevation lapse rate (-0.0062 C/m)."""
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
    tapp_min = mats["tapp_min_c"] @ w + lapse_delta + bias_c
    precip = np.maximum(0.0, mats["precip_mm"] @ w)
    wind = np.maximum(0.0, mats["wind_max_kmh"] @ w)
    rh = np.clip(mats["rh_max_pct"] @ w, 10.0, 100.0)
    phenom = classify_phenomenon(tmin, tmax, tapp_min, precip, wind, rh, elev_m)

    return {
        "tmin_c": tmin,
        "tmax_c": tmax,
        "tapp_min_c": tapp_min,
        "precip_mm": precip,
        "wind_max_kmh": wind,
        "rh_max_pct": rh,
        "phenom_code": phenom,
    }


def load_regional_flu_series(conn, dates: List[str]) -> Dict[str, np.ndarray]:
    """Return aligned daily flu pressure (ili_equiv_index) per macro SNS region."""
    df = pd.read_sql_query(
        "SELECT region, date, ili_equiv_index, ed_resp_pct FROM sns_flu_regional_daily ORDER BY date",
        conn,
    )
    n = len(dates)
    idx = pd.Index(dates, name="date")
    out: Dict[str, np.ndarray] = {}
    if df.empty:
        for reg in ["Norte", "Centro", "LVT", "Alentejo", "Algarve", "Nacional"]:
            out[reg] = np.zeros(n, dtype=float)
        return out

    for reg in ["Norte", "Centro", "LVT", "Alentejo", "Algarve", "Nacional"]:
        sub = df[df["region"] == reg].set_index("date")["ili_equiv_index"]
        s = sub.reindex(idx).interpolate(limit=14).ffill(limit=21).fillna(0.0)
        s_smooth = s.rolling(7, min_periods=1).mean()
        out[reg] = np.clip(s_smooth.to_numpy(dtype=float), 0.0, 400.0)
    return out


def _harmonic_design(date_dt: pd.DatetimeIndex) -> np.ndarray:
    doy = date_dt.dayofyear.to_numpy(dtype=float)
    t_yr = (date_dt.year.to_numpy(dtype=float) - 2020.0) + (doy / 365.25)
    w1 = 2.0 * np.pi * doy / 365.25
    w2 = 4.0 * np.pi * doy / 365.25
    return np.column_stack([np.ones(len(doy)), t_yr, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])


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


def build_dlnm_design_matrix(
    w: Dict[str, np.ndarray],
    flu: np.ndarray,
    p25_cold: float,
    p08_cold: float,
) -> Tuple[np.ndarray, Dict[str, List[int]]]:
    tmin = w["tmin_c"]
    tapp = w["tapp_min_c"]
    precip = w["precip_mm"]

    cold_mild = np.maximum(0.0, p25_cold - tmin)
    cold_severe = np.maximum(0.0, p08_cold - tmin)
    wc_excess = np.maximum(0.0, (tmin - tapp) - 1.5) * (tmin < (p25_cold + 2.5))
    wet_cold = (precip >= 3.0).astype(float) * np.maximum(0.0, (p25_cold + 2.0) - tmin)
    flu_norm = np.maximum(0.0, flu) / 25.0

    lag_windows = [(0, 2), (3, 7), (8, 14), (15, 21)]
    cols = []
    groups = {"cold": [], "phenomena": [], "flu": []}

    for ls, le in lag_windows:
        groups["cold"].append(len(cols))
        cols.append(_build_lag_block(cold_mild, ls, le))
    for ls, le in lag_windows:
        groups["cold"].append(len(cols))
        cols.append(_build_lag_block(cold_severe, ls, le))
    for ls, le in [(0, 2), (3, 7), (8, 14)]:
        groups["phenomena"].append(len(cols))
        cols.append(_build_lag_block(wc_excess, ls, le))
    for ls, le in [(0, 3), (4, 10)]:
        groups["phenomena"].append(len(cols))
        cols.append(_build_lag_block(wet_cold, ls, le))
    for ls, le in [(0, 6), (7, 14)]:
        groups["flu"].append(len(cols))
        cols.append(_build_lag_block(flu_norm, ls, le))

    return np.column_stack(cols), groups


def fit_serfling_and_dlnm(
    dates: List[str],
    deaths: np.ndarray,
    w: Dict[str, np.ndarray],
    flu: np.ndarray,
    train_mask: Optional[np.ndarray] = None,
    ridge_lambda: float = 8.0,
) -> Dict[str, Any]:
    """Fit Serfling seasonal baseline + penalized NNLS Two-Kink DLNM + ARTIC (0 - 100)."""
    dt = pd.to_datetime(dates)
    n = len(dates)
    valid_obs = ~np.isnan(deaths)
    if train_mask is None:
        train_mask = valid_obs.copy()
    else:
        train_mask = train_mask & valid_obs

    not_covid = np.ones(n, dtype=bool)
    for c_start, c_end in COVID_EXCLUDE_WINDOWS:
        not_covid &= ~((dt >= pd.Timestamp(c_start)) & (dt <= pd.Timestamp(c_end)))

    H = _harmonic_design(dt)
    base_mask = train_mask & not_covid
    if int(base_mask.sum()) < 90:
        base_mask = valid_obs

    beta_h, *_ = np.linalg.lstsq(H[base_mask], deaths[base_mask], rcond=None)
    b0 = np.maximum(0.2, H @ beta_h)
    resid0 = deaths - b0
    months = dt.month.to_numpy()
    is_winter_m = (months >= 11) | (months <= 3)
    if int(base_mask.sum()) >= 180:
        q82 = float(np.nanpercentile(resid0[base_mask], 82))
        clean_mask = base_mask & (~(is_winter_m & (resid0 > q82)))
        if int(clean_mask.sum()) >= 90:
            beta_h, *_ = np.linalg.lstsq(H[clean_mask], deaths[clean_mask], rcond=None)

    baseline = np.maximum(0.2, H @ beta_h)
    res_base = deaths[base_mask] - baseline[base_mask]
    mad_sigma = 1.4826 * float(np.median(np.abs(res_base - np.median(res_base)))) if len(res_base) > 10 else 1.5
    mean_b = float(np.mean(baseline[base_mask])) if len(res_base) > 0 else 2.0
    sigma_r = max(mad_sigma, math.sqrt(max(mean_b, 1.0)), 0.85)

    hist_mask = train_mask if int(train_mask.sum()) > 120 else np.ones(n, dtype=bool)
    p25_cold = float(np.percentile(w["tmin_c"][hist_mask], 25))
    p08_cold = float(np.percentile(w["tmin_c"][hist_mask], 8))
    if p08_cold >= p25_cold - 0.5:
        p08_cold = p25_cold - 1.5

    X, groups = build_dlnm_design_matrix(w, flu, p25_cold, p08_cold)

    fit_mask = train_mask & not_covid & ((months >= 10) | (months <= 4))
    if int(fit_mask.sum()) < 60:
        fit_mask = train_mask & not_covid

    X_tr = np.nan_to_num(X[fit_mask], nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = np.nan_to_num(deaths[fit_mask] - baseline[fit_mask], nan=0.0, posinf=0.0, neginf=0.0)
    col_scale = np.maximum(np.std(X_tr, axis=0), 1e-4)
    X_std = np.nan_to_num(X_tr / col_scale, nan=0.0, posinf=0.0, neginf=0.0)
    p = X_std.shape[1]
    X_aug = np.vstack([X_std, math.sqrt(ridge_lambda) * np.eye(p)])
    y_aug = np.concatenate([y_tr, np.zeros(p)])
    coef_std, _ = nnls(X_aug, y_aug)
    coef = coef_std / col_scale

    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    excess_cold = X_clean[:, groups["cold"]] @ coef[groups["cold"]]
    excess_phen = X_clean[:, groups["phenomena"]] @ coef[groups["phenomena"]]
    excess_flu = X_clean[:, groups["flu"]] @ coef[groups["flu"]]
    pred_excess = excess_cold + excess_phen + excess_flu
    pred_deaths = baseline + pred_excess
    artic, score_epi, h_meteo = compute_artic_score(pred_excess, sigma_r, w["tmin_c"], p25_cold, w["phenom_code"])

    return {
        "beta_h": beta_h.tolist(),
        "coef": coef.tolist(),
        "p25_cold": round(p25_cold, 2),
        "p08_cold": round(p08_cold, 2),
        "sigma_r": round(sigma_r, 3),
        "baseline": baseline,
        "pred_deaths": pred_deaths,
        "pred_excess": pred_excess,
        "excess_cold": excess_cold,
        "excess_phen": excess_phen,
        "excess_flu": excess_flu,
        "artic": artic,
        "score_epi": score_epi,
        "h_meteo": h_meteo,
        "groups": groups,
    }


def _resolve_win_start_idx(dates: List[str], today_idx: int) -> int:
    """Start operational window strictly on December 1 of the current winter (zero pre-Dec-1 dates)."""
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
    ridge_lambda: float = 8.0,
    hybrid_weights: Optional[Dict[str, float]] = None,
    hybrid_residuals: Optional[Dict[str, np.ndarray]] = None,
    use_ipma_bias: bool = True,
) -> Dict[str, Any]:
    """Train and evaluate all 41 ULS, 20 Districts, and 308 Municipalities with ARTIC (0 - 100)."""
    own_conn = conn is None
    if own_conn:
        conn = get_connection()

    try:
        meta = load_national_metadata()
        weather_pivots = load_synoptic_weather_pivots(conn)
        dates = weather_pivots["dates"]
        is_fc = weather_pivots["is_forecast"]
        n_dates = len(dates)
        flu_by_reg = load_regional_flu_series(conn, dates)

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

        obs_weather_idx = np.where(is_fc == 0)[0]
        today_idx = int(obs_weather_idx[-1]) if len(obs_weather_idx) else n_dates - 1
        today_str = dates[today_idx]
        win_start = _resolve_win_start_idx(dates, today_idx)
        win_dates = dates[win_start:]

        # 1. Fit all 41 ULS/SRS (strictly sorted alphabetically)
        uls_results: Dict[str, Any] = {}
        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            macro = u["macro_region"]
            flu_key = MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional")
            flu_arr = flu_by_reg.get(flu_key, flu_by_reg["Nacional"])
            bias_c = ipma_bias.get(uid, 0.0)
            w = downscale_point_weather(u["lat"], u["lon"], u["elev_m"], weather_pivots, bias_c=bias_c)

            deaths_arr = uls_piv[uid].to_numpy(dtype=float) if uid in uls_piv.columns else np.full(n_dates, np.nan)
            fit = fit_serfling_and_dlnm(dates, deaths_arr, w, flu_arr, ridge_lambda=ridge_lambda)

            w_hyb = (hybrid_weights or {}).get(uid, 0.0)
            if w_hyb > 0.0 and hybrid_residuals and uid in hybrid_residuals:
                hyb_adj = w_hyb * hybrid_residuals[uid]
                pred_deaths = np.maximum(0.1, fit["pred_deaths"] + hyb_adj)
                pred_excess = pred_deaths - fit["baseline"]
                artic, score_epi, h_meteo = compute_artic_score(
                    pred_excess, fit["sigma_r"], w["tmin_c"], fit["p25_cold"], w["phenom_code"]
                )
                champion_model = "Adaptive-Hybrid (DLNM+LGBM)"
            else:
                pred_deaths = fit["pred_deaths"]
                pred_excess = fit["pred_excess"]
                artic = fit["artic"]
                score_epi = fit["score_epi"]
                h_meteo = fit["h_meteo"]
                champion_model = "Mechanistic-DLNM"

            uls_results[uid] = {
                "meta": u,
                "bias_c": bias_c,
                "champion_model": champion_model,
                "p25_cold": fit["p25_cold"],
                "p08_cold": fit["p08_cold"],
                "sigma_r": fit["sigma_r"],
                "deaths_obs": deaths_arr,
                "baseline": fit["baseline"],
                "pred_deaths": pred_deaths,
                "pred_excess": pred_excess,
                "excess_cold": fit["excess_cold"],
                "excess_phen": fit["excess_phen"],
                "excess_flu": fit["excess_flu"],
                "artic": artic,
                "score_epi": score_epi,
                "h_meteo": h_meteo,
                "weather": w,
                "flu": flu_arr,
            }

        # National mean ARTIC curve across all 41 ULS for multi-winter comparison
        national_artic_mean = np.round(
            np.mean(np.vstack([r["artic"] for r in uls_results.values()]), axis=0), 1
        )

        # 2. Fit all 20 Districts/RA (strictly sorted alphabetically)
        dist_results: Dict[str, Any] = {}
        for d in sorted(meta["districts_20"], key=lambda x: pt_sort_key(x["name"])):
            did = d["id"]
            macro = d["macro_region"]
            flu_key = MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional")
            flu_arr = flu_by_reg.get(flu_key, flu_by_reg["Nacional"])
            w = downscale_point_weather(d["lat"], d["lon"], d["elev_m"], weather_pivots, bias_c=0.0)
            deaths_arr = dist_piv[did].to_numpy(dtype=float) if did in dist_piv.columns else np.full(n_dates, np.nan)
            fit = fit_serfling_and_dlnm(dates, deaths_arr, w, flu_arr, ridge_lambda=ridge_lambda)
            dist_results[did] = {
                "meta": d,
                "bias_c": 0.0,
                "champion_model": "Mechanistic-DLNM",
                "p25_cold": fit["p25_cold"],
                "p08_cold": fit["p08_cold"],
                "sigma_r": fit["sigma_r"],
                "deaths_obs": deaths_arr,
                "baseline": fit["baseline"],
                "pred_deaths": fit["pred_deaths"],
                "pred_excess": fit["pred_excess"],
                "excess_cold": fit["excess_cold"],
                "excess_phen": fit["excess_phen"],
                "excess_flu": fit["excess_flu"],
                "artic": fit["artic"],
                "score_epi": fit["score_epi"],
                "h_meteo": fit["h_meteo"],
                "weather": w,
                "flu": flu_arr,
            }

        # 3. Downscale ARTIC (0 - 100) onto all 308 Municipalities (window: win_start .. end)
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
                np.clip((m.get("elderly_pct", 23.0) / max(u_res["meta"]["elderly_pct"], 15.0)), 0.85, 1.25)
            )
            tmin_w = w_m["tmin_c"][win_start:]
            phen_w = w_m["phenom_code"][win_start:]
            cold_anom_m = np.minimum(10.5, 1.4 * np.maximum(0.0, u_res["p25_cold"] - tmin_w))
            phen_bonus_m = np.vectorize(lambda c: PHENOMENON_HAZARD_BONUS.get(int(c), 0.0))(phen_w)
            h_meteo_m = cold_anom_m + phen_bonus_m
            artic_m = np.clip(
                np.round(0.82 * u_res["score_epi"][win_start:] * aging_factor + h_meteo_m, 1),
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
    """Serialize compact national model state to JSON for instant FastAPI startup & serving."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dates = state["dates"]
    today_idx = state["today_idx"]
    win_start = state["win_start"]
    n_dates = len(dates)

    def _pack_region_dict(reg_dict: Dict[str, Any]) -> Dict[str, Any]:
        packed = {}
        for rid, r in reg_dict.items():
            obs = [None if (v is None or math.isnan(v)) else round(float(v), 1) for v in r["deaths_obs"]]
            fc_artic = r["artic"][today_idx:]
            peak_artic_14d = float(np.max(fc_artic)) if len(fc_artic) else 0.0
            peak_idx = int(np.argmax(fc_artic)) if len(fc_artic) else 0
            peak_date_14d = dates[today_idx + peak_idx] if len(fc_artic) else state["today_date"]
            today_artic = float(r["artic"][today_idx])
            fc_artic_9d = r["artic"][today_idx : min(n_dates, today_idx + 9)]
            peak_artic_9d = float(np.max(fc_artic_9d)) if len(fc_artic_9d) else today_artic

            packed[rid] = {
                "meta": r["meta"],
                "bias_c": r["bias_c"],
                "champion_model": r["champion_model"],
                "p25_cold": r["p25_cold"],
                "p08_cold": r["p08_cold"],
                "sigma_r": r["sigma_r"],
                "summary": {
                    "today_artic": round(today_artic, 1),
                    "today_level": artic_to_level(today_artic),
                    "today_tmin_c": round(float(r["weather"]["tmin_c"][today_idx]), 1),
                    "today_tmax_c": round(float(r["weather"]["tmax_c"][today_idx]), 1),
                    "today_tapp_min_c": round(float(r["weather"]["tapp_min_c"][today_idx]), 1),
                    "today_precip_mm": round(float(r["weather"]["precip_mm"][today_idx]), 1),
                    "today_wind_kmh": round(float(r["weather"]["wind_max_kmh"][today_idx]), 1),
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
                    "deaths_obs": obs[win_start:],
                    "baseline": np.round(r["baseline"][win_start:], 2).tolist(),
                    "pred_deaths": np.round(r["pred_deaths"][win_start:], 2).tolist(),
                    "excess_cold": np.round(r["excess_cold"][win_start:], 2).tolist(),
                    "excess_phen": np.round(r["excess_phen"][win_start:], 2).tolist(),
                    "excess_flu": np.round(r["excess_flu"][win_start:], 2).tolist(),
                    "tmin_c": np.round(r["weather"]["tmin_c"][win_start:], 1).tolist(),
                    "tmax_c": np.round(r["weather"]["tmax_c"][win_start:], 1).tolist(),
                    "tapp_min_c": np.round(r["weather"]["tapp_min_c"][win_start:], 1).tolist(),
                    "precip_mm": np.round(r["weather"]["precip_mm"][win_start:], 1).tolist(),
                    "wind_max_kmh": np.round(r["weather"]["wind_max_kmh"][win_start:], 1).tolist(),
                    "phenom_code": r["weather"]["phenom_code"][win_start:].tolist(),
                    "flu_ili": np.round(r["flu"][win_start:], 1).tolist(),
                },
                "full_history": {
                    "artic": np.round(r["artic"], 1).tolist(),
                    "deaths_obs": obs,
                    "baseline": np.round(r["baseline"], 1).tolist(),
                    "pred_deaths": np.round(r["pred_deaths"], 1).tolist(),
                    "tmin_c": np.round(r["weather"]["tmin_c"], 1).tolist(),
                },
            }
        return packed

    seasons = sorted({s for s in (assign_winter_season(d) for d in dates) if s is not None and s >= "2017-2018"})
    payload = {
        "generated_at": state["generated_at"],
        "today_date": state["today_date"],
        "today_idx": state["today_idx"],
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
