"""Strict Real-Time As-Of Issuance (t_now) Operational NWP Hindcast Validation (D+0 Nowcast..D+7) & True National Clinical-Feed Outage Failover Audit for ARTIC v4.4."""

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.config import DATA_CACHE_DIR, MACRO_TO_SNS_FLU_REGION, pt_sort_key
from artic_pt.data.db import get_connection, utc_now_iso
from artic_pt.data.nwp_hindcast import sync_nwp_hindcasts
from artic_pt.learning.self_improver import AUDIT_REPORT_PATH
from artic_pt.models.national_dlnm import (
    COVID_EXCLUDE_WINDOWS,
    _build_lag_block,
    _build_tent_lag_basis,
    _calibrate_excess15_probability,
    _compute_causal_ar_offset,
    compute_artic_score,
    compute_ipma_station_bias,
    detect_provisional_sico_mask,
    downscale_region_elderly_exposure,
    fit_mainland_national_prior,
    fit_national_holiday_eb_rel,
    fit_serfling_and_dlnm,
    load_air_quality_pivots,
    load_national_metadata,
    load_regional_respiratory_series,
    load_synoptic_weather_pivots,
    precompute_dlnm_fold,
    solve_precomputed_dlnm,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT_PATH = DATA_CACHE_DIR / "nwp_hindcast_validation.json"

# Empirical real-world publication latencies observed in Portuguese public open APIs at issuance day t_now
SICO_PUB_LAG = 3   # SICO consolidated mortality (t_now - 3; D-2..D-0 provisional)
ED_PUB_LAG = 3     # SNS Transparency Portal 24/7 Hospital ED (CSH)
CSP_PUB_LAG = 4    # SNS Transparency Portal Primary Care ILI (CSP)
AQ_OBS_LAG = 1     # CAMS Air Quality observation cutoff before operational forecast


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    d = y - p
    return float(math.sqrt(float(np.mean(d * d))))


def _project_causal_shift(arr: np.ndarray, shift: int, phi: float) -> np.ndarray:
    """Project a series causally forward by `shift` days via AR(1) damping from t - shift."""
    if shift <= 0:
        return arr.copy()
    n = len(arr)
    out = np.zeros(n, dtype=float)
    if shift < n:
        out[shift:] = arr[:-shift] * (phi ** shift)
        out[:shift] = arr[0] * (phi ** shift)
    return out


def _build_lag_block_nwp(
    obs_arr: np.ndarray,
    lead_map: Dict[int, np.ndarray],
    lag_start: int,
    lag_end: int,
    lead_k: int,
) -> np.ndarray:
    """Strictly causal distributed lag average at forecast lead_k:
    lags >= lead_k come from observed history (<= t_now); lags < lead_k come from archived ECMWF IFS run at lead (lead_k - lag).
    """
    n = len(obs_arr)
    acc = np.zeros(n, dtype=float)
    cnt = lag_end - lag_start + 1
    for lag in range(lag_start, lag_end + 1):
        src = obs_arr if (lead_k <= 0 or lag >= lead_k) else lead_map[min(max(lead_k - lag, 1), 7)]
        if lag == 0:
            acc += src
        else:
            acc[lag:] += src[:-lag]
            acc[:lag] += src[0]
    return acc / float(cnt)


def _build_tent_lag_basis_nwp(
    obs_arr: np.ndarray,
    lead_map: Dict[int, np.ndarray],
    knots: Tuple[int, ...],
    lead_k: int,
) -> List[np.ndarray]:
    n = len(obs_arr)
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
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1.0)

    out: List[np.ndarray] = []
    for j in range(m):
        acc = np.zeros(n, dtype=float)
        for lag in range(max_lag + 1):
            w_jl = W[j, lag]
            if w_jl <= 0.0:
                continue
            src = obs_arr if (lead_k <= 0 or lag >= lead_k) else lead_map[min(max(lead_k - lag, 1), 7)]
            if lag == 0:
                acc += w_jl * src
            else:
                acc[lag:] += w_jl * src[:-lag]
                acc[:lag] += w_jl * src[0]
        out.append(acc)
    return out


def _build_nwp_design_for_lead(
    w_obs: Dict[str, np.ndarray],
    w_leads: Dict[int, Dict[str, np.ndarray]],
    flu_obs: np.ndarray,
    ed_anom_obs: np.ndarray,
    p68_cold: float,
    p25_cold: float,
    p08_cold: float,
    p25_tmax: float,
    p25_tmean: float,
    p80_pm25: float,
    p80_no2: float,
    p50_tmean_win: float,
    lead_k: int,
    strict_asof: bool = True,
    is_island: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact causal Stage-2 design matrix X_k and mild-relief matrix W_k for forecast lead_k.

    When strict_asof=True, enforces real-world publication latencies present at issuance day t_now = t - lead_k:
    CSP frozen at t_now - 4 (shift = lead_k + 4), 24/7 ED CSH frozen at t_now - 3 (shift = lead_k + 3),
    CAMS AQ projected from t_now - 1 (shift = lead_k + 1).
    """
    def _t_series(w_d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        tm = w_d["tmin_c"]
        tx = w_d["tmax_c"]
        tmn = w_d.get("tmean_c", 0.5 * (tm + tx))
        tap = w_d["tapp_min_c"]
        pr = w_d["precip_mm"]
        c_mild = np.maximum(0.0, p25_cold - tm)
        c_sev = np.maximum(0.0, p08_cold - tm)
        c_sub = np.maximum(0.0, p68_cold - tm)
        d_cold = np.maximum(0.0, p25_tmax - tx)
        hdd = np.maximum(0.0, p25_tmean - tmn)
        tm_p7 = _build_lag_block(tm, 2, 8)
        c_shock = np.maximum(0.0, (tm_p7 - tm) - 2.5) * (tm < (p25_cold + 2.0))
        wc_exc = np.maximum(0.0, (tm - tap) - 1.5) * (tm < (p25_cold + 2.5))
        wet_c = (pr >= 3.0).astype(float) * np.maximum(0.0, (p25_cold + 2.0) - tm)
        warm_w = np.maximum(0.0, tmn - p50_tmean_win)
        return {
            "cold_mild": c_mild,
            "cold_severe": c_sev,
            "c_sub_mmt": c_sub,
            "day_cold": d_cold,
            "hdd_excess": hdd,
            "cold_shock": c_shock,
            "wc_excess": wc_exc,
            "wet_cold": wet_c,
            "warm_win": warm_w,
        }

    obs_f = _t_series(w_obs)
    lead_f = {m: _t_series(w_leads[m]) for m in range(1, 8)}

    def _lmap(key: str) -> Dict[int, np.ndarray]:
        return {m: lead_f[m][key] for m in range(1, 8)}

    cols: List[np.ndarray] = []
    # 1. Cold biological distributed lags
    cols.extend(_build_tent_lag_basis_nwp(obs_f["cold_mild"], _lmap("cold_mild"), (1, 3, 6, 11, 18), lead_k)[1:])
    cols.extend(_build_tent_lag_basis_nwp(obs_f["cold_severe"], _lmap("cold_severe"), (1, 3, 6, 11, 18), lead_k)[1:])
    for ls, le in [(0, 3), (4, 10)]:
        cols.append(_build_lag_block_nwp(obs_f["day_cold"], _lmap("day_cold"), ls, le, lead_k))
    cols.append(_build_lag_block_nwp(obs_f["hdd_excess"], _lmap("hdd_excess"), 2, 8, lead_k))
    for ls, le in [(2, 8), (9, 16)]:
        cols.append(_build_lag_block_nwp(obs_f["c_sub_mmt"], _lmap("c_sub_mmt"), ls, le, lead_k))

    # 2. Meteorological phenomena
    for ls, le in [(1, 6), (7, 14)]:
        cols.append(_build_lag_block_nwp(obs_f["wc_excess"], _lmap("wc_excess"), ls, le, lead_k))
    cols.append(_build_lag_block_nwp(obs_f["wet_cold"], _lmap("wet_cold"), 1, 7, lead_k))
    for ls, le in [(0, 3), (4, 8)]:
        cols.append(_build_lag_block_nwp(obs_f["cold_shock"], _lmap("cold_shock"), ls, le, lead_k))

    # 3. Air quality (strictly causal AR(1) projection from t_now - AQ_OBS_LAG when strict_asof)
    aq_shift = (lead_k + AQ_OBS_LAG) if strict_asof else (lead_k if lead_k > 0 else 0)
    pm25_c = _project_causal_shift(w_obs.get("pm25_mean", np.zeros_like(w_obs["tmin_c"])), aq_shift, phi=0.80)
    no2_c = _project_causal_shift(w_obs.get("no2_mean", np.zeros_like(w_obs["tmin_c"])), aq_shift, phi=0.80)
    pm25_exc = np.clip(pm25_c - p80_pm25, 0.0, 25.0) / 8.0
    no2_exc = np.clip(no2_c - p80_no2, 0.0, 35.0) / 12.0
    cols.append(_build_lag_block(pm25_exc, 0, 5))
    cols.append(_build_lag_block(no2_exc, 0, 4))

    # 4. Respiratory circulation (strictly frozen at real-world publication availability as of t_now = t - lead_k)
    csp_shift = (lead_k + CSP_PUB_LAG) if strict_asof else 0
    ed_shift = (lead_k + ED_PUB_LAG) if strict_asof else 0
    flu_c = _project_causal_shift(np.maximum(0.0, flu_obs), csp_shift, phi=0.92) / 25.0
    for ls, le in [(0, 6), (7, 14)]:
        cols.append(_build_lag_block(flu_c, ls, le))
    c_mild_2_9 = _build_lag_block_nwp(obs_f["cold_mild"], _lmap("cold_mild"), 2, 9, lead_k)
    cols.append((c_mild_2_9 * _build_lag_block(flu_c, 0, 7)) / 3.0)
    if not is_island:
        eda_c = _project_causal_shift(np.maximum(0.0, ed_anom_obs), ed_shift, phi=0.93) / 5.0
        cols.append(_build_lag_block(eda_c, 0, 5))
        cols.append(_build_lag_block(eda_c, 6, 13))

    X_k = np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)
    W_k = np.nan_to_num(
        np.column_stack(
            [
                -_build_lag_block_nwp(obs_f["warm_win"], _lmap("warm_win"), 1, 7, lead_k),
                -_build_lag_block_nwp(obs_f["warm_win"], _lmap("warm_win"), 8, 16, lead_k),
            ]
        ),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return X_k, W_k


def load_nwp_lead_pivots(conn, weather_pivots: Dict[str, Any]) -> Tuple[Dict[int, Dict[str, Any]], np.ndarray]:
    dates = weather_pivots["dates"]
    anchors = weather_pivots["anchors"]
    df = pd.read_sql_query(
        """
        SELECT anchor, date, lead_days, tmin_c, tmax_c, tmean_c
        FROM nwp_hindcast_daily
        ORDER BY date, anchor
        """,
        conn,
    )
    if df.empty:
        raise RuntimeError("nwp_hindcast_daily is empty. Run sync_nwp_hindcasts first.")

    lead_pivots: Dict[int, Dict[str, Any]] = {}
    avail_mask = np.ones(len(dates), dtype=bool)
    for k in range(1, 8):
        sub = df[df["lead_days"] == k]
        mats_k = {col: weather_pivots["mats"][col].copy() for col in weather_pivots["mats"]}
        for col in ["tmin_c", "tmax_c", "tmean_c"]:
            piv = sub.pivot(index="date", columns="anchor", values=col).reindex(index=dates, columns=anchors)
            if col == "tmin_c":
                has_k = piv.notna().mean(axis=1).to_numpy(dtype=float) >= 0.85
                avail_mask &= has_k
            arr_k = piv.to_numpy(dtype=float)
            obs_arr = weather_pivots["mats"][col]
            mats_k[col] = np.where(np.isnan(arr_k), obs_arr, arr_k)
        mats_k["tapp_min_c"] = mats_k["tmin_c"] - (weather_pivots["mats"]["tmin_c"] - weather_pivots["mats"]["tapp_min_c"])
        mats_k["tapp_mean_c"] = mats_k["tmean_c"] - (weather_pivots["mats"]["tmean_c"] - weather_pivots["mats"]["tapp_mean_c"])
        lead_pivots[k] = {
            "dates": dates,
            "anchors": anchors,
            "anchor_lats": weather_pivots["anchor_lats"],
            "anchor_lons": weather_pivots["anchor_lons"],
            "anchor_elevs": weather_pivots["anchor_elevs"],
            "is_forecast": weather_pivots["is_forecast"],
            "mats": mats_k,
        }
    return lead_pivots, avail_mask


def run_validation() -> Dict[str, Any]:
    conn = get_connection()
    try:
        sync_info = sync_nwp_hindcasts(conn, force=False)
        logger.info("NWP hindcast sync status: %s", sync_info)

        meta = load_national_metadata()
        weather_pivots = load_synoptic_weather_pivots(conn)
        dates = weather_pivots["dates"]
        dt = pd.to_datetime(dates)
        months = dt.month.to_numpy()
        is_winter = (months == 12) | (months <= 3)

        lead_pivots, nwp_avail = load_nwp_lead_pivots(conn, weather_pivots)
        aq_pivots = load_air_quality_pivots(conn, dates)
        resp_by_reg = load_regional_respiratory_series(conn, dates)
        ipma_bias = compute_ipma_station_bias(conn, weather_pivots, meta["uls_41"])

        sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
        uls_piv = sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)
        provisional_mask, cons_cutoff = detect_provisional_sico_mask(dates, uls_piv)

        audit = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8")) if AUDIT_REPORT_PATH.exists() else {}
        per_uls_audit = audit.get("per_uls", {})

        outer_tr = dt < pd.Timestamp("2023-11-01")
        outer_te_full = (dt >= pd.Timestamp("2023-12-01")) & is_winter & (~provisional_mask)
        nwp_eval_mask = (dt >= pd.Timestamp("2024-12-01")) & is_winter & (~provisional_mask) & nwp_avail

        muns_by_uls: Dict[str, List[Dict[str, Any]]] = {}
        mun_by_name: Dict[str, Dict[str, Any]] = {}
        for m in meta["municipalities_308"]:
            muns_by_uls.setdefault(m["uls"], []).append(m)
            mun_by_name.setdefault(m["name"], m)
        for u_m in meta["uls_41"]:
            if not muns_by_uls.get(u_m["id"]):
                muns_by_uls[u_m["id"]] = [mun_by_name[mn] for mn in u_m.get("municipalities", []) if mn in mun_by_name]

        mun_cache_obs: Dict[str, Dict[str, np.ndarray]] = {}
        mun_cache_lead: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {k: {} for k in range(1, 8)}

        nat_hol_outer = fit_national_holiday_eb_rel(
            dates, uls_piv, meta["uls_41"], weather_pivots, aq_pivots, resp_by_reg,
            outer_tr & (~provisional_mask), provisional_mask, mun_weather_cache=mun_cache_obs,
        )
        nat_prior_outer = fit_mainland_national_prior(
            dates=dates, uls_piv=uls_piv, meta_uls_41=meta["uls_41"],
            weather_pivots=weather_pivots, aq_pivots=aq_pivots, resp_by_reg=resp_by_reg,
            train_mask=outer_tr & (~provisional_mask), provisional_mask=provisional_mask,
            mun_weather_cache=mun_cache_obs,
        )

        # True national SNS portal outage priors (BOTH local ULS and Mainland National Prior lose clinical feeds on >= 2023-12-01!)
        outage_mask = dt >= pd.Timestamp("2023-12-01")
        resp_failover_all = {
            reg: {
                **rd,
                "ili": np.where(outage_mask, 0.0, rd["ili"]),
                "ed_anom": np.where(outage_mask, 0.0, rd["ed_anom"]),
                "ed_resp_pct": np.where(outage_mask, 0.0, rd["ed_resp_pct"]),
                "clinical_avail": np.where(outage_mask, False, rd["clinical_avail"]),
            }
            for reg, rd in resp_by_reg.items()
        }
        resp_naive_all = {
            reg: {
                **rd,
                "clinical_avail": np.ones(len(dates), dtype=bool),
            }
            for reg, rd in resp_failover_all.items()
        }
        nat_prior_failover = fit_mainland_national_prior(
            dates=dates, uls_piv=uls_piv, meta_uls_41=meta["uls_41"],
            weather_pivots=weather_pivots, aq_pivots=aq_pivots, resp_by_reg=resp_failover_all,
            train_mask=outer_tr & (~provisional_mask), provisional_mask=provisional_mask,
            mun_weather_cache=mun_cache_obs,
        )
        nat_prior_naive = fit_mainland_national_prior(
            dates=dates, uls_piv=uls_piv, meta_uls_41=meta["uls_41"],
            weather_pivots=weather_pivots, aq_pivots=aq_pivots, resp_by_reg=resp_naive_all,
            train_mask=outer_tr & (~provisional_mask), provisional_mask=provisional_mask,
            mun_weather_cache=mun_cache_obs,
        )

        # Fit Mainland National Prior weights once for lag-stitched As-Of NWP projection
        mainland_ids = [
            u["id"] for u in meta["uls_41"]
            if ("Madeira" not in u["id"]) and ("Açores" not in u["id"]) and (u["id"] in uls_piv.columns)
        ]
        nat_y = uls_piv[mainland_ids].sum(axis=1, min_count=10).to_numpy(dtype=float)
        mainland_muns = [m for m in meta["municipalities_308"] if m.get("district") not in ("Açores", "Madeira")]
        w_nat_obs = downscale_region_elderly_exposure(
            mainland_muns, 39.6, -8.4, 220.0, weather_pivots, bias_c=0.0, aq_pivots=aq_pivots, mun_weather_cache=mun_cache_obs
        )
        w_nat_leads = {
            k: downscale_region_elderly_exposure(
                mainland_muns, 39.6, -8.4, 220.0, lead_pivots[k], bias_c=0.0, aq_pivots=aq_pivots, mun_weather_cache=mun_cache_lead[k]
            )
            for k in range(1, 8)
        }
        resp_nat = resp_by_reg.get("Nacional", next(iter(resp_by_reg.values())))
        pre_nat = precompute_dlnm_fold(
            dates, nat_y, w_nat_obs, resp_nat["ili"],
            train_mask=outer_tr & (~provisional_mask), provisional_mask=provisional_mask,
            resp_extra=resp_nat, nat_hol_rel=nat_hol_outer, is_island=False,
        )
        sol_nat = solve_precomputed_dlnm(pre_nat, ridge_lambda=15.0)
        nat_exc_pos = sol_nat["excess_cold"] + sol_nat["excess_phen"] + sol_nat["excess_aq"] + sol_nat["excess_flu"]
        nat_harv_col = -_build_lag_block(np.maximum(0.0, nat_exc_pos), 18, 35)
        W_nat_all = np.nan_to_num(np.column_stack([pre_nat["W_clean"], nat_harv_col]), nan=0.0)
        W_nat_tr = W_nat_all[pre_nat["fit_mask"]]
        w_nat_sc = np.maximum(np.std(W_nat_tr, axis=0), 1e-4)
        bw_nat_std, _ = nnls(
            np.vstack([(W_nat_tr / w_nat_sc) * pre_nat["sw_fit"][:, None], math.sqrt(120.0) * np.eye(3)]),
            np.concatenate([pre_nat["y_std"] - nat_exc_pos[pre_nat["fit_mask"]] * pre_nat["sw_fit"], np.zeros(3)]),
        )
        bw_nat = bw_nat_std / w_nat_sc
        nat_hist = pre_nat["tr_eff"]
        nat_p25_tx = float(np.percentile(w_nat_obs["tmax_c"][nat_hist], 25))
        nat_p25_tm = float(np.percentile(w_nat_obs["tmean_c"][nat_hist], 25))
        nat_p80_pm = float(np.percentile(w_nat_obs["pm25_mean"][nat_hist], 80)) if np.any(w_nat_obs["pm25_mean"][nat_hist] > 0) else 12.0
        nat_p80_no = float(np.percentile(w_nat_obs["no2_mean"][nat_hist], 80)) if np.any(w_nat_obs["no2_mean"][nat_hist] > 0) else 18.0
        nat_p50_win = float(np.percentile(w_nat_obs["tmean_c"][nat_hist & is_winter], 50))
        nat_denom = np.maximum(pre_nat["baseline"], 10.0)

        nat_prior_asof_by_lead: Dict[int, np.ndarray] = {}
        for k in range(0, 8):
            Xk_n, Wk_n = _build_nwp_design_for_lead(
                w_nat_obs, w_nat_leads, resp_nat["ili"], resp_nat["ed_anom"],
                pre_nat["p68_cold"], pre_nat["p25_cold"], pre_nat["p08_cold"],
                nat_p25_tx, nat_p25_tm, nat_p80_pm, nat_p80_no, nat_p50_win, k, strict_asof=True, is_island=False,
            )
            ep_k = Xk_n @ sol_nat["coef"]
            harv_k = -_build_lag_block(np.maximum(0.0, ep_k), 18, 35)
            mr_k = np.column_stack([Wk_n, harv_k]) @ bw_nat
            nat_prior_asof_by_lead[k] = (ep_k + mr_k) / nat_denom

        # Ex-post reference national prior at k=0 (observed archive)
        X0_ex, W0_ex = _build_nwp_design_for_lead(
            w_nat_obs, w_nat_leads, resp_nat["ili"], resp_nat["ed_anom"],
            pre_nat["p68_cold"], pre_nat["p25_cold"], pre_nat["p08_cold"],
            nat_p25_tx, nat_p25_tm, nat_p80_pm, nat_p80_no, nat_p50_win, 0, strict_asof=False, is_island=False,
        )
        ep0_ex = X0_ex @ sol_nat["coef"]
        nat_prior_expost = (ep0_ex + np.column_stack([W0_ex, -_build_lag_block(np.maximum(0.0, ep0_ex), 18, 35)]) @ bw_nat) / nat_denom

        eval_leads = [0, 1, 3, 5, 7]
        ar_fwd_scale = 0.45 + 0.35 * 0.82 + 0.20 * (0.82 ** 2)

        def _empty_bucket():
            return {
                "rmse_base": [], "rmse_pred": [], "rmse_3d_base": [], "rmse_3d_pred": [],
                "auc": [], "pr_auc": [], "brier": [], "tmin_mae": [], "tmean_mae": [],
            }

        lead_metrics_asof = {k: _empty_bucket() for k in eval_leads}
        expost_metrics = _empty_bucket()

        nat_obs_sum = np.zeros(len(dates), dtype=float)
        nat_base_sum = np.zeros(len(dates), dtype=float)
        nat_pred_asof_by_lead = {k: np.zeros(len(dates), dtype=float) for k in eval_leads}
        nat_pred_expost = np.zeros(len(dates), dtype=float)

        outage_res = {"full_v44": [], "failover_v44": [], "naive_zero": [], "baseline": []}
        outage_auc = {"full_v44": [], "failover_v44": [], "naive_zero": []}

        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            if uid not in uls_piv.columns:
                continue
            is_island = ("Madeira" in uid) or ("Açores" in uid)
            deaths_arr = uls_piv[uid].to_numpy(dtype=float)
            valid = ~np.isnan(deaths_arr)
            macro = u["macro_region"]
            flu_key = MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional")
            resp_d = resp_by_reg.get(flu_key, resp_by_reg["Nacional"])
            bias_c = ipma_bias.get(uid, 0.0)
            w_obs = downscale_region_elderly_exposure(
                muns_by_uls.get(uid, []), u["lat"], u["lon"], u["elev_m"],
                weather_pivots, bias_c=bias_c, aq_pivots=aq_pivots, mun_weather_cache=mun_cache_obs,
            )
            w_leads = {
                k: downscale_region_elderly_exposure(
                    muns_by_uls.get(uid, []), u["lat"], u["lon"], u["elev_m"],
                    lead_pivots[k], bias_c=bias_c, aq_pivots=aq_pivots, mun_weather_cache=mun_cache_lead[k],
                )
                for k in range(1, 8)
            }

            ua = per_uls_audit.get(uid, {})
            u_lam = float(ua.get("chosen_lambda", 45.0))
            u_pw = 0.0 if is_island else float(ua.get("chosen_prior_weight", 0.25))
            u_ar = float(ua.get("chosen_ar_alpha", 0.25))

            pre = precompute_dlnm_fold(
                dates, deaths_arr, w_obs, resp_d["ili"],
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                resp_extra=resp_d, nat_hol_rel=nat_hol_outer, is_island=is_island,
            )
            sol = solve_precomputed_dlnm(pre, ridge_lambda=u_lam)
            exc_pos_0 = sol["excess_cold"] + sol["excess_phen"] + sol["excess_aq"] + sol["excess_flu"]
            harv_0 = -_build_lag_block(np.maximum(0.0, exc_pos_0), 18, 35)
            W_all_0 = np.nan_to_num(np.column_stack([pre["W_clean"], harv_0]), nan=0.0)
            W_tr_0 = W_all_0[pre["fit_mask"]]
            w_sc_0 = np.maximum(np.std(W_tr_0, axis=0), 1e-4)
            lam_mild = max(120.0, 2.0 * float(u_lam))
            bw_std, _ = nnls(
                np.vstack([(W_tr_0 / w_sc_0) * pre["sw_fit"][:, None], math.sqrt(lam_mild) * np.eye(3)]),
                np.concatenate([pre["y_std"] - exc_pos_0[pre["fit_mask"]] * pre["sw_fit"], np.zeros(3)]),
            )
            bw = bw_std / w_sc_0

            hist_m = pre["tr_eff"]
            p25_tx = float(np.percentile(w_obs["tmax_c"][hist_m], 25))
            p25_tm = float(np.percentile(w_obs["tmean_c"][hist_m], 25))
            p80_pm = float(np.percentile(w_obs["pm25_mean"][hist_m], 80)) if np.any(w_obs["pm25_mean"][hist_m] > 0) else 12.0
            p80_no = float(np.percentile(w_obs["no2_mean"][hist_m], 80)) if np.any(w_obs["no2_mean"][hist_m] > 0) else 18.0
            win_h = hist_m & is_winter
            p50_win = float(np.percentile(w_obs["tmean_c"][win_h], 50)) if int(win_h.sum()) >= 20 else float(np.percentile(w_obs["tmean_c"][hist_m], 30))

            baseline = pre["baseline"]
            base_struct = pre["baseline_structural"]
            cal_mask = pre["tr_eff"] & pre["not_covid"] & pre["is_winter_m"]

            # Strict As-Of issuance predictions for leads 0..7
            dlnm_asof_by_k: Dict[int, np.ndarray] = {}
            ar_asof_by_k: Dict[int, np.ndarray] = {}
            pred_asof_by_k: Dict[int, np.ndarray] = {}
            for k in range(0, 8):
                Xk, Wk = _build_nwp_design_for_lead(
                    w_obs, w_leads, resp_d["ili"], resp_d["ed_anom"],
                    pre["p68_cold"], pre["p25_cold"], pre["p08_cold"],
                    p25_tx, p25_tm, p80_pm, p80_no, p50_win, k, strict_asof=True, is_island=is_island,
                )
                ep_k = Xk @ sol["coef"]
                harv_k = -_build_lag_block(np.maximum(0.0, ep_k), 18, 35)
                mr_k = np.column_stack([Wk, harv_k]) @ bw
                dlnm_k = ep_k + mr_k
                if u_pw > 0.0:
                    dlnm_k = (1.0 - u_pw) * dlnm_k + u_pw * (nat_prior_asof_by_lead[k] * baseline)
                pred_base_k = np.maximum(0.1, base_struct + dlnm_k)
                ar_k = _compute_causal_ar_offset(
                    deaths_arr, pred_base_k, pre["cons_obs"] & pre["not_covid"],
                    ar_alpha=u_ar, ar_decay=0.82, lead_shift=k,
                )
                dlnm_asof_by_k[k] = dlnm_k
                ar_asof_by_k[k] = ar_k
                pred_asof_by_k[k] = np.maximum(0.1, pred_base_k + ar_k)

            # Ex-post archive k=0 reference
            X0_e, W0_e = _build_nwp_design_for_lead(
                w_obs, w_leads, resp_d["ili"], resp_d["ed_anom"],
                pre["p68_cold"], pre["p25_cold"], pre["p08_cold"],
                p25_tx, p25_tm, p80_pm, p80_no, p50_win, 0, strict_asof=False, is_island=is_island,
            )
            ep0_e = X0_e @ sol["coef"]
            dlnm0_e = ep0_e + np.column_stack([W0_e, -_build_lag_block(np.maximum(0.0, ep0_e), 18, 35)]) @ bw
            if u_pw > 0.0:
                dlnm0_e = (1.0 - u_pw) * dlnm0_e + u_pw * (nat_prior_expost * baseline)
            pb0_e = np.maximum(0.1, base_struct + dlnm0_e)
            ar0_e = _compute_causal_ar_offset(deaths_arr, pb0_e, pre["cons_obs"] & pre["not_covid"], ar_alpha=u_ar, ar_decay=0.82, lead_shift=0)
            pred0_e = np.maximum(0.1, pb0_e + ar0_e)

            # Calibrate knots strictly on training window using causal day-t AR forward decay
            e0_tr = dlnm0_e.copy()
            e1_tr = np.empty_like(e0_tr); e1_tr[:-1] = e0_tr[1:]; e1_tr[-1] = e0_tr[-1]
            e2_tr = np.empty_like(e0_tr); e2_tr[:-2] = e0_tr[2:]; e2_tr[-2:] = e0_tr[-1]
            exc_tr_cal = (0.45 * e0_tr + 0.35 * e1_tr + 0.20 * e2_tr) + ar0_e * ar_fwd_scale
            artic_expost, _, knots_tr = compute_artic_score(
                exc_tr_cal, baseline, pre["sigma_r"], w_obs["tmin_c"],
                pre["p25_cold"], pre["p08_cold"], w_obs["phenom_code"],
                elderly_pct=float(u.get("elderly_pct", 23.0)), cal_mask=cal_mask,
                use_forward_window=False, signed_subfloor=True, meteo_weight=0.06,
            )
            prob_expost = _calibrate_excess15_probability(artic_expost, deaths_arr, baseline, cal_mask) / 100.0

            te_m = nwp_eval_mask & valid
            nat_obs_sum += np.where(valid, deaths_arr, 0.0)
            nat_base_sum += baseline
            nat_pred_expost += pred0_e

            obs_3d = pd.Series(deaths_arr).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
            base_3d = pd.Series(baseline).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
            rel3_obs = 100.0 * (obs_3d - base_3d) / np.maximum(base_3d, 0.8)
            y_bin_te = (rel3_obs[te_m] >= 15.0).astype(int)

            # Record ex-post reference
            p3_ex = pd.Series(pred0_e).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
            expost_metrics["rmse_base"].append(_rmse(deaths_arr[te_m], baseline[te_m]))
            expost_metrics["rmse_pred"].append(_rmse(deaths_arr[te_m], pred0_e[te_m]))
            expost_metrics["rmse_3d_base"].append(_rmse(obs_3d[te_m], base_3d[te_m]))
            expost_metrics["rmse_3d_pred"].append(_rmse(obs_3d[te_m], p3_ex[te_m]))
            expost_metrics["tmin_mae"].append(0.0)
            expost_metrics["tmean_mae"].append(0.0)
            if 3 <= int(y_bin_te.sum()) <= len(y_bin_te) - 3:
                expost_metrics["auc"].append(float(roc_auc_score(y_bin_te, artic_expost[te_m])))
                expost_metrics["pr_auc"].append(float(average_precision_score(y_bin_te, artic_expost[te_m])))
                expost_metrics["brier"].append(float(brier_score_loss(y_bin_te, prob_expost[te_m])))

            # Record strict As-Of issuance leads k in [0, 1, 3, 5, 7]
            for k in eval_leads:
                # Even at k=0 Nowcast, future [t+1, t+2] use ECMWF IFS leads D+1 and D+2 (NEVER future ERA5!)
                k1 = min(k + 1, 7)
                k2 = min(k + 2, 7)
                e0 = dlnm_asof_by_k[k]
                e1 = np.empty_like(e0); e1[:-1] = dlnm_asof_by_k[k1][1:]; e1[-1] = dlnm_asof_by_k[k1][-1]
                e2 = np.empty_like(e0); e2[:-2] = dlnm_asof_by_k[k2][2:]; e2[-2:] = dlnm_asof_by_k[k2][-1]
                exc_fwd_k = (0.45 * e0 + 0.35 * e1 + 0.20 * e2) + ar_asof_by_k[k] * ar_fwd_scale

                tmin_k = w_obs["tmin_c"] if k == 0 else w_leads[k]["tmin_c"]
                tmean_k = w_obs["tmean_c"] if k == 0 else w_leads[k]["tmean_c"]
                artic_k, _, _ = compute_artic_score(
                    exc_fwd_k, baseline, pre["sigma_r"], tmin_k,
                    pre["p25_cold"], pre["p08_cold"], w_obs["phenom_code"],
                    elderly_pct=float(u.get("elderly_pct", 23.0)), cal_mask=cal_mask,
                    knots=knots_tr, use_forward_window=False, signed_subfloor=True, meteo_weight=0.06,
                )
                prob_k = _calibrate_excess15_probability(artic_k, deaths_arr, baseline, cal_mask) / 100.0

                pk = pred_asof_by_k[k]
                nat_pred_asof_by_lead[k] += pk
                pk_3d = pd.Series(pk).rolling(3, min_periods=1).mean().to_numpy(dtype=float)

                lead_metrics_asof[k]["rmse_base"].append(_rmse(deaths_arr[te_m], baseline[te_m]))
                lead_metrics_asof[k]["rmse_pred"].append(_rmse(deaths_arr[te_m], pk[te_m]))
                lead_metrics_asof[k]["rmse_3d_base"].append(_rmse(obs_3d[te_m], base_3d[te_m]))
                lead_metrics_asof[k]["rmse_3d_pred"].append(_rmse(obs_3d[te_m], pk_3d[te_m]))
                lead_metrics_asof[k]["tmin_mae"].append(float(np.mean(np.abs(tmin_k[te_m] - w_obs["tmin_c"][te_m]))))
                lead_metrics_asof[k]["tmean_mae"].append(float(np.mean(np.abs(tmean_k[te_m] - w_obs["tmean_c"][te_m]))))
                if 3 <= int(y_bin_te.sum()) <= len(y_bin_te) - 3:
                    lead_metrics_asof[k]["auc"].append(float(roc_auc_score(y_bin_te, artic_k[te_m])))
                    lead_metrics_asof[k]["pr_auc"].append(float(average_precision_score(y_bin_te, artic_k[te_m])))
                    lead_metrics_asof[k]["brier"].append(float(brier_score_loss(y_bin_te, prob_k[te_m])))

            # True National Clinical-Feed Outage Resilience Test (2023-12-01..2026-12-20)
            te_full = outer_te_full & valid
            fit_full = fit_serfling_and_dlnm(
                dates, deaths_arr, w_obs, resp_d["ili"],
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                ridge_lambda=u_lam, ar_alpha=u_ar, elderly_pct=float(u.get("elderly_pct", 23.0)),
                resp_extra=resp_d, prior_weight=u_pw, national_prior_rel=nat_prior_outer,
                nat_hol_rel=nat_hol_outer, is_island=is_island, compute_multistrata=False,
            )
            rd_fail = resp_failover_all.get(flu_key, resp_failover_all["Nacional"])
            rd_naive = resp_naive_all.get(flu_key, resp_naive_all["Nacional"])
            fit_fail = fit_serfling_and_dlnm(
                dates, deaths_arr, w_obs, rd_fail["ili"],
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                ridge_lambda=u_lam, ar_alpha=u_ar, elderly_pct=float(u.get("elderly_pct", 23.0)),
                resp_extra=rd_fail, prior_weight=u_pw, national_prior_rel=nat_prior_failover,
                nat_hol_rel=nat_hol_outer, is_island=is_island, compute_multistrata=False,
            )
            fit_naive = fit_serfling_and_dlnm(
                dates, deaths_arr, w_obs, rd_naive["ili"],
                train_mask=outer_tr & valid & (~provisional_mask), provisional_mask=provisional_mask,
                ridge_lambda=u_lam, ar_alpha=u_ar, elderly_pct=float(u.get("elderly_pct", 23.0)),
                resp_extra=rd_naive, prior_weight=u_pw, national_prior_rel=nat_prior_naive,
                nat_hol_rel=nat_hol_outer, is_island=is_island, compute_multistrata=False,
            )
            y_f = deaths_arr[te_full]
            outage_res["baseline"].append(_rmse(y_f, fit_full["baseline"][te_full]))
            outage_res["full_v44"].append(_rmse(y_f, fit_full["pred_deaths"][te_full]))
            outage_res["failover_v44"].append(_rmse(y_f, fit_fail["pred_deaths"][te_full]))
            outage_res["naive_zero"].append(_rmse(y_f, fit_naive["pred_deaths"][te_full]))
            y_bin_f = (rel3_obs[te_full] >= 15.0).astype(int)
            if 3 <= int(y_bin_f.sum()) <= len(y_bin_f) - 3:
                outage_auc["full_v44"].append(float(roc_auc_score(y_bin_f, fit_full["artic"][te_full])))
                outage_auc["failover_v44"].append(float(roc_auc_score(y_bin_f, fit_fail["artic"][te_full])))
                outage_auc["naive_zero"].append(float(roc_auc_score(y_bin_f, fit_naive["artic"][te_full])))

        n_eval_days = int(nwp_eval_mask.sum())
        nat_obs_3d = pd.Series(nat_obs_sum).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        nat_base_3d = pd.Series(nat_base_sum).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
        nat_y_bin = ((100.0 * (nat_obs_3d[nwp_eval_mask] - nat_base_3d[nwp_eval_mask]) / np.maximum(nat_base_3d[nwp_eval_mask], 1.0)) >= 15.0).astype(int)

        def _summarize_bucket(m: Dict[str, List[float]], np_k: np.ndarray, lead_days: int) -> Dict[str, Any]:
            rb = float(np.mean(m["rmse_base"]))
            rp = float(np.mean(m["rmse_pred"]))
            r3b = float(np.mean(m["rmse_3d_base"]))
            r3p = float(np.mean(m["rmse_3d_pred"]))
            np_k3 = pd.Series(np_k).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
            nat_exc_k = 100.0 * (np_k3[nwp_eval_mask] - nat_base_3d[nwp_eval_mask]) / np.maximum(nat_base_3d[nwp_eval_mask], 1.0)
            nat_auc = float(roc_auc_score(nat_y_bin, nat_exc_k)) if 3 <= int(nat_y_bin.sum()) <= len(nat_y_bin) - 3 else None
            nat_pr = float(average_precision_score(nat_y_bin, nat_exc_k)) if nat_auc is not None else None
            nat_rmse_b = _rmse(nat_obs_sum[nwp_eval_mask], nat_base_sum[nwp_eval_mask])
            nat_rmse_p = _rmse(nat_obs_sum[nwp_eval_mask], np_k[nwp_eval_mask])
            return {
                "lead_days": lead_days,
                "n_uls": len(m["rmse_pred"]),
                "n_eval_days": n_eval_days,
                "tmin_mae_c": round(float(np.mean(m["tmin_mae"])), 2),
                "tmean_mae_c": round(float(np.mean(m["tmean_mae"])), 2),
                "mean_uls_rmse_baseline": round(rb, 4),
                "mean_uls_rmse_pred": round(rp, 4),
                "mean_uls_daily_skill_pct": round(100.0 * (rb - rp) / max(rb, 1e-6), 2),
                "mean_uls_3d_rmse_baseline": round(r3b, 4),
                "mean_uls_3d_rmse_pred": round(r3p, 4),
                "mean_uls_3d_skill_pct": round(100.0 * (r3b - r3p) / max(r3b, 1e-6), 2),
                "mean_uls_roc_auc": round(float(np.mean(m["auc"])), 3) if m["auc"] else None,
                "mean_uls_pr_auc": round(float(np.mean(m["pr_auc"])), 3) if m["pr_auc"] else None,
                "mean_uls_brier": round(float(np.mean(m["brier"])), 4) if m["brier"] else None,
                "national_rmse_baseline": round(nat_rmse_b, 2),
                "national_rmse_pred": round(nat_rmse_p, 2),
                "national_rmse_skill_pct": round(100.0 * (nat_rmse_b - nat_rmse_p) / max(nat_rmse_b, 1e-6), 2),
                "national_roc_auc_15pct": round(nat_auc, 3) if nat_auc is not None else None,
                "national_pr_auc_15pct": round(nat_pr, 3) if nat_pr is not None else None,
            }

        by_lead_asof = {str(k): _summarize_bucket(lead_metrics_asof[k], nat_pred_asof_by_lead[k], k) for k in eval_leads}
        expost_ref = _summarize_bucket(expost_metrics, nat_pred_expost, 0)

        ob = float(np.mean(outage_res["baseline"]))
        of = float(np.mean(outage_res["full_v44"]))
        ofa = float(np.mean(outage_res["failover_v44"]))
        on = float(np.mean(outage_res["naive_zero"]))
        payload = {
            "generated_at": utc_now_iso(),
            "source": "Open-Meteo Historical Previous Runs API (ECMWF IFS 0.25 deg archived operational NWP forecasts D+1..D+7)",
            "protocol": "Strict Real-Time As-Of Issuance (t_now = t - k): SICO<=t_now-3, CSH_ED<=t_now-3, CSP_ILI<=t_now-4, AQ<=t_now-1, Weather(>t_now)=ECMWF_IFS",
            "publication_latencies_days": {
                "sico_consolidated": SICO_PUB_LAG,
                "sns_csh_ed": ED_PUB_LAG,
                "sns_csp_ili": CSP_PUB_LAG,
                "cams_aq_obs": AQ_OBS_LAG,
            },
            "train_cutoff": "2023-11-01",
            "nwp_eval_window": {
                "start": str(dates[int(np.where(nwp_eval_mask)[0][0])]) if np.any(nwp_eval_mask) else None,
                "end": str(dates[int(np.where(nwp_eval_mask)[0][-1])]) if np.any(nwp_eval_mask) else None,
                "n_days": n_eval_days,
                "n_uls": 41,
                "nwp_db_rows": int(sync_info.get("rows", 0)),
            },
            "ex_post_reanalysis_ref": expost_ref,
            "by_lead_days": by_lead_asof,
            "clinical_outage_resilience_2023_2026": {
                "scope": "True National SNS Portal Blackout (local ULS + Mainland National Prior)",
                "n_uls": len(outage_res["full_v44"]),
                "mean_rmse_baseline": round(ob, 4),
                "mean_rmse_full_artic": round(of, 4),
                "mean_rmse_failover_artic": round(ofa, 4),
                "mean_rmse_naive_zero": round(on, 4),
                "skill_full_artic_pct": round(100.0 * (ob - of) / ob, 2),
                "skill_failover_artic_pct": round(100.0 * (ob - ofa) / ob, 2),
                "skill_naive_zero_pct": round(100.0 * (ob - on) / ob, 2),
                "mean_roc_auc_full_artic": round(float(np.mean(outage_auc["full_v44"])), 3),
                "mean_roc_auc_failover_artic": round(float(np.mean(outage_auc["failover_v44"])), 3),
                "mean_roc_auc_naive_zero": round(float(np.mean(outage_auc["naive_zero"])), 3),
                "mean_rmse_full_v44": round(of, 4),
                "mean_rmse_failover_v44": round(ofa, 4),
                "skill_full_v44_pct": round(100.0 * (ob - of) / ob, 2),
                "skill_failover_v44_pct": round(100.0 * (ob - ofa) / ob, 2),
                "mean_roc_auc_full_v44": round(float(np.mean(outage_auc["full_v44"])), 3),
                "mean_roc_auc_failover_v44": round(float(np.mean(outage_auc["failover_v44"])), 3),
            },
        }
        OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved strict As-Of NWP hindcast & true national outage validation to %s", OUT_PATH)
        print(json.dumps(payload, indent=2))
        return payload
    finally:
        conn.close()


if __name__ == "__main__":
    run_validation()
