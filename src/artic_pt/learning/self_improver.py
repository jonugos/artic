"""Autonomous Champion-Challenger Self-Improvement Engine for ARTIC."""

import json
import math
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd

from artic_pt.config import MACRO_TO_SNS_FLU_REGION, pt_sort_key
from artic_pt.data.db import get_connection, set_meta, utc_now_iso
from artic_pt.models.national_dlnm import (
    COVID_EXCLUDE_WINDOWS,
    compute_ipma_station_bias,
    compute_national_models,
    downscale_point_weather,
    fit_serfling_and_dlnm,
    load_national_metadata,
    load_regional_flu_series,
    load_synoptic_weather_pivots,
    serialize_model_state,
)


def _build_residual_features(dates: List[str], w: Dict[str, np.ndarray], flu: np.ndarray) -> np.ndarray:
    dt = pd.to_datetime(dates)
    dow = dt.dayofweek.to_numpy(dtype=float)
    doy = dt.dayofyear.to_numpy(dtype=float)
    tmin = w["tmin_c"]
    tmax = w["tmax_c"]
    tapp = w["tapp_min_c"]
    precip = w["precip_mm"]
    wind = w["wind_max_kmh"]
    rh = w["rh_max_pct"]

    s_tmin = pd.Series(tmin)
    tmin_3d = s_tmin.rolling(3, min_periods=1).mean().to_numpy()
    tmin_7d = s_tmin.rolling(7, min_periods=1).mean().to_numpy()
    tmin_14d = s_tmin.rolling(14, min_periods=1).mean().to_numpy()
    cold_drop = tmin - tmin_7d
    diurnal = tmax - tmin
    wind_chill_gap = tmin - tapp
    flu_7d = pd.Series(flu).rolling(7, min_periods=1).mean().to_numpy()

    return np.column_stack(
        [
            tmin,
            tmax,
            tapp,
            tmin_3d,
            tmin_7d,
            tmin_14d,
            cold_drop,
            diurnal,
            wind_chill_gap,
            precip,
            wind,
            rh,
            flu,
            flu_7d,
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            (dow >= 5).astype(float),
        ]
    )


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = y_true - y_pred
    return float(math.sqrt(float(np.mean(diff * diff))))


def log_forecasts_to_ledger(conn, state: Dict[str, Any]) -> int:
    today_date = state["today_date"]
    today_idx = state["today_idx"]
    dates = state["dates"]
    rows = []
    for level_name, bucket in [("uls", state["uls"]), ("district", state["districts"])]:
        for rid, r in bucket.items():
            for idx in range(today_idx, len(dates)):
                lead = idx - today_idx
                rows.append(
                    (
                        today_date,
                        dates[idx],
                        lead,
                        level_name,
                        rid,
                        round(float(r["pred_deaths"][idx]), 3),
                        round(float(r["artic"][idx]), 1),
                        round(float(r["baseline"][idx]), 3),
                    )
                )
    if rows:
        conn.executemany(
            """
            INSERT OR REPLACE INTO forecast_ledger
            (issued_date, target_date, lead_days, level, region_id, pred_deaths, pred_artic, baseline_deaths)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return len(rows)


def run_champion_challenger_cycle(
    conn=None,
    cycle_label: str = "cycle_auto",
    ridge_lambda: float = 8.0,
    enable_hybrid_lgbm: bool = True,
    lgbm_blend_weight: float = 0.35,
    use_ipma_bias: bool = True,
) -> Dict[str, Any]:
    """Chronological walk-forward validation (train < 2023-11-01, test >= 2023-12-01 winter months)."""
    own_conn = conn is None
    if own_conn:
        conn = get_connection()

    try:
        meta = load_national_metadata()
        weather_pivots = load_synoptic_weather_pivots(conn)
        dates = weather_pivots["dates"]
        dt = pd.to_datetime(dates)
        months = dt.month.to_numpy()
        is_winter = (months == 12) | (months <= 3)

        flu_by_reg = load_regional_flu_series(conn, dates)
        ipma_bias = compute_ipma_station_bias(conn, weather_pivots, meta["uls_41"]) if use_ipma_bias else {}

        sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
        uls_piv = sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)

        split_ts = pd.Timestamp("2023-11-01")
        train_period = dt < split_ts
        test_period = (dt >= split_ts) & is_winter

        not_covid = np.ones(len(dates), dtype=bool)
        for c_start, c_end in COVID_EXCLUDE_WINDOWS:
            not_covid &= ~((dt >= pd.Timestamp(c_start)) & (dt <= pd.Timestamp(c_end)))

        rmse_base_list: List[float] = []
        rmse_dlnm_list: List[float] = []
        rmse_champ_list: List[float] = []
        promoted_weights: Dict[str, float] = {}
        hybrid_full_residuals: Dict[str, np.ndarray] = {}
        per_uls_report: Dict[str, Dict[str, Any]] = {}

        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            if uid not in uls_piv.columns:
                continue
            deaths_arr = uls_piv[uid].to_numpy(dtype=float)
            valid = ~np.isnan(deaths_arr)
            tr_mask = train_period & valid
            te_mask = test_period & valid
            if int(tr_mask.sum()) < 200 or int(te_mask.sum()) < 30:
                continue

            macro = u["macro_region"]
            flu_arr = flu_by_reg.get(MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional"), flu_by_reg["Nacional"])
            bias_c = ipma_bias.get(uid, 0.0)
            w = downscale_point_weather(u["lat"], u["lon"], u["elev_m"], weather_pivots, bias_c=bias_c)

            fit_tr = fit_serfling_and_dlnm(dates, deaths_arr, w, flu_arr, train_mask=tr_mask, ridge_lambda=ridge_lambda)
            y_te = deaths_arr[te_mask]
            r_base = _rmse(y_te, fit_tr["baseline"][te_mask])
            r_dlnm = _rmse(y_te, fit_tr["pred_deaths"][te_mask])
            r_champ = r_dlnm
            chosen_w = 0.0

            if enable_hybrid_lgbm:
                X_res = _build_residual_features(dates, w, flu_arr)
                res_tr_mask = tr_mask & not_covid & ((months >= 10) | (months <= 4))
                if int(res_tr_mask.sum()) >= 120:
                    y_res_tr = deaths_arr[res_tr_mask] - fit_tr["pred_deaths"][res_tr_mask]
                    model_lgb = lgb.LGBMRegressor(
                        n_estimators=55,
                        learning_rate=0.04,
                        max_depth=3,
                        num_leaves=7,
                        min_child_samples=25,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_alpha=2.0,
                        reg_lambda=5.0,
                        random_state=42,
                        verbosity=-1,
                        n_jobs=1,
                    )
                    model_lgb.fit(X_res[res_tr_mask], y_res_tr)
                    pred_res_te = model_lgb.predict(X_res[te_mask])
                    best_w = 0.0
                    best_r = r_dlnm
                    for cand_w in [lgbm_blend_weight * 0.5, lgbm_blend_weight]:
                        cand_pred = np.maximum(0.1, fit_tr["pred_deaths"][te_mask] + cand_w * pred_res_te)
                        cand_r = _rmse(y_te, cand_pred)
                        if cand_r < best_r * 0.998:
                            best_r = cand_r
                            best_w = cand_w

                    if best_w > 0.0:
                        r_champ = best_r
                        chosen_w = best_w
                        full_mask = valid & not_covid & ((months >= 10) | (months <= 4))
                        fit_full = fit_serfling_and_dlnm(dates, deaths_arr, w, flu_arr, train_mask=valid, ridge_lambda=ridge_lambda)
                        y_res_full = deaths_arr[full_mask] - fit_full["pred_deaths"][full_mask]
                        model_lgb_full = lgb.LGBMRegressor(
                            n_estimators=55,
                            learning_rate=0.04,
                            max_depth=3,
                            num_leaves=7,
                            min_child_samples=25,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_alpha=2.0,
                            reg_lambda=5.0,
                            random_state=42,
                            verbosity=-1,
                            n_jobs=1,
                        )
                        model_lgb_full.fit(X_res[full_mask], y_res_full)
                        hybrid_full_residuals[uid] = model_lgb_full.predict(X_res)
                        promoted_weights[uid] = chosen_w

            rmse_base_list.append(r_base)
            rmse_dlnm_list.append(r_dlnm)
            rmse_champ_list.append(r_champ)
            per_uls_report[uid] = {
                "rmse_baseline": round(r_base, 3),
                "rmse_dlnm": round(r_dlnm, 3),
                "rmse_champion": round(r_champ, 3),
                "promoted_hybrid_weight": chosen_w,
                "skill_gain_pct": round(100.0 * (r_base - r_champ) / max(r_base, 1e-6), 2),
                "n_test_days": int(te_mask.sum()),
            }

        mean_base = float(np.mean(rmse_base_list)) if rmse_base_list else 0.0
        mean_dlnm = float(np.mean(rmse_dlnm_list)) if rmse_dlnm_list else 0.0
        mean_champ = float(np.mean(rmse_champ_list)) if rmse_champ_list else 0.0
        skill_gain = 100.0 * (mean_base - mean_champ) / max(mean_base, 1e-6)

        details = {
            "ridge_lambda": ridge_lambda,
            "enable_hybrid_lgbm": enable_hybrid_lgbm,
            "lgbm_blend_weight": lgbm_blend_weight,
            "use_ipma_bias": use_ipma_bias,
            "per_uls": per_uls_report,
        }
        conn.execute(
            """
            INSERT INTO self_improvement_runs
            (run_at, cycle_label, n_regions, mean_rmse_baseline, mean_rmse_dlnm,
             mean_rmse_champion, skill_gain_vs_baseline_pct, n_promoted_hybrid, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utc_now_iso(),
                cycle_label,
                len(rmse_champ_list),
                round(mean_base, 4),
                round(mean_dlnm, 4),
                round(mean_champ, 4),
                round(skill_gain, 2),
                len(promoted_weights),
                json.dumps(details, ensure_ascii=False),
            ),
        )
        conn.commit()

        state = compute_national_models(
            conn=conn,
            ridge_lambda=ridge_lambda,
            hybrid_weights=promoted_weights,
            hybrid_residuals=hybrid_full_residuals,
            use_ipma_bias=use_ipma_bias,
        )
        n_logged = log_forecasts_to_ledger(conn, state)
        state_path = serialize_model_state(state)
        set_meta(
            conn,
            "latest_champion_summary",
            {
                "cycle_label": cycle_label,
                "run_at": utc_now_iso(),
                "n_regions": len(rmse_champ_list),
                "mean_rmse_baseline": round(mean_base, 4),
                "mean_rmse_dlnm": round(mean_dlnm, 4),
                "mean_rmse_champion": round(mean_champ, 4),
                "skill_gain_vs_baseline_pct": round(skill_gain, 2),
                "n_promoted_hybrid": len(promoted_weights),
                "forecast_ledger_rows": n_logged,
            },
        )

        return {
            "cycle_label": cycle_label,
            "n_regions": len(rmse_champ_list),
            "mean_rmse_baseline": round(mean_base, 4),
            "mean_rmse_dlnm": round(mean_dlnm, 4),
            "mean_rmse_champion": round(mean_champ, 4),
            "skill_gain_vs_baseline_pct": round(skill_gain, 2),
            "n_promoted_hybrid": len(promoted_weights),
            "forecast_ledger_rows": n_logged,
            "state_path": str(state_path),
        }
    finally:
        if own_conn:
            conn.close()
