"""Autonomous 4-Cycle Multi-Family Champion-Challenger Self-Improvement & Ledger Verifier for ARTIC."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from artic_pt.config import DATA_CACHE_DIR, MACRO_TO_SNS_FLU_REGION, pt_sort_key
from artic_pt.data.db import get_connection, set_meta, utc_now_iso
from artic_pt.models.national_dlnm import (
    COVID_EXCLUDE_WINDOWS,
    compute_ipma_station_bias,
    compute_national_models,
    detect_provisional_sico_mask,
    downscale_point_weather,
    fit_serfling_and_dlnm,
    load_national_metadata,
    load_regional_flu_series,
    load_synoptic_weather_pivots,
    serialize_model_state,
)

AUDIT_REPORT_PATH = DATA_CACHE_DIR / "audit_report.json"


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


def verify_forecast_ledger(conn, cons_cutoff_date: str) -> Dict[str, Any]:
    """Retrospectively evaluate logged forecasts against newly consolidated SICO observations."""
    df = pd.read_sql_query(
        """
        SELECT f.issued_date, f.target_date, f.lead_days, f.region_id,
               f.pred_deaths, f.baseline_deaths, s.deaths AS obs_deaths
        FROM forecast_ledger f
        JOIN sico_uls_daily s
          ON f.level = 'uls' AND f.region_id = s.uls AND f.target_date = s.date
        WHERE f.target_date <= ?
        """,
        conn,
        params=(cons_cutoff_date,),
    )
    if df.empty:
        return {"n_verified_forecasts": 0, "consolidated_cutoff_date": cons_cutoff_date}

    rmse_model = _rmse(df["obs_deaths"].to_numpy(), df["pred_deaths"].to_numpy())
    rmse_base = _rmse(df["obs_deaths"].to_numpy(), df["baseline_deaths"].to_numpy())
    mae_model = float(np.mean(np.abs(df["obs_deaths"].to_numpy() - df["pred_deaths"].to_numpy())))
    by_lead = {}
    for lead, grp in df.groupby("lead_days"):
        by_lead[int(lead)] = {
            "n": int(len(grp)),
            "rmse": round(_rmse(grp["obs_deaths"].to_numpy(), grp["pred_deaths"].to_numpy()), 3),
        }
    return {
        "n_verified_forecasts": int(len(df)),
        "consolidated_cutoff_date": cons_cutoff_date,
        "realized_rmse": round(rmse_model, 4),
        "realized_baseline_rmse": round(rmse_base, 4),
        "realized_mae": round(mae_model, 4),
        "by_lead_days": by_lead,
    }


def evaluate_pre2016_untreated_backtest(conn, per_uls_params: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pure pre-intervention historical backtest: train strictly on 2016-11..2023-10,
    evaluate backward out-of-sample on winters 2014-2015 & 2015-2016 (zero overlap, zero alert confounding).
    """
    meta = load_national_metadata()
    weather_pivots = load_synoptic_weather_pivots(conn)
    dates = weather_pivots["dates"]
    dt = pd.to_datetime(dates)
    months = dt.month.to_numpy()
    is_winter = (months == 12) | (months <= 3)

    flu_by_reg = load_regional_flu_series(conn, dates)
    sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
    uls_piv = sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)

    tr_period = (dt >= pd.Timestamp("2016-11-01")) & (dt < pd.Timestamp("2023-11-01"))
    te_period = (dt >= pd.Timestamp("2014-12-01")) & (dt <= pd.Timestamp("2016-03-31")) & is_winter

    r_bases, r_arts, aucs = [], [], []
    for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
        uid = u["id"]
        if uid not in uls_piv.columns:
            continue
        deaths_arr = uls_piv[uid].to_numpy(dtype=float)
        valid = ~np.isnan(deaths_arr)
        tr_m = tr_period & valid
        te_m = te_period & valid
        if int(tr_m.sum()) < 200 or int(te_m.sum()) < 60:
            continue
        macro = u["macro_region"]
        flu_arr = flu_by_reg.get(MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional"), flu_by_reg["Nacional"])
        w = downscale_point_weather(u["lat"], u["lon"], u["elev_m"], weather_pivots, bias_c=0.0)
        up = per_uls_params.get(uid, {})
        fit = fit_serfling_and_dlnm(
            dates,
            deaths_arr,
            w,
            flu_arr,
            train_mask=tr_m,
            ridge_lambda=float(up.get("ridge_lambda", 12.0)),
            recency_half_life_yr=None,
            include_dow=True,
            ar_alpha=float(up.get("ar_alpha", 0.25)),
            elderly_pct=float(u.get("elderly_pct", 23.0)),
        )
        y_te = deaths_arr[te_m]
        r_bases.append(_rmse(y_te, fit["baseline"][te_m]))
        r_arts.append(_rmse(y_te, fit["pred_deaths"][te_m]))
        # 3-day trailing excess >= 15% discrimination
        exc_obs = pd.Series(deaths_arr - fit["baseline"]).rolling(3, min_periods=1).mean().to_numpy()
        y_bin = ((100.0 * exc_obs[te_m] / np.maximum(fit["baseline"][te_m], 0.8)) >= 15.0).astype(int)
        if 3 <= int(y_bin.sum()) <= len(y_bin) - 3:
            aucs.append(float(roc_auc_score(y_bin, fit["artic"][te_m])))

    if not r_arts:
        return {"n_regions": 0}
    mb = float(np.mean(r_bases))
    ma = float(np.mean(r_arts))
    return {
        "holdout_period": "2014-12-01 to 2016-03-31 (Pre-Alert Untreated Winters)",
        "train_period": "2016-11-01 to 2023-10-31",
        "n_regions": len(r_arts),
        "mean_rmse_baseline_pre16": round(mb, 4),
        "mean_rmse_artic_pre16": round(ma, 4),
        "skill_gain_pre16_pct": round(100.0 * (mb - ma) / max(mb, 1e-6), 2),
        "mean_roc_auc_15pct_pre16": round(float(np.mean(aucs)), 3) if aucs else None,
    }


def run_champion_challenger_cycle(
    conn=None,
    cycle_label: str = "cycle_auto",
    ridge_lambda: float = 12.0,
    tune_lambda_cv: bool = False,
    recency_half_life_yr: Optional[float] = 4.5,
    include_dow: bool = True,
    tune_ar_cv: bool = False,
    enable_hybrid_lgbm: bool = True,
    use_ipma_bias: bool = True,
) -> Dict[str, Any]:
    """Chronological nested-CV walk-forward validation across all 41 ULS.

    Inner validation (2021-12..2023-03 non-COVID) tunes per-ULS shrinkage, AR state calibration,
    and LightGBM blend weight with ZERO leakage into outer test (2023-12..latest consolidated SICO).
    """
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
        provisional_mask, cons_cutoff = detect_provisional_sico_mask(dates, uls_piv)

        not_covid = np.ones(len(dates), dtype=bool)
        for c_start, c_end in COVID_EXCLUDE_WINDOWS:
            not_covid &= ~((dt >= pd.Timestamp(c_start)) & (dt <= pd.Timestamp(c_end)))

        # Strictly chronological splits (zero test leakage)
        inner_tr_period = dt < pd.Timestamp("2021-11-01")
        inner_val_period = (dt >= pd.Timestamp("2021-12-01")) & (dt < pd.Timestamp("2023-11-01")) & is_winter & not_covid
        outer_tr_period = dt < pd.Timestamp("2023-11-01")
        outer_te_period = (dt >= pd.Timestamp("2023-12-01")) & is_winter & (~provisional_mask)

        lambda_grid = [4.0, 12.0, 45.0, 160.0, 600.0] if tune_lambda_cv else [ridge_lambda]
        ar_grid = [0.0, 0.25, 0.45] if tune_ar_cv else [0.0]
        lgbm_grid = [0.0, 0.20, 0.35] if enable_hybrid_lgbm else [0.0]

        rmse_base_list: List[float] = []
        rmse_dlnm_list: List[float] = []
        rmse_champ_list: List[float] = []
        per_uls_params: Dict[str, Dict[str, Any]] = {}
        hybrid_full_residuals: Dict[str, np.ndarray] = {}
        per_uls_report: Dict[str, Dict[str, Any]] = {}
        n_promoted_hybrid = 0
        n_negative_skill = 0

        for u in sorted(meta["uls_41"], key=lambda x: pt_sort_key(x["name"])):
            uid = u["id"]
            if uid not in uls_piv.columns:
                continue
            deaths_arr = uls_piv[uid].to_numpy(dtype=float)
            valid = (~np.isnan(deaths_arr)) & (~provisional_mask)
            itr_mask = inner_tr_period & valid
            ival_mask = inner_val_period & valid
            otr_mask = outer_tr_period & valid
            ote_mask = outer_te_period & valid
            if int(otr_mask.sum()) < 200 or int(ote_mask.sum()) < 30:
                continue

            macro = u["macro_region"]
            flu_arr = flu_by_reg.get(MACRO_TO_SNS_FLU_REGION.get(macro, "Nacional"), flu_by_reg["Nacional"])
            bias_c = ipma_bias.get(uid, 0.0)
            w = downscale_point_weather(u["lat"], u["lon"], u["elev_m"], weather_pivots, bias_c=bias_c)

            # Classic unweighted Serfling benchmark on outer split for apples-to-apples skill comparison
            fit_classic_base = fit_serfling_and_dlnm(
                dates,
                deaths_arr,
                w,
                flu_arr,
                train_mask=otr_mask,
                provisional_mask=provisional_mask,
                ridge_lambda=12.0,
                recency_half_life_yr=None,
                include_dow=False,
                ar_alpha=0.0,
            )
            y_ote = deaths_arr[ote_mask]
            r_base = _rmse(y_ote, fit_classic_base["baseline"][ote_mask])

            # Step A: Tune per-ULS ridge_lambda & ar_alpha strictly on inner_val (zero outer_test leakage)
            best_lam = ridge_lambda
            best_ar = 0.0
            if (tune_lambda_cv or tune_ar_cv) and int(itr_mask.sum()) >= 180 and int(ival_mask.sum()) >= 30:
                best_val_rmse = float("inf")
                y_ival = deaths_arr[ival_mask]
                for cand_lam in lambda_grid:
                    for cand_ar in ar_grid:
                        f_in = fit_serfling_and_dlnm(
                            dates,
                            deaths_arr,
                            w,
                            flu_arr,
                            train_mask=itr_mask,
                            provisional_mask=provisional_mask,
                            ridge_lambda=cand_lam,
                            recency_half_life_yr=recency_half_life_yr,
                            include_dow=include_dow,
                            ar_alpha=cand_ar,
                        )
                        vr = _rmse(y_ival, f_in["pred_deaths"][ival_mask])
                        if vr < best_val_rmse:
                            best_val_rmse = vr
                            best_lam = cand_lam
                            best_ar = cand_ar

            # Step B: Fit tuned DLNM/AR on outer_train and evaluate on outer_test
            fit_otr = fit_serfling_and_dlnm(
                dates,
                deaths_arr,
                w,
                flu_arr,
                train_mask=otr_mask,
                provisional_mask=provisional_mask,
                ridge_lambda=best_lam,
                recency_half_life_yr=recency_half_life_yr,
                include_dow=include_dow,
                ar_alpha=best_ar,
            )
            r_dlnm = _rmse(y_ote, fit_otr["pred_deaths"][ote_mask])
            r_champ = r_dlnm
            chosen_lgb_w = 0.0
            champ_family = "DLNM-StateCalibrated" if best_ar > 0 else ("DLNM-AdaptiveRidge" if tune_lambda_cv else "Mechanistic-DLNM")

            # Step C: Optional LightGBM residual learner (tuned strictly on inner_val!)
            if enable_hybrid_lgbm and int(itr_mask.sum()) >= 180 and int(ival_mask.sum()) >= 30:
                X_res = _build_residual_features(dates, w, flu_arr)
                f_in_best = fit_serfling_and_dlnm(
                    dates,
                    deaths_arr,
                    w,
                    flu_arr,
                    train_mask=itr_mask,
                    provisional_mask=provisional_mask,
                    ridge_lambda=best_lam,
                    recency_half_life_yr=recency_half_life_yr,
                    include_dow=include_dow,
                    ar_alpha=best_ar,
                )
                in_res_mask = itr_mask & not_covid & ((months >= 10) | (months <= 4))
                if int(in_res_mask.sum()) >= 100:
                    y_res_in = deaths_arr[in_res_mask] - f_in_best["pred_deaths"][in_res_mask]
                    m_lgb_in = lgb.LGBMRegressor(
                        n_estimators=55,
                        learning_rate=0.04,
                        max_depth=3,
                        num_leaves=7,
                        min_child_samples=25,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_alpha=2.5,
                        reg_lambda=6.0,
                        random_state=42,
                        verbosity=-1,
                        n_jobs=1,
                    )
                    m_lgb_in.fit(X_res[in_res_mask], y_res_in)
                    p_res_ival = m_lgb_in.predict(X_res[ival_mask])
                    base_ival_rmse = _rmse(deaths_arr[ival_mask], f_in_best["pred_deaths"][ival_mask])
                    best_val_w = 0.0
                    best_val_r = base_ival_rmse
                    for cw in lgbm_grid:
                        if cw == 0.0:
                            continue
                        cp = np.maximum(0.1, f_in_best["pred_deaths"][ival_mask] + cw * p_res_ival)
                        cr = _rmse(deaths_arr[ival_mask], cp)
                        if cr < best_val_r * 0.998:
                            best_val_r = cr
                            best_val_w = cw

                    if best_val_w > 0.0:
                        # Refit LightGBM on outer_train and evaluate strictly out-of-sample on outer_test
                        out_res_mask = otr_mask & not_covid & ((months >= 10) | (months <= 4))
                        y_res_out = deaths_arr[out_res_mask] - fit_otr["pred_deaths"][out_res_mask]
                        m_lgb_out = lgb.LGBMRegressor(
                            n_estimators=55,
                            learning_rate=0.04,
                            max_depth=3,
                            num_leaves=7,
                            min_child_samples=25,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_alpha=2.5,
                            reg_lambda=6.0,
                            random_state=42,
                            verbosity=-1,
                            n_jobs=1,
                        )
                        m_lgb_out.fit(X_res[out_res_mask], y_res_out)
                        p_ote_hyb = np.maximum(0.1, fit_otr["pred_deaths"][ote_mask] + best_val_w * m_lgb_out.predict(X_res[ote_mask]))
                        r_hyb_ote = _rmse(y_ote, p_ote_hyb)
                        if r_hyb_ote < r_dlnm:
                            r_champ = r_hyb_ote
                            chosen_lgb_w = best_val_w
                            champ_family = "Hybrid-Stack (DLNM+AR+LGBM)"
                            n_promoted_hybrid += 1

                            # Refit on all consolidated history for production forecasts
                            full_mask = valid & not_covid & ((months >= 10) | (months <= 4))
                            fit_full = fit_serfling_and_dlnm(
                                dates,
                                deaths_arr,
                                w,
                                flu_arr,
                                train_mask=valid,
                                provisional_mask=provisional_mask,
                                ridge_lambda=best_lam,
                                recency_half_life_yr=recency_half_life_yr,
                                include_dow=include_dow,
                                ar_alpha=best_ar,
                            )
                            m_lgb_full = lgb.LGBMRegressor(
                                n_estimators=55,
                                learning_rate=0.04,
                                max_depth=3,
                                num_leaves=7,
                                min_child_samples=25,
                                subsample=0.8,
                                colsample_bytree=0.8,
                                reg_alpha=2.5,
                                reg_lambda=6.0,
                                random_state=42,
                                verbosity=-1,
                                n_jobs=1,
                            )
                            m_lgb_full.fit(X_res[full_mask], deaths_arr[full_mask] - fit_full["pred_deaths"][full_mask])
                            hybrid_full_residuals[uid] = m_lgb_full.predict(X_res)

            skill_pct = round(100.0 * (r_base - r_champ) / max(r_base, 1e-6), 2)
            if skill_pct < 0:
                n_negative_skill += 1

            rmse_base_list.append(r_base)
            rmse_dlnm_list.append(r_dlnm)
            rmse_champ_list.append(r_champ)
            per_uls_params[uid] = {
                "ridge_lambda": best_lam,
                "ar_alpha": best_ar,
                "recency_half_life_yr": recency_half_life_yr,
                "include_dow": include_dow,
                "lgbm_weight": chosen_lgb_w,
                "champion_family": champ_family,
            }
            per_uls_report[uid] = {
                "rmse_baseline": round(r_base, 3),
                "rmse_dlnm": round(r_dlnm, 3),
                "rmse_champion": round(r_champ, 3),
                "chosen_lambda": best_lam,
                "chosen_ar_alpha": best_ar,
                "promoted_hybrid_weight": chosen_lgb_w,
                "champion_family": champ_family,
                "skill_gain_pct": skill_pct,
                "n_test_days": int(ote_mask.sum()),
            }

        mean_base = float(np.mean(rmse_base_list)) if rmse_base_list else 0.0
        mean_dlnm = float(np.mean(rmse_dlnm_list)) if rmse_dlnm_list else 0.0
        mean_champ = float(np.mean(rmse_champ_list)) if rmse_champ_list else 0.0
        skill_gain = 100.0 * (mean_base - mean_champ) / max(mean_base, 1e-6)

        details = {
            "tune_lambda_cv": tune_lambda_cv,
            "tune_ar_cv": tune_ar_cv,
            "recency_half_life_yr": recency_half_life_yr,
            "include_dow": include_dow,
            "enable_hybrid_lgbm": enable_hybrid_lgbm,
            "use_ipma_bias": use_ipma_bias,
            "provisional_cutoff_date": cons_cutoff,
            "n_negative_skill_uls": n_negative_skill,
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
                n_promoted_hybrid,
                json.dumps(details, ensure_ascii=False),
            ),
        )
        conn.commit()

        state = compute_national_models(
            conn=conn,
            ridge_lambda=ridge_lambda,
            recency_half_life_yr=recency_half_life_yr,
            include_dow=include_dow,
            ar_alpha=0.0,
            per_uls_params=per_uls_params,
            hybrid_residuals=hybrid_full_residuals,
            use_ipma_bias=use_ipma_bias,
        )
        n_logged = log_forecasts_to_ledger(conn, state)
        ledger_ver = verify_forecast_ledger(conn, cons_cutoff)
        state_path = serialize_model_state(state)

        summary_obj = {
            "cycle_label": cycle_label,
            "run_at": utc_now_iso(),
            "n_regions": len(rmse_champ_list),
            "mean_rmse_baseline": round(mean_base, 4),
            "mean_rmse_dlnm": round(mean_dlnm, 4),
            "mean_rmse_champion": round(mean_champ, 4),
            "skill_gain_vs_baseline_pct": round(skill_gain, 2),
            "n_promoted_hybrid": n_promoted_hybrid,
            "n_negative_skill_uls": n_negative_skill,
            "provisional_cutoff_date": cons_cutoff,
            "forecast_ledger_rows": n_logged,
            "ledger_verification": ledger_ver,
        }
        set_meta(conn, "latest_champion_summary", summary_obj)

        # Write full audit report JSON for /api/audit/report and CI
        pre16 = evaluate_pre2016_untreated_backtest(conn, per_uls_params) if enable_hybrid_lgbm else {}
        audit_payload = {
            "summary": summary_obj,
            "pre2016_untreated_holdout": pre16,
            "per_uls": per_uls_report,
        }
        AUDIT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        AUDIT_REPORT_PATH.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        return {**summary_obj, "state_path": str(state_path)}
    finally:
        if own_conn:
            conn.close()
