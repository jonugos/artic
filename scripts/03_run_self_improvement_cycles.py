"""Step 3: Execute 5-cycle autonomous multi-strata Champion-Challenger ablation benchmark (ARTIC v4.1)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.data.db import get_connection
from artic_pt.learning.self_improver import run_champion_challenger_cycle


def main() -> None:
    conn = get_connection()
    try:
        conn.execute("DELETE FROM self_improvement_runs")
        conn.commit()
        cycles = [
            {
                "cycle_label": "cycle_1_v21_geometric_ref",
                "ridge_lambda": 12.0,
                "tune_lambda_cv": True,
                "recency_half_life_yr": 4.5,
                "include_dow": True,
                "tune_ar_cv": True,
                "use_v3_calendar": False,
                "use_smooth_splines": False,
                "use_multihazard_v3": False,
                "use_elderly_exposure": False,
                "cv_mode": "single_winter",
                "enable_eb_pooling": False,
                "enable_hybrid_lgbm": False,
                "use_ipma_bias": True,
            },
            {
                "cycle_label": "cycle_2_elderly_exposure_4winter_cv",
                "ridge_lambda": 45.0,
                "tune_lambda_cv": True,
                "recency_half_life_yr": 4.5,
                "include_dow": True,
                "tune_ar_cv": True,
                "use_v3_calendar": False,
                "use_smooth_splines": False,
                "use_multihazard_v3": False,
                "use_elderly_exposure": True,
                "cv_mode": "rolling_4winter",
                "enable_eb_pooling": False,
                "enable_hybrid_lgbm": False,
                "use_ipma_bias": True,
            },
            {
                "cycle_label": "cycle_3_stage1_mmt_multihazard",
                "ridge_lambda": 45.0,
                "tune_lambda_cv": True,
                "recency_half_life_yr": 4.5,
                "include_dow": True,
                "tune_ar_cv": True,
                "use_v3_calendar": False,
                "use_smooth_splines": True,
                "use_multihazard_v3": True,
                "use_elderly_exposure": True,
                "cv_mode": "rolling_4winter",
                "enable_eb_pooling": False,
                "enable_hybrid_lgbm": False,
                "use_ipma_bias": True,
            },
            {
                "cycle_label": "cycle_4_structural_holiday_eb_pooling",
                "ridge_lambda": 45.0,
                "tune_lambda_cv": True,
                "recency_half_life_yr": 4.5,
                "include_dow": True,
                "tune_ar_cv": True,
                "use_v3_calendar": True,
                "use_smooth_splines": True,
                "use_multihazard_v3": True,
                "use_elderly_exposure": True,
                "cv_mode": "rolling_4winter",
                "enable_eb_pooling": True,
                "enable_hybrid_lgbm": False,
                "use_ipma_bias": True,
            },
            {
                "cycle_label": "cycle_5_champion_v41_bilateral_multistrata",
                "ridge_lambda": 45.0,
                "tune_lambda_cv": True,
                "recency_half_life_yr": 4.5,
                "include_dow": True,
                "tune_ar_cv": True,
                "use_v3_calendar": True,
                "use_smooth_splines": True,
                "use_multihazard_v3": True,
                "use_elderly_exposure": True,
                "cv_mode": "rolling_4winter",
                "enable_eb_pooling": True,
                "enable_hybrid_lgbm": True,
                "use_ipma_bias": True,
            },
        ]
        for cfg in cycles:
            print(f"Running {cfg['cycle_label']}...", flush=True)
            res = run_champion_challenger_cycle(conn=conn, **cfg)
            print("  Result:", json.dumps(res, ensure_ascii=False), flush=True)

        rows = conn.execute(
            """
            SELECT run_id, cycle_label, n_regions, mean_rmse_baseline,
                   mean_rmse_dlnm, mean_rmse_champion, skill_gain_vs_baseline_pct, n_promoted_hybrid
            FROM self_improvement_runs
            ORDER BY run_id
            """
        ).fetchall()
        print("\n5-Cycle Self-Improvement Progression Table (ARTIC v4.1):")
        for r in rows:
            print(dict(r))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
