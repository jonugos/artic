"""Step 3: Execute 4-cycle autonomous multi-family Champion-Challenger self-improvement benchmark."""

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
                "cycle_label": "cycle_1_classic_dlnm",
                "ridge_lambda": 12.0,
                "tune_lambda_cv": False,
                "recency_half_life_yr": None,
                "include_dow": False,
                "tune_ar_cv": False,
                "enable_hybrid_lgbm": False,
                "use_ipma_bias": False,
            },
            {
                "cycle_label": "cycle_2_recency_adaptive_ridge",
                "ridge_lambda": 12.0,
                "tune_lambda_cv": True,
                "recency_half_life_yr": 4.5,
                "include_dow": True,
                "tune_ar_cv": False,
                "enable_hybrid_lgbm": False,
                "use_ipma_bias": True,
            },
            {
                "cycle_label": "cycle_3_causal_ar_state_calibration",
                "ridge_lambda": 12.0,
                "tune_lambda_cv": True,
                "recency_half_life_yr": 4.5,
                "include_dow": True,
                "tune_ar_cv": True,
                "enable_hybrid_lgbm": False,
                "use_ipma_bias": True,
            },
            {
                "cycle_label": "cycle_4_champion_multi_family_hybrid",
                "ridge_lambda": 12.0,
                "tune_lambda_cv": True,
                "recency_half_life_yr": 4.5,
                "include_dow": True,
                "tune_ar_cv": True,
                "enable_hybrid_lgbm": True,
                "use_ipma_bias": True,
            },
        ]
        for cfg in cycles:
            print(f"Running {cfg['cycle_label']}...")
            res = run_champion_challenger_cycle(conn=conn, **cfg)
            print("  Result:", json.dumps(res, ensure_ascii=False))

        rows = conn.execute(
            """
            SELECT run_id, cycle_label, n_regions, mean_rmse_baseline,
                   mean_rmse_dlnm, mean_rmse_champion, skill_gain_vs_baseline_pct, n_promoted_hybrid
            FROM self_improvement_runs
            ORDER BY run_id
            """
        ).fetchall()
        print("\n4-Cycle Self-Improvement Progression Table:")
        for r in rows:
            print(dict(r))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
