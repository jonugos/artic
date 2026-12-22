"""Step 3: Execute multi-cycle autonomous Champion-Challenger self-improvement benchmark."""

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
        cycles = [
            {
                "cycle_label": "cycle_1_baseline_dlnm",
                "ridge_lambda": 12.0,
                "enable_hybrid_lgbm": False,
                "lgbm_blend_weight": 0.0,
                "use_ipma_bias": False,
            },
            {
                "cycle_label": "cycle_2_tuned_dlnm_ipma_bias",
                "ridge_lambda": 6.0,
                "enable_hybrid_lgbm": False,
                "lgbm_blend_weight": 0.0,
                "use_ipma_bias": True,
            },
            {
                "cycle_label": "cycle_3_adaptive_hybrid_lgbm_promoted",
                "ridge_lambda": 6.0,
                "enable_hybrid_lgbm": True,
                "lgbm_blend_weight": 0.40,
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
        print("\nSelf-Improvement Progression Table:")
        for r in rows:
            print(dict(r))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
