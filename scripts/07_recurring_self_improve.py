"""Standalone recurring self-improvement daemon/CLI for ARTIC (sync -> ledger verify -> Champion-Challenger)."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.data.air_quality import sync_air_quality
from artic_pt.data.db import get_connection
from artic_pt.data.erviss_virology import sync_erviss_virology
from artic_pt.data.evm_sico import sync_evm_sico
from artic_pt.data.ipma_live import sync_ipma_live
from artic_pt.data.sns_api import sync_sns_national
from artic_pt.data.weather_nwp import sync_national_weather
from artic_pt.learning.self_improver import run_champion_challenger_cycle


def run_once(skip_sync: bool = False) -> dict:
    conn = get_connection()
    try:
        if not skip_sync:
            print("[ARTIC Recurring] Syncing DGS eVM/SICO, IPMA, Open-Meteo (11-var + CAMS AQ), ECDC ERVISS, and SNS...")
            sync_ipma_live(conn)
            sync_evm_sico(conn)
            sync_national_weather(conn)
            sync_air_quality(conn)
            sync_erviss_virology(conn)
            sync_sns_national(conn)

        print("[ARTIC Recurring] Running nested-CV multi-family Champion-Challenger tournament (v3.1)...")
        res = run_champion_challenger_cycle(
            conn=conn,
            cycle_label="cycle_recurring_autonomous",
            ridge_lambda=45.0,
            tune_lambda_cv=True,
            recency_half_life_yr=4.5,
            include_dow=True,
            tune_ar_cv=True,
            use_v3_calendar=True,
            use_smooth_splines=True,
            use_multihazard_v3=True,
            cv_mode="rolling_4winter",
            enable_eb_pooling=True,
            enable_hybrid_lgbm=True,
            use_ipma_bias=True,
        )
        print("[ARTIC Recurring] Result:", json.dumps(res, ensure_ascii=False))
        return res
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="ARTIC Autonomous Recurring Self-Improvement Runner")
    parser.add_argument("--once", action="store_true", help="Run a single sync + self-improvement cycle and exit")
    parser.add_argument("--skip-sync", action="store_true", help="Skip live HTTP downloads and re-run model tournament only")
    parser.add_argument("--loop-hours", type=float, default=6.0, help="Hours between recurring cycles in daemon mode")
    args = parser.parse_args()

    if args.once:
        run_once(skip_sync=args.skip_sync)
        return

    while True:
        try:
            run_once(skip_sync=args.skip_sync)
        except Exception as exc:
            print(f"[ARTIC Recurring] Cycle failed (will retry next interval): {exc}")
        time.sleep(max(0.25, args.loop_hours) * 3600.0)


if __name__ == "__main__":
    main()
