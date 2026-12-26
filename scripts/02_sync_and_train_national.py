"""Step 2: Synchronize public operational forecast inputs (and optional validation feeds) and train ARTIC."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.data.air_quality import sync_air_quality
from artic_pt.data.db import get_connection, get_db_summary
from artic_pt.data.erviss_virology import sync_erviss_virology
from artic_pt.data.evm_sico import sync_evm_sico
from artic_pt.data.ipma_live import sync_ipma_live
from artic_pt.data.sns_api import sync_sns_national
from artic_pt.data.weather_nwp import sync_national_weather
from artic_pt.learning.self_improver import run_champion_challenger_cycle


def _safe_sync(fn, conn, label: str):
    try:
        return fn(conn)
    except Exception as exc:
        return {"status": "skipped", "source": label, "error": str(exc)}


def main() -> None:
    conn = get_connection()
    try:
        print("=== Public Operational Forecast Inputs (Available at Calculation Time t_now) ===")
        print("[1/6] Syncing Open-Meteo National Synoptic Grid (+14d NWP forecast)...")
        print("  Weather:", json.dumps(_safe_sync(sync_national_weather, conn, "weather"), ensure_ascii=False))
        print("[2/6] Syncing IPMA Open Data (live physical stations + district warnings)...")
        print("  IPMA:", json.dumps(_safe_sync(sync_ipma_live, conn, "ipma"), ensure_ascii=False))
        print("[3/6] Syncing CAMS/Open-Meteo Air Quality (PM2.5/NO2 +5d forecast)...")
        print("  AQ:", json.dumps(_safe_sync(sync_air_quality, conn, "aq"), ensure_ascii=False))
        print("[4/6] Syncing Portal da Transparencia SNS (public 24/7 ED CSH + CSP ILI)...")
        print("  SNS:", json.dumps(_safe_sync(sync_sns_national, conn, "sns"), ensure_ascii=False))
        print("[5/6] Syncing DGS eVM/SICO historical consolidated mortality (<= t_now-3d + validation targets)...")
        print("  SICO:", json.dumps(_safe_sync(sync_evm_sico, conn, "sico"), ensure_ascii=False))

        print("=== Optional Contextual / Validation Feed (Not Used in Forecast Equations) ===")
        print("[6/6] Syncing ECDC ERVISS Portugal Virology (contextual audit only)...")
        print("  ERVISS:", json.dumps(_safe_sync(sync_erviss_virology, conn, "erviss"), ensure_ascii=False))

        print("\nTraining ARTIC production model (rolling 4-winter inner CV, blind OOS audit)...")
        r_cc = run_champion_challenger_cycle(
            conn=conn,
            cycle_label="artic_production",
            ridge_lambda=45.0,
            tune_lambda_cv=True,
            recency_half_life_yr=4.5,
            include_dow=True,
            tune_ar_cv=True,
            use_v3_calendar=True,
            use_smooth_splines=True,
            use_multihazard_v3=True,
            use_elderly_exposure=True,
            cv_mode="rolling_4winter",
            enable_eb_pooling=True,
            enable_hybrid_lgbm=True,
            use_ipma_bias=True,
        )
        print("  ARTIC Production Result:", json.dumps(r_cc, ensure_ascii=False))
        print("\nDatabase Summary:")
        print(json.dumps(get_db_summary(conn), indent=2, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
