"""Step 2: Synchronize all 4 national free open-data sources and train initial ARTIC models."""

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


def main() -> None:
    conn = get_connection()
    try:
        print("[1/7] Syncing DGS eVM/SICO national mortality...")
        print("  SICO:", json.dumps(sync_evm_sico(conn), ensure_ascii=False))
        print("[2/7] Syncing IPMA Open Data (physical stations + district warnings)...")
        print("  IPMA:", json.dumps(sync_ipma_live(conn), ensure_ascii=False))
        print("[3/7] Syncing Open-Meteo National Synoptic Grid (11 biometeo vars)...")
        print("  Weather:", json.dumps(sync_national_weather(conn), ensure_ascii=False))
        print("[4/7] Syncing CAMS/Open-Meteo Air Quality (PM2.5/NO2)...")
        print("  AQ:", json.dumps(sync_air_quality(conn), ensure_ascii=False))
        print("[5/7] Syncing ECDC ERVISS Portugal Virology (Flu/RSV/SARS-CoV-2)...")
        print("  ERVISS:", json.dumps(sync_erviss_virology(conn), ensure_ascii=False))
        print("[6/7] Syncing Portal da Transparencia SNS (24/7 ED CSH + CSP)...")
        print("  SNS:", json.dumps(sync_sns_national(conn), ensure_ascii=False))
        print("[7/7] Running Initial Champion-Challenger Training...")
        r_cc = run_champion_challenger_cycle(
            conn=conn,
            cycle_label="cycle_1_baseline_dlnm",
            ridge_lambda=12.0,
            enable_hybrid_lgbm=False,
            use_ipma_bias=False,
        )
        print("  Cycle 1:", json.dumps(r_cc, ensure_ascii=False))
        print("\nDatabase Summary:")
        print(json.dumps(get_db_summary(conn), indent=2, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
