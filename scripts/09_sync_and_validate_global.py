"""Step 9: Synchronize open Global (World Mortality) & Pan-European (Eurostat NUTS-2/3) cohorts with Meteostat WMO stations and run blind multi-scale validation."""

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.global_model.engine import run_global_multiscale_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    res = run_global_multiscale_pipeline(force_refresh=False)
    summary = {
        "generated_at": res["generated_at"],
        "n_unique_wmo_stations_cached": res["n_unique_wmo_stations_cached"],
        "tier1_global_weekly": {"n_units": res["tier1_global_weekly"]["n_units"], "summary": res["tier1_global_weekly"]["summary"]},
        "tier1_global_monthly": {"n_units": res["tier1_global_monthly"]["n_units"], "summary": res["tier1_global_monthly"]["summary"]},
        "tier2a_europe_nuts2": {
            "n_units": res["tier2a_europe_nuts2"]["n_units"],
            "n_countries": res["tier2a_europe_nuts2"]["n_countries"],
            "summary": res["tier2a_europe_nuts2"]["summary"],
        },
        "tier2b_europe_nuts3": {
            "n_units": res["tier2b_europe_nuts3"]["n_units"],
            "n_countries": res["tier2b_europe_nuts3"]["n_countries"],
            "summary": res["tier2b_europe_nuts3"]["summary"],
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
