"""Step 9: Synchronize 100%-weekly continuously updated Global Sovereign (OECD + Eurostat + CDC),
North American (US CDC 53 Jurisdictions, 2014 - 2026), and Pan-European (NUTS-2/NUTS-3 Districts)
cohorts with GeoNames urban anchors, NASA POWER MERRA-2 (QV2M), CDC NHSN, ECDC ERVISS, WHO FluNet,
and 51-member ECMWF IFS ensembles."""

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.global_model.engine import EngineConfig, run_global_multiscale_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

COHORT_KEYS = [
    "tier1_global_weekly",
    "tier2a_us_states",
    "tier2b_europe_nuts2",
    "tier3_europe_nuts3_districts",
]


def main() -> None:
    res = run_global_multiscale_pipeline(
        force_refresh=False,
        cfg=EngineConfig(run_competing_benchmarks=True),
        save_outputs=True,
        fetch_live_nwp=True,
        run_replays=True,
    )
    summary = {
        "generated_at": res["generated_at"],
        "data_freshness": res["data_freshness"],
        "cohorts": {
            k: {
                "n_units": res[k]["n_units"],
                "pos_pct": res[k]["summary"]["pct_positive_crpss"],
                "crpss": res[k]["summary"]["mean_crpss_pct"],
                "crpss_ci95": res[k]["summary"]["crpss_boot_ci95"],
                "med_crpss": res[k]["summary"]["median_crpss_pct"],
                "rmse": res[k]["summary"]["mean_rmse_skill_pct"],
                "expl_var_pct": res[k]["summary"]["explainable_non_poisson_var_pct"],
                "bss": res[k]["summary"]["pooled_bss"],
                "cov95": res[k]["summary"]["mean_qp_95_coverage_pct"],
                "auc": res[k]["summary"]["pooled_roc_auc_15pct"],
                "partition": res[k]["partition"],
                "benchmarks": res[k]["competing_benchmarks"],
            }
            for k in COHORT_KEYS
        },
        "key_regions": {
            "USA": res["tier1_global_weekly"]["per_unit"].get("USA"),
            "AUS": res["tier1_global_weekly"]["per_unit"].get("AUS"),
            "CHL": res["tier1_global_weekly"]["per_unit"].get("CHL"),
            "GBR": res["tier1_global_weekly"]["per_unit"].get("GBR"),
            "ES30": res["tier2b_europe_nuts2"]["per_unit"].get("ES30"),
            "US-NY": res["tier2a_us_states"]["per_unit"].get("US-NY"),
        },
        "vulnerable_strata": res["vulnerable_strata"],
        "realtime_2week": {k: v["horizons"] for k, v in res["realtime_2week_replays"].items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
