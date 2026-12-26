"""Step 9: Synchronize open Global, North American (US 52 States), and Pan-European (NUTS-2/3 Districts)
cohorts with GeoNames urban-weighted WMO stations, WHO FluNet, and 51-member ECMWF IFS ensembles."""

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.engine import EngineConfig, run_global_multiscale_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

COHORT_KEYS = [
    "tier1_global_weekly",
    "tier1_global_monthly",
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

    # Update final sweet-spot entry in methodological_audit_ledger.json if present
    ledger_p = DATA_CACHE_DIR / "methodological_audit_ledger.json"
    if ledger_p.exists():
        led = json.loads(ledger_p.read_text(encoding="utf-8"))
        final_cohorts = {}
        gates = {}
        all_ok = True
        for k in COHORT_KEYS:
            s = res[k]["summary"]
            final_cohorts[k] = {
                "n_units": res[k]["n_units"],
                "pct_positive_crpss": s["pct_positive_crpss"],
                "mean_crpss_pct": s["mean_crpss_pct"],
                "median_crpss_pct": s["median_crpss_pct"],
                "mean_rmse_skill_pct": s["mean_rmse_skill_pct"],
                "pooled_roc_auc_15pct": s["pooled_roc_auc_15pct"],
                "pooled_bss": s["pooled_bss"],
                "mean_qp_95_coverage_pct": s["mean_qp_95_coverage_pct"],
                "pit_hist_10bins": s["pit_hist_10bins"],
            }
            ok_c = s["mean_crpss_pct"] > 0.0 and s["median_crpss_pct"] > 0.0
            ok_b = s["pooled_bss"] > 0.0
            ok_cov = 91.5 <= s["mean_qp_95_coverage_pct"] <= 97.5
            gates[k] = {"crpss_pos": ok_c, "bss_pos": ok_b, "cov95_calibrated": ok_cov, "all_ok": ok_c and ok_b and ok_cov}
            if not gates[k]["all_ok"]:
                all_ok = False
        anchor_audit = {}
        for iso in ("USA", "CAN", "RUS", "AUS", "JPN", "MEX", "BRA"):
            u = res["tier1_global_weekly"]["per_unit"].get(iso) or res["tier1_global_monthly"]["per_unit"].get(iso)
            if u:
                anchor_audit[iso] = {
                    "lat": u["lat"],
                    "lon": u["lon"],
                    "top_cities": u.get("top_cities", []),
                    "zone": u["zone"],
                    "mmt_c": u["mmt_c"],
                    "crpss_pct": u["crpss_pct"],
                    "cov95_pct": u["qp_95_coverage_pct"],
                }
        led["generated_at"] = res["generated_at"]
        led["all_sweet_spot_gates_passed"] = all_ok
        led["gates"] = gates
        led["large_country_urban_anchor_audit"] = anchor_audit
        led["vulnerable_strata_summary"] = res["vulnerable_strata"]
        led["realtime_2week_replays"] = {k: v["horizons"] for k, v in res["realtime_2week_replays"].items()}
        if led.get("cycles"):
            led["cycles"][-1] = {
                "cycle": "Cycle 4: + Causal WHO FluNet, Finite-Sample Split-Conformal & 51-Member ECMWF Ensemble",
                "cohorts": final_cohorts,
            }
        ledger_p.write_text(json.dumps(led, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "generated_at": res["generated_at"],
        "n_unique_wmo_stations_cached": res["n_unique_wmo_stations_cached"],
        "cohorts": {
            k: {
                "n_units": res[k]["n_units"],
                "pos_pct": res[k]["summary"]["pct_positive_crpss"],
                "crpss": res[k]["summary"]["mean_crpss_pct"],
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
        "usa_madrid_check": {
            "USA": res["tier1_global_weekly"]["per_unit"].get("USA"),
            "ES30": res["tier2b_europe_nuts2"]["per_unit"].get("ES30"),
            "GBR": res["tier1_global_weekly"]["per_unit"].get("GBR"),
            "US-NY": res["tier2a_us_states"]["per_unit"].get("US-NY"),
        },
        "realtime_2week": {k: v["horizons"] for k, v in res["realtime_2week_replays"].items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
