"""Step 10: Autonomous 5-Cycle Methodological Self-Audit & Sweet-Spot Verification Loop for ARTIC v1.0.0.

Executes progressive ablation cycles across all 4 100%-weekly continuously updated international cohorts
(Intercontinental Sovereign OECD + Eurostat + CDC Countries, North America US 53 States 2014 - 2026,
Europe 206 NUTS-2 Provinces, Europe 745 NUTS-3 Districts) + Vulnerable Strata (Sovereign >= 65y,
Europe >= 85y, US Pneumonia & Influenza):
  - Cycle 0: Legacy Single-Anchor Additive Clipped-QP DLNM (no multi-metro, no QV2M/shock, no BLUP, no pathogens)
  - Cycle 1: + GeoNames cities15000 Multi-Metro Urban Exposure & Multiplicative Log-Link NB2 Cross-Basis
  - Cycle 2: + Biophysical Specific Humidity (QV2M) & 21d Cold-Snap Shock + Walk-Forward Pre-Season Anchor
  - Cycle 3: + Second-Stage Multivariate Empirical-Bayes BLUP Meta-Regression & Split-Conformal Calibration
  - Cycle 4: + Live Multi-Source Pathogen Synergy (CDC NHSN / ECDC ERVISS / WHO FluNet) + State-Space + 51m ECMWF
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.engine import (
    EngineConfig,
    preload_continuous_global_context,
    run_global_multiscale_pipeline,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LEDGER_PATH = DATA_CACHE_DIR / "methodological_audit_ledger.json"
COHORT_KEYS = [
    "tier1_global_weekly",
    "tier2a_us_states",
    "tier2b_europe_nuts2",
    "tier3_europe_nuts3_districts",
]


def _extract_compact_cycle(res: Dict[str, Any], label: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"cycle": label, "cohorts": {}}
    for k in COHORT_KEYS:
        s = res[k]["summary"]
        out["cohorts"][k] = {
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
    return out


def main() -> None:
    ctx = preload_continuous_global_context(force_refresh=False, fetch_live_nwp=True)
    cycles = [
        (
            "Cycle 0: Legacy Single-Anchor Additive Clipped-QP DLNM",
            EngineConfig(False, False, False, False, False, False, False, False),
            False,
        ),
        (
            "Cycle 1: + GeoNames Urban Multi-Metro & Log-Link NB2 Cross-Basis",
            EngineConfig(True, True, False, False, False, False, False, False),
            False,
        ),
        (
            "Cycle 2: + Specific Humidity (QV2M), 21d Cold Shock & Walk-Forward Anchor",
            EngineConfig(True, True, True, True, False, False, False, False),
            False,
        ),
        (
            "Cycle 3: + Multivariate Empirical-Bayes BLUP & Split-Conformal Calibration",
            EngineConfig(True, True, True, True, True, True, False, False),
            False,
        ),
        (
            "Cycle 4: + Live Pathogen Synergy (NHSN/ERVISS/FluNet) + State-Space + 51m ECMWF",
            EngineConfig(True, True, True, True, True, True, True, True),
            True,
        ),
    ]

    ledger = []
    final_res: Dict[str, Any] = {}
    for label, cfg, is_final in cycles:
        logger.info("================ Running %s ================", label)
        res = run_global_multiscale_pipeline(
            force_refresh=False,
            cfg=cfg,
            save_outputs=is_final,
            fetch_live_nwp=is_final,
            run_replays=is_final,
            preloaded_ctx=ctx,
            run_auxiliary_strata=is_final,
        )
        comp = _extract_compact_cycle(res, label)
        ledger.append(comp)
        if is_final:
            final_res = res
        for k in COHORT_KEYS:
            c = comp["cohorts"][k]
            logger.info(
                "  %-30s n=%3d | CRPSS=%+6.2f%% (med %+6.2f%%, %4.1f%%+) | RMSE=%+6.2f%% | AUC=%s | BSS=%+6.3f | Cov95=%5.1f%%",
                k,
                c["n_units"],
                c["mean_crpss_pct"],
                c["median_crpss_pct"],
                c["pct_positive_crpss"],
                c["mean_rmse_skill_pct"],
                str(c["pooled_roc_auc_15pct"]),
                c["pooled_bss"],
                c["mean_qp_95_coverage_pct"],
            )

    anchor_audit = {}
    for iso in ("USA", "CAN", "AUS", "CHL", "NZL", "GBR", "ISR"):
        u = final_res["tier1_global_weekly"]["per_unit"].get(iso)
        if u:
            anchor_audit[iso] = {
                "lat": u["lat"],
                "lon": u["lon"],
                "top_cities": u.get("top_cities", []),
                "zone": u["zone"],
                "mmt_c": u["mmt_c"],
                "q35_gkg": u.get("q35_gkg"),
                "latest_week": u.get("latest_week"),
                "crpss_pct": u["crpss_pct"],
                "cov95_pct": u["qp_95_coverage_pct"],
            }

    gates = {}
    all_passed = True
    c4 = ledger[-1]["cohorts"]
    for k in COHORT_KEYS:
        m = c4[k]
        ok_crpss = m["mean_crpss_pct"] > 0.0 and m["median_crpss_pct"] > 0.0
        ok_bss = m["pooled_bss"] > 0.0
        ok_cov = 91.0 <= m["mean_qp_95_coverage_pct"] <= 98.5
        bm = final_res[k]["competing_benchmarks"]
        ok_beats_pt = m["mean_crpss_pct"] > bm.get("pure_temp_dlnm_blup_crpss_pct", -999.0)
        ok_beats_gbr = m["mean_crpss_pct"] > bm.get("gradient_boosted_ml_test_crpss_pct", -999.0)
        ok_beats_gbdt = m["mean_crpss_pct"] > bm.get("gbdt_pooled_test_crpss_pct", -999.0)
        gates[k] = {
            "crpss_pos": ok_crpss,
            "bss_pos": ok_bss,
            "cov95_calibrated": ok_cov,
            "beats_pure_temp_blup": ok_beats_pt,
            "beats_gbr_ml": ok_beats_gbr,
            "beats_gbdt_pooled": ok_beats_gbdt,
            "all_ok": ok_crpss and ok_bss and ok_cov and ok_beats_pt and ok_beats_gbr,
        }
        if not gates[k]["all_ok"]:
            all_passed = False

    payload = {
        "generated_at": final_res["generated_at"],
        "data_freshness": final_res["data_freshness"],
        "all_sweet_spot_gates_passed": all_passed,
        "gates": gates,
        "large_country_urban_anchor_audit": anchor_audit,
        "vulnerable_strata_summary": final_res["vulnerable_strata"],
        "zero_shot_loco_transfer": final_res.get("zero_shot_loco_transfer", {}),
        "noaa_gfsmex_archived_nwp": final_res.get("noaa_gfsmex_archived_nwp", {}),
        "cams_pm25_sensitivity": final_res.get("cams_pm25_sensitivity", {}),
        "realtime_2week_replays": {k: v["horizons"] for k, v in final_res["realtime_2week_replays"].items()},
        "cycles": ledger,
    }
    LEDGER_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== METHODOLOGICAL SWEET-SPOT AUDIT SUMMARY ===")
    print(json.dumps({
        "all_passed": all_passed,
        "data_freshness": final_res["data_freshness"],
        "gates": gates,
        "benchmarks": {k: final_res[k]["competing_benchmarks"] for k in COHORT_KEYS},
        "realtime_2week": payload["realtime_2week_replays"],
    }, indent=2))


if __name__ == "__main__":
    main()
