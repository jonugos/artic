"""Step 10: Autonomous 4-Cycle Methodological Self-Audit & Sweet-Spot Verification Loop for ARTIC v1.0.0.

Executes progressive ablation cycles across all 5 international cohorts (Global Weekly, Global Monthly,
North America US 52 States, Europe NUTS-2 Provinces, Europe NUTS-3 Districts) + 32-Country Elderly 65+/85+:
  - Cycle 0: Baseline single-point exposure + static pre-2022 linear trend + clipped QP (phi <= 40) + no FluNet
  - Cycle 1: + GeoNames cities15000 multi-metro urban population exposure (zero geometric centroids)
  - Cycle 2: + Expanding-window seasonal walk-forward recalibration + damped pre-season non-winter level anchor
  - Cycle 3: + Negative Binomial (NB2) quadratic variance + inner-CV split-conformal calibration
  - Cycle 4: + Causal WHO FluNet (>= 2w lag) respiratory co-circulation + 51-member ECMWF IFS live ensemble + 2-week replays
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.data_sources import (
    build_population_weighted_urban_anchors,
    fetch_eurostat_age_weekly,
    fetch_eurostat_nuts2,
    fetch_eurostat_nuts3,
    fetch_geonames_cities15000,
    fetch_gisco_boundaries,
    fetch_meteostat_station_catalog,
    fetch_openmeteo_recent_and_forecast_batch,
    fetch_us_cdc_state_weekly,
    fetch_who_flunet_global,
    fetch_world_mortality,
    fetch_worldbank_demography,
    load_station_daily_weather,
    sync_meteostat_daily_batch,
)
from artic_pt.global_model.engine import EngineConfig, _build_flunet_lookup, run_global_multiscale_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LEDGER_PATH = DATA_CACHE_DIR / "methodological_audit_ledger.json"
COHORT_KEYS = [
    "tier1_global_weekly",
    "tier1_global_monthly",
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


def _preload_shared_context() -> Dict[str, Any]:
    gisco = fetch_gisco_boundaries(force=False)
    cities_df = fetch_geonames_cities15000(force=False)
    wb_demo = fetch_worldbank_demography(force=False)
    stations_df = fetch_meteostat_station_catalog(force=False)
    anchors = build_population_weighted_urban_anchors(gisco, cities_df, stations_df)

    wm_df = fetch_world_mortality(force=False)
    cdc_df = fetch_us_cdc_state_weekly(force=False)
    n2_df = fetch_eurostat_nuts2(force=False)
    n3_df = fetch_eurostat_nuts3(force=False)
    eu_age_df = fetch_eurostat_age_weekly(force=False)
    flu_df = fetch_who_flunet_global(force=False)
    flunet_map = _build_flunet_lookup(flu_df)

    needed_sids = []
    for tier_k in ("world", "us_states", "nuts2", "nuts3"):
        for meta in anchors[tier_k].values():
            for a in meta["anchors"]:
                needed_sids.append(a["station_id"])
    sync_meteostat_daily_batch(needed_sids, max_workers=16)

    live_coords_all = []
    for uid, m in anchors["us_states"].items():
        live_coords_all.append((uid, m["lat"], m["lon"]))
    for uid, m in anchors["world"].items():
        if uid in set(wm_df["iso3c"].unique()):
            live_coords_all.append((uid, m["lat"], m["lon"]))
    for uid, m in anchors["nuts2"].items():
        if uid in set(n2_df["geo"].unique()):
            live_coords_all.append((uid, m["lat"], m["lon"]))
    fc_recent = fetch_openmeteo_recent_and_forecast_batch(live_coords_all, past_days=92, forecast_days=14, chunk_size=45)

    sid_recent_map: Dict[str, Dict[str, Any]] = {}
    for tier_k in ("us_states", "nuts2", "world"):
        for uid, m in anchors[tier_k].items():
            if uid in fc_recent and m["anchors"]:
                for a in m["anchors"]:
                    sid_recent_map.setdefault(a["station_id"], fc_recent[uid])

    logger.info("Loading %d unique urban WMO station daily series into RAM once...", len(set(needed_sids)))
    st_cache = {sid: load_station_daily_weather(sid, recent_stitch=sid_recent_map.get(sid)) for sid in sorted(set(needed_sids))}
    return {
        "gisco": gisco,
        "wb_demo": wb_demo,
        "anchors": anchors,
        "wm_df": wm_df,
        "cdc_df": cdc_df,
        "n2_df": n2_df,
        "n3_df": n3_df,
        "eu_age_df": eu_age_df,
        "flu_df": flu_df,
        "flunet_map": flunet_map,
        "fc_recent": fc_recent,
        "st_cache": st_cache,
    }


def main() -> None:
    ctx = _preload_shared_context()
    cycles = [
        ("Cycle 0: Legacy Single-Anchor + Static Trend + Clipped QP", EngineConfig(False, False, False, False), False),
        ("Cycle 1: + GeoNames Urban Multi-Metro Exposure", EngineConfig(True, False, False, False), False),
        ("Cycle 2: + Seasonal Walk-Forward & Pre-Season Level Anchor", EngineConfig(True, True, False, False), False),
        ("Cycle 3: + NB2 Quadratic Variance & Split-Conformal Calibration", EngineConfig(True, True, True, False), False),
        ("Cycle 4: + Causal WHO FluNet Virology & 51-Member ECMWF Ensemble", EngineConfig(True, True, True, True), True),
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

    # Verify urban anchor coordinates for large countries (zero desert/tundra/alpine centroid mismatches)
    anchor_audit = {}
    for iso in ("USA", "CAN", "RUS", "AUS", "JPN", "MEX", "BRA"):
        u = final_res["tier1_global_weekly"]["per_unit"].get(iso) or final_res["tier1_global_monthly"]["per_unit"].get(iso)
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

    # Check sweet-spot gates
    gates = {}
    all_passed = True
    c4 = ledger[-1]["cohorts"]
    for k in COHORT_KEYS:
        m = c4[k]
        ok_crpss = m["mean_crpss_pct"] > 0.0 and m["median_crpss_pct"] > 0.0
        ok_bss = m["pooled_bss"] > 0.0
        ok_cov = 91.5 <= m["mean_qp_95_coverage_pct"] <= 97.0
        gates[k] = {"crpss_pos": ok_crpss, "bss_pos": ok_bss, "cov95_calibrated": ok_cov, "all_ok": ok_crpss and ok_bss and ok_cov}
        if not gates[k]["all_ok"]:
            all_passed = False

    payload = {
        "generated_at": final_res["generated_at"],
        "all_sweet_spot_gates_passed": all_passed,
        "gates": gates,
        "large_country_urban_anchor_audit": anchor_audit,
        "vulnerable_strata_summary": final_res["vulnerable_strata"],
        "realtime_2week_replays": {
            k: v["horizons"] for k, v in final_res["realtime_2week_replays"].items()
        },
        "cycles": ledger,
    }
    LEDGER_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== METHODOLOGICAL SWEET-SPOT AUDIT SUMMARY ===")
    print(json.dumps({"all_passed": all_passed, "gates": gates, "anchor_audit": anchor_audit, "realtime_2week": payload["realtime_2week_replays"]}, indent=2))


if __name__ == "__main__":
    main()
