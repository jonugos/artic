"""Untouched temporal replication of the frozen ARTIC v1.0.0 specification (winters 2016/17 - 2019/20).

Run once, after the specification-freeze commit. Every cutoff-dependent quantity is recomputed with data before
2016-10-01. Results are reported as obtained; no model changes are permitted after inspecting them.
"""

import logging

from artic.engine import GLOBAL_REPL_PATH, run_temporal_replication

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    res = run_temporal_replication()
    p = res["primary_subnational"]
    print("\n=== ARTIC v1.0.0 UNTOUCHED TEMPORAL REPLICATION (2016/17 - 2019/20) ===")
    print(f"Primary sub-national (N = {p['n_units']}): CRPSS {p['mean_crpss_pct']:+.2f}% {p['crpss_cluster_ci95']} | "
          f"persistence {p['mean_crpss_persistence_pct']:+.2f}% | Cov95 {p['mean_cov95_pct']}%")
    for ck in ("tier1_sovereign_weekly", "tier2a_north_america", "tier2b_europe_nuts2", "tier3_europe_nuts3_districts"):
        s = res[ck]["summary"]
        print(f"  {ck} (n={res[ck]['n_units']}): CRPSS {s['mean_crpss_pct']:+.2f}% {s['crpss_cluster_ci95']} | Cov95 {s['mean_cov95_pct']}% | "
              f"by winter: " + ", ".join(f"{k} {v['mean_crpss_pct']:+.1f}" for k, v in res[ck]["by_winter_season"].items()))
    loco = res["loco_spatial_external_validation"]
    print(f"  LOCO (n={loco['n_countries']}): {loco['mean_crpss_pct']:+.2f}% {loco['crpss_boot_ci95']}")
    print(f"Saved: {GLOBAL_REPL_PATH}")


if __name__ == "__main__":
    main()
