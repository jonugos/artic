"""Development hold-out evaluation of ARTIC v1.0.0 (winters 2023/24 - 2025/26).

These winters were inspected during model development, so they are reported as a development hold-out.
The untouched evaluation is scripts/04_run_temporal_replication.py. No performance thresholds are enforced:
the script only checks that every reported quantity is finite.
"""

import logging
import math
import sys

from artic.engine import GLOBAL_VAL_PATH, run_full_canonical_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _fmt(s: dict, k: str, ci: str) -> str:
    return f"{s[k]:+.2f}% [{s[ci][0]:.2f}, {s[ci][1]:.2f}]"


def main() -> None:
    res = run_full_canonical_validation()
    p = res["primary_subnational_809"]
    print("\n=== ARTIC v1.0.0 DEVELOPMENT HOLD-OUT (2023/24 - 2025/26) ===")
    print(f"Primary sub-national (N = {p['n_units']}, {p['n_clusters']} clusters): CRPSS {_fmt(p, 'mean_crpss_pct', 'crpss_cluster_ci95')} | "
          f"persistence {_fmt(p, 'mean_crpss_persistence_pct', 'crpss_persistence_cluster_ci95')} | Cov95 {p['mean_cov95_pct']}% (M0 {p['mean_cov95_m0_pct']}%)")
    bad = []
    for ck in ("tier1_sovereign_weekly", "tier2a_north_america", "tier2b_europe_nuts2", "tier3_europe_nuts3_districts"):
        s = res[ck]["summary"]
        print(f"  {ck} (n={res[ck]['n_units']}): CRPSS {_fmt(s, 'mean_crpss_pct', 'crpss_cluster_ci95')} | persistence {s['mean_crpss_persistence_pct']:+.2f}% | "
              f"M0 vs naive {s['mean_crpss_m0_vs_naive_pct']:+.2f}% | Cov95 {s['mean_cov95_pct']}% | MMT at bound {s['pct_mmt_at_search_bound']}%")
        for k in ("mean_crpss_pct", "mean_crpss_persistence_pct", "mean_cov95_pct"):
            if not math.isfinite(float(s[k])):
                bad.append(f"{ck}.{k}")
    wx = res["weather_information_ladder_us"]
    if wx.get("n_units"):
        lad = wx["ladder_crpss"]
        print("  US weather ladder: " + " < ".join(f"{k} {v['mean']:+.2f}%" for k, v in lad.items()))
        print(f"  BC-30 minus raw (week-ahead): {wx['paired']['bc30_minus_raw_weekahead']}")
    loco = res["loco_spatial_external_validation"]
    print(f"  LOCO (n={loco['n_countries']}): {loco['mean_crpss_pct']:+.2f}% {loco['crpss_boot_ci95']}")
    if bad:
        print("NON-FINITE RESULTS:", bad)
        sys.exit(2)
    print(f"Saved: {GLOBAL_VAL_PATH}")


if __name__ == "__main__":
    main()
