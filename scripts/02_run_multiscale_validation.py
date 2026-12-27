"""Run the full ARTIC v1.0.0 canonical two-stage NB2 DLNM + Cholesky REML validation and verify methodological gates."""

import json
import logging
import sys

from artic.engine import GLOBAL_VAL_PATH, run_full_canonical_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    res = run_full_canonical_validation()
    p809 = res["primary_subnational_809"]
    print("\n=== ARTIC v1.0.0 CANONICAL VALIDATION SUMMARY ===")
    print(f"Primary Non-Overlapping Sub-National (N = {p809['n_units']}): CRPSS = +{p809['mean_crpss_pct']}% {p809['crpss_boot_ci95']}, rWISS = +{p809['mean_rwiss_pct']}%, BLUP Gain = {p809['mean_blup_gain_pp']:+.2f} pp, Cov50 = {p809['mean_cov50_pct']}%, Cov95 = {p809['mean_cov95_pct']}%")
    for ck in ("tier1_sovereign_weekly", "tier2a_north_america", "tier2b_europe_nuts2", "tier3_europe_nuts3_districts"):
        c = res[ck]
        s = c["summary"]
        print(f"  {ck} (n={c['n_units']}): CRPSS={s['mean_crpss_pct']:+.2f}% {s['crpss_boot_ci95']} | rWISS={s['mean_rwiss_pct']:+.2f}% | LogScore={s['mean_nb2_log_score_skill']:+.4f} | BLUP={s['mean_blup_gain_pp']:+.2f} pp | Cov50={s['mean_cov50_pct']}% Cov95={s['mean_cov95_pct']}% | AUC15={s['pooled_roc_auc_15pct']} BSS15={s['pooled_bss_15pct']:+.3f} | AUCz2={s['pooled_roc_auc_z2']} BSSz2={s['pooled_bss_z2']:+.3f}")
    nwp = res["noaa_gfsmex_bc30_verification"]
    print(f"  Archived NOAA GFS-MEX ({nwp['n_units']} US states): D+1={nwp['horizons'].get('D+1',{}).get('bc30_mean_crpss_pct')}% .. D+7={nwp['horizons'].get('D+7',{}).get('bc30_mean_crpss_pct')}% .. D+8={nwp['horizons'].get('D+8',{}).get('bc30_mean_crpss_pct')}% | BC-30 vs Raw D+7: {nwp['bc30_vs_raw_d7_delta_crpss_pp']}")
    loco = res["loco_spatial_external_validation"]
    print(f"  LOCO Spatial External Validation (n={loco['n_countries']}): CRPSS={loco['mean_crpss_pct']:+.2f}% {loco['crpss_boot_ci95']} ({loco['pct_positive_crpss']}% pos)")
    sens = res["sensitivity_suite"]
    print(f"  2000-2023 vs 2015-2023 depth (EU NUTS-2): {sens['historical_depth_2000_vs_2015_eu_nuts2']}")
    print(f"  CAMS PM2.5 ({sens['cams_pm25_coexposure']['n_hubs_tested']} hubs): {sens['cams_pm25_coexposure']['mean_delta_crpss_pp']:+.2f} pp {sens['cams_pm25_coexposure']['delta_boot_ci95']}")

    # Strict methodological & calibration gates
    failures = []
    for ck in ("tier1_sovereign_weekly", "tier2a_north_america", "tier2b_europe_nuts2", "tier3_europe_nuts3_districts"):
        s = res[ck]["summary"]
        if s["mean_crpss_pct"] <= 0.0:
            failures.append(f"{ck}: CRPSS <= 0 ({s['mean_crpss_pct']})")
        if not (90.0 <= s["mean_cov95_pct"] <= 97.5):
            failures.append(f"{ck}: Cov95 out of nominal target [90.0, 97.5] ({s['mean_cov95_pct']})")
        if s["pooled_bss_15pct"] <= 0.0:
            failures.append(f"{ck}: BSS_15 <= 0 ({s['pooled_bss_15pct']})")
    if failures:
        print("\nMETHODOLOGICAL GATES WARNINGS:", failures)
        sys.exit(2)
    print(f"\nALL CANONICAL VALIDATION GATES PASSED cleanly. Output: {GLOBAL_VAL_PATH}")


if __name__ == "__main__":
    main()
