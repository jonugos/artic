"""Sync and verify all 2000 - 2026 openly accessible public mortality, demographic, virological, and NWP repositories."""

import logging
from pathlib import Path

from artic.data_sources import (
    GLOBAL_CACHE_DIR,
    NASA_POWER_DAILY_DIR,
    fetch_eurostat_age_weekly,
    fetch_eurostat_nuts2,
    fetch_eurostat_nuts3,
    fetch_noaa_gfsmex_archived_nwp,
    fetch_oecd_eu_sovereign_weekly,
    fetch_statcan_provincial_elderly_share,
    fetch_statcan_weekly_mortality,
    fetch_us_census_state_elderly_share,
    fetch_who_flunet_global,
    sync_nasa_power_synoptic_grid,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    us_el = fetch_us_census_state_elderly_share()
    ca_el = fetch_statcan_provincial_elderly_share()
    logger.info("US Census 2022 >= 65y: n=%d (UT=%.2f%%, FL=%.2f%%, ME=%.2f%%)", len(us_el), us_el.get("US-UT", 0), us_el.get("US-FL", 0), us_el.get("US-ME", 0))
    logger.info("StatCan 2022 >= 65y: n=%d (AB=%.2f%%, ON=%.2f%%, NB=%.2f%%)", len(ca_el), ca_el.get("CA-AB", 0), ca_el.get("CA-ON", 0), ca_el.get("CA-NB", 0))

    sc = fetch_statcan_weekly_mortality()
    logger.info("StatCan weekly: %d rows (%s .. %s)", len(sc), sc["time_key"].min(), sc["time_key"].max())

    eu_ag = fetch_eurostat_age_weekly()
    logger.info("Eurostat age weekly: %d rows (%s .. %s)", len(eu_ag), eu_ag["time_str"].min(), eu_ag["time_str"].max())

    eu_n2 = fetch_eurostat_nuts2()
    logger.info("Eurostat NUTS-2 weekly: %d rows (%s .. %s)", len(eu_n2), eu_n2["time_str"].min(), eu_n2["time_str"].max())

    eu_n3 = fetch_eurostat_nuts3()
    logger.info("Eurostat NUTS-3 weekly: %d rows (%s .. %s)", len(eu_n3), eu_n3["time_str"].min(), eu_n3["time_str"].max())

    sov = fetch_oecd_eu_sovereign_weekly()
    logger.info("Sovereign weekly: %d rows (%s .. %s)", len(sov), sov["time_key"].min(), sov["time_key"].max())

    flu = fetch_who_flunet_global()
    logger.info("WHO FluNet weekly: %d rows (%s .. %s)", len(flu), flu["time_key"].min(), flu["time_key"].max())

    # Upgrade all existing 1.5-deg NASA POWER cells to 2000-01-01 .. latest
    cells = []
    for p in sorted(NASA_POWER_DAILY_DIR.glob("*.parquet")):
        parts = p.stem.split("_")
        if len(parts) == 2:
            cells.append((float(parts[0]), float(parts[1])))
    logger.info("Upgrading %d cached NASA POWER MERRA-2 cells to 2000-01-01 .. latest...", len(cells))
    sync_nasa_power_synoptic_grid(cells, max_workers=10, force=False)

    # Fetch real archived operational NOAA GFS-MEX 00 UTC across all 53 US jurisdictions (D+1..D+8)
    gfs = fetch_noaa_gfsmex_archived_nwp()
    logger.info(
        "NOAA GFS-MEX archived NWP: %d rows, %d US jurisdictions, leads=%s (%s .. %s)",
        len(gfs),
        gfs["unit_id"].nunique() if not gfs.empty else 0,
        sorted(gfs["lead_d"].unique().tolist()) if not gfs.empty else [],
        gfs["date"].min() if not gfs.empty else "N/A",
        gfs["date"].max() if not gfs.empty else "N/A",
    )


if __name__ == "__main__":
    main()
