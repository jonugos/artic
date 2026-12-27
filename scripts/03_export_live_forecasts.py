"""Export live prospective 14-day 51-member ECMWF IFS ensemble forecasts for ARTIC v1.0.0."""

import json
import logging

import numpy as np
import pandas as pd

from artic.data_sources import GLOBAL_CACHE_DIR, dewpoint_to_qv2m_gkg
from artic.engine import GLOBAL_LIVE_PATH, GLOBAL_VAL_PATH, cold_exposure_basis

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    if not GLOBAL_VAL_PATH.exists():
        raise FileNotFoundError(f"Run scripts/02_run_multiscale_validation.py first ({GLOBAL_VAL_PATH} missing).")
    gv = json.loads(GLOBAL_VAL_PATH.read_text(encoding="utf-8"))
    ens_p = GLOBAL_CACHE_DIR / "ecmwf_51m_ensemble.json"
    ens_map = json.loads(ens_p.read_text(encoding="utf-8")) if ens_p.exists() else {}

    plumes = {}
    for ck in ("tier1_sovereign_weekly", "tier2a_north_america", "tier2b_europe_nuts2"):
        for uid, u in gv[ck]["per_unit"].items():
            if uid not in ("US-NY", "CA-ON", "ES30", "SE11", "AUS", "CHL"):
                continue
            ens = ens_map.get(uid)
            if not ens or not ens.get("tmean_members"):
                continue
            tm = np.array([m[-14:] for m in ens["tmean_members"]], dtype=float)
            td_raw = ens.get("tdew_members")
            td = np.array([m[-14:] for m in td_raw], dtype=float) if td_raw else (tm - 3.0)
            mmt = float(u["mmt_c"])
            dates = ens["time"][-14:]
            plumes[uid] = {
                "id": uid,
                "name": u["name"],
                "zone": u["zone"],
                "mmt_c": mmt,
                "n_ecmwf_members": int(tm.shape[0]),
                "fc_dates": dates,
                "fc_tmean_mean_c": np.round(np.nanmean(tm, axis=0), 2).tolist(),
                "fc_tmean_p10_c": np.round(np.nanpercentile(tm, 10, axis=0), 2).tolist(),
                "fc_tmean_p90_c": np.round(np.nanpercentile(tm, 90, axis=0), 2).tolist(),
                "fc_cold_deficit_mean_c": np.round(np.nanmean(np.maximum(0.0, mmt - tm), axis=0), 2).tolist(),
            }

    payload = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "n_ecmwf_cached_units": len(ens_map),
        "sample_51m_plumes": plumes,
    }
    GLOBAL_LIVE_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Exported live 51-member ECMWF forecast state to %s (%d exemplar plumes).", GLOBAL_LIVE_PATH, len(plumes))


if __name__ == "__main__":
    main()
