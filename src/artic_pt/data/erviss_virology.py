"""ECDC ERVISS open virological surveillance connector for Portugal (Influenza, RSV, SARS-CoV-2 positivity)."""

import io
import logging
import sqlite3
from typing import Any, Dict

import numpy as np
import pandas as pd
import requests

from artic_pt.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

ERVISS_NONSENTINEL_URL = (
    "https://raw.githubusercontent.com/EU-ECDC/Respiratory_viruses_weekly_data/main/data/nonSentinelTestsDetections.csv"
)


def sync_erviss_virology(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Fetch official Portugal weekly lab detections & tests for Influenza, RSV, and SARS-CoV-2."""
    resp = requests.get(ERVISS_NONSENTINEL_URL, timeout=35)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))

    pt = df[
        (df["countryname"] == "Portugal")
        & (df["age"] == "total")
        & (df["pathogen"].isin(["Influenza", "RSV", "SARS-CoV-2"]))
        & (df["indicator"].isin(["detections", "tests"]))
    ].copy()
    if pt.empty:
        return {"status": "empty", "rows": 0}

    # Keep total pathogen rows (not individual subtypes) to avoid double-counting
    pt_tot = pt[
        (pt["pathogensubtype"].astype(str).str.lower().isin(["total", "rsv", "sars-cov-2", "nan", "na"]))
        | (pt["pathogentype"] == pt["pathogen"])
    ].copy()
    pt_tot["value"] = pd.to_numeric(pt_tot["value"], errors="coerce").fillna(0.0)

    # Aggregate max per (yearweek, pathogen, indicator) in case of duplicate rows
    agg = pt_tot.groupby(["yearweek", "pathogen", "indicator"], as_index=False)["value"].max()
    piv = agg.pivot_table(index="yearweek", columns=["pathogen", "indicator"], values="value", fill_value=0.0)
    piv = piv.sort_index()

    def _pos_series(pathogen: str) -> pd.Series:
        det = piv[(pathogen, "detections")] if (pathogen, "detections") in piv.columns else pd.Series(0.0, index=piv.index)
        tst = piv[(pathogen, "tests")] if (pathogen, "tests") in piv.columns else pd.Series(0.0, index=piv.index)
        pos = np.where(tst >= 15.0, 100.0 * det / np.maximum(tst, 15.0), 0.0)
        return pd.Series(np.clip(pos, 0.0, 65.0), index=piv.index).rolling(2, min_periods=1).mean()

    flu_s = _pos_series("Influenza")
    rsv_s = _pos_series("RSV")
    cov_s = _pos_series("SARS-CoV-2")

    rows = []
    for yw in piv.index:
        f_v = round(float(flu_s.loc[yw]), 2)
        r_v = round(float(rsv_s.loc[yw]), 2)
        c_v = round(float(cov_s.loc[yw]), 2)
        comp = round(f_v + 1.2 * r_v + 0.5 * c_v, 2)
        rows.append((str(yw), f_v, r_v, c_v, comp))

    conn.executemany(
        """
        INSERT OR REPLACE INTO virology_national_weekly
        (year_week, flu_pos_pct, rsv_pos_pct, covid_pos_pct, composite_viral_pct)
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    set_meta(conn, "erviss_last_sync", utc_now_iso())
    logger.info("Synced ECDC ERVISS Portugal virology: %d weekly rows.", len(rows))
    return {"status": "ok", "rows": len(rows), "latest_week": rows[-1][0] if rows else ""}
