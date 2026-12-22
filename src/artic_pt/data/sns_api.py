"""Portal da Transparencia do SNS connector: all-region daily flu and hospital respiratory surveillance."""

import logging
import sqlite3
from typing import Any, Dict

import numpy as np
import pandas as pd
import requests

from artic_pt.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

SNS_BASE = "https://transparencia.sns.gov.pt/api/explore/v2.1/catalog/datasets"


def _normalize_sns_region(raw: str) -> str:
    low = str(raw).strip().lower()
    if "alentejo" in low:
        return "Alentejo"
    if "algarve" in low:
        return "Algarve"
    if "norte" in low:
        return "Norte"
    if "centro" in low:
        return "Centro"
    if "lisboa" in low or "lvt" in low or "tejo" in low:
        return "LVT"
    return "Nacional"


def sync_sns_national(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Sync daily CSP flu & hospital ED respiratory share across all 5 mainland health regions + Nacional."""
    raw_csp = requests.get(f"{SNS_BASE}/atendimentos-nos-csp-gripe/exports/json", timeout=40).json()
    recs = []
    for r in raw_csp:
        dt = str(r.get("dia", ""))[:10]
        if not dt or dt < "2016-11-01":
            continue
        reg = _normalize_sns_region(r.get("regiao", ""))
        recs.append(
            {
                "region": reg,
                "date": dt,
                "csp_total": float(r.get("no_consultas_nos_csp") or 0.0),
                "csp_flu": float(r.get("no_consultas_gripe_nos_csp") or 0.0),
            }
        )
    df = pd.DataFrame(recs)
    nat = df.groupby("date", as_index=False)[["csp_total", "csp_flu"]].sum()
    nat["region"] = "Nacional"
    df_all = pd.concat([df.groupby(["region", "date"], as_index=False).sum(), nat], ignore_index=True)

    ed_map: Dict[tuple, float] = {}
    try:
        r_csh = requests.get(
            f"{SNS_BASE}/atividade-sindrome-gripal-csh/records",
            params={"limit": 100, "order_by": "periodo desc"},
            timeout=20,
        )
        if r_csh.status_code == 200:
            for item in r_csh.json().get("results", []):
                ind = str(item.get("indicador", "")).lower()
                if "respirat" in ind and item.get("periodo") and item.get("valor") is not None:
                    reg = _normalize_sns_region(item.get("ars", ""))
                    ed_map[(reg, str(item["periodo"])[:10])] = round(float(item["valor"]), 2)
    except Exception as exc:
        logger.warning("ARS CSH respiratory fetch skipped: %s", exc)

    flu_rows = []
    for reg, grp in df_all.groupby("region"):
        g = grp.sort_values("date").reset_index(drop=True)
        rt = g["csp_total"].rolling(7, min_periods=1).sum()
        rf = g["csp_flu"].rolling(7, min_periods=1).sum()
        rate_1k = np.where(rt > 0, (rf / rt) * 1000.0, 0.0)
        ili = np.round(np.clip(rate_1k * 15.0, 0.0, 220.0), 1)
        for row, ili_v in zip(g.itertuples(), ili):
            ed_v = ed_map.get((reg, row.date))
            flu_rows.append((reg, row.date, float(row.csp_total), float(row.csp_flu), float(ili_v), ed_v))

    conn.executemany(
        """
        INSERT OR REPLACE INTO sns_flu_regional_daily(
            region, date, csp_total, csp_flu, ili_equiv_index, ed_resp_pct
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        flu_rows,
    )
    conn.commit()
    set_meta(conn, "sns_last_sync", utc_now_iso())
    logger.info("Synced SNS national: %d regional flu rows.", len(flu_rows))
    return {"status": "ok", "flu_rows": len(flu_rows)}
