"""Portal da Transparencia do SNS connector: daily CSP flu + full 10-year 24/7 Hospital ED (CSH) respiratory & wait-time strain."""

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
    """Sync daily CSP flu + full 10-year 24/7 Hospital ED respiratory rate, volume, and triage wait time."""
    # 1. Primary Care (CSP) daily flu consultations
    raw_csp = requests.get(f"{SNS_BASE}/atendimentos-nos-csp-gripe/exports/json", timeout=45).json()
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

    # 2. Full 10-year 24/7 Hospital ED (CSH) respiratory diagnosis rate, episode volume & triage wait time
    ed_resp_map: Dict[tuple, float] = {}
    ed_ep_map: Dict[tuple, float] = {}
    ed_wait_map: Dict[tuple, float] = {}
    try:
        raw_csh = requests.get(f"{SNS_BASE}/atividade-sindrome-gripal-csh/exports/json", timeout=90).json()
        for item in raw_csh:
            dt = str(item.get("periodo", ""))[:10]
            val = item.get("valor")
            if not dt or val is None:
                continue
            reg = _normalize_sns_region(item.get("ars", ""))
            ind = str(item.get("indicador", "")).lower()
            v = float(val)
            if "respirat" in ind:
                ed_resp_map[(reg, dt)] = round(v, 3)
            elif ("episódios de urgência" in ind or "episodios de urgencia" in ind) and (
                "verde" not in ind and "azul" not in ind and "respirat" not in ind
            ):
                ed_ep_map[(reg, dt)] = round(v, 1)
            elif "tempo médio de espera" in ind or "tempo medio de espera" in ind:
                ed_wait_map[(reg, dt)] = round(v, 1)
    except Exception as exc:
        logger.warning("Full CSH Hospital ED fetch skipped: %s", exc)

    # Compute 7-day rolling CSP ILI strictly on observed CSP dates (never zero-dilute CSH-only trailing dates)
    csp_ili_map: Dict[tuple, tuple] = {}
    for reg, grp in df_all.groupby("region"):
        g = grp.sort_values("date").reset_index(drop=True)
        rt = g["csp_total"].rolling(7, min_periods=1).sum()
        rf = g["csp_flu"].rolling(7, min_periods=1).sum()
        rate_1k = np.where(rt > 0, (rf / rt) * 1000.0, 0.0)
        ili = np.round(np.clip(rate_1k * 15.0, 0.0, 220.0), 1)
        for row, ili_v in zip(g.itertuples(), ili):
            csp_ili_map[(reg, row.date)] = (float(row.csp_total), float(row.csp_flu), float(ili_v))

    # Outer union of (region, date) across both CSP Primary Care and 24/7 Hospital ED (CSH)
    all_keys = sorted(set(csp_ili_map.keys()) | set(ed_resp_map.keys()) | set(ed_ep_map.keys()) | set(ed_wait_map.keys()))
    flu_rows = []
    for k in all_keys:
        reg, dt_str = k
        csp_vals = csp_ili_map.get(k)
        flu_rows.append(
            (
                reg,
                dt_str,
                csp_vals[0] if csp_vals is not None else None,
                csp_vals[1] if csp_vals is not None else None,
                csp_vals[2] if csp_vals is not None else None,
                ed_resp_map.get(k),
                ed_ep_map.get(k),
                ed_wait_map.get(k),
            )
        )

    conn.executemany(
        """
        INSERT OR REPLACE INTO sns_flu_regional_daily(
            region, date, csp_total, csp_flu, ili_equiv_index, ed_resp_pct, ed_episodes, ed_wait_min
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        flu_rows,
    )
    conn.commit()
    set_meta(conn, "sns_last_sync", utc_now_iso())
    logger.info(
        "Synced SNS national: %d regional rows (%d ED resp, %d ED wait).",
        len(flu_rows),
        len(ed_resp_map),
        len(ed_wait_map),
    )
    return {
        "status": "ok",
        "flu_rows": len(flu_rows),
        "ed_resp_rows": len(ed_resp_map),
        "ed_wait_rows": len(ed_wait_map),
    }
