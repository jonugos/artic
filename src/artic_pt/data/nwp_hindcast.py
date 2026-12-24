"""Archived operational NWP forecast hindcast connector (Open-Meteo Previous Runs API, leads D+1 to D+7)."""

import logging
import sqlite3
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

from artic_pt.config import SYNOPTIC_ANCHORS
from artic_pt.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LEADS = [1, 2, 3, 4, 5, 6, 7]

# Winter hindcast windows for ECMWF IFS 0.25 deg archived previous runs (including 20-day Nov warm-up)
WINTER_HINDCAST_WINDOWS: List[Tuple[str, str]] = [
    ("2024-11-10", "2025-03-31"),
    ("2025-11-10", "2026-03-31"),
    ("2026-11-10", "2026-12-21"),
]


def _fetch_window_chunk(
    names: List[str],
    start_date: str,
    end_date: str,
) -> List[Dict[str, Any]]:
    lats = ",".join(f"{SYNOPTIC_ANCHORS[n][0]:.4f}" for n in names)
    lons = ",".join(f"{SYNOPTIC_ANCHORS[n][1]:.4f}" for n in names)
    hourly_vars = [f"temperature_2m_previous_day{k}" for k in LEADS]
    url = (
        f"{PREVIOUS_RUNS_URL}?latitude={lats}&longitude={lons}"
        f"&models=ecmwf_ifs025&hourly={','.join(hourly_vars)}"
        f"&start_date={start_date}&end_date={end_date}&timezone=Europe%2FLisbon"
    )
    payload = None
    for attempt in range(5):
        try:
            resp = requests.get(url, timeout=90)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait_s = [5, 12, 25, 45, 60][attempt]
                logger.warning("Open-Meteo Previous Runs %d; sleeping %ds (attempt %d/5)...", resp.status_code, wait_s, attempt + 1)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except requests.exceptions.RequestException as exc:
            wait_s = [5, 12, 25, 45, 60][attempt]
            logger.warning("Open-Meteo Previous Runs network error (%s); sleeping %ds (attempt %d/5)...", exc, wait_s, attempt + 1)
            if attempt == 4:
                raise
            time.sleep(wait_s)
    if payload is None:
        raise RuntimeError(f"Failed fetching Open-Meteo Previous Runs for {names} {start_date}..{end_date}")
    if isinstance(payload, dict):
        payload = [payload]
    return payload


def _aggregate_hourly_to_daily(anchor: str, loc: Dict[str, Any]) -> List[Tuple[Any, ...]]:
    hourly = loc.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return []
    dates = [str(t)[:10] for t in times]
    rows: List[Tuple[Any, ...]] = []
    for k in LEADS:
        t_vals = hourly.get(f"temperature_2m_previous_day{k}")
        a_vals = hourly.get(f"apparent_temperature_previous_day{k}")
        if not t_vals:
            continue
        df = pd.DataFrame(
            {
                "date": dates,
                "t": pd.to_numeric(t_vals, errors="coerce"),
                "a": pd.to_numeric(a_vals, errors="coerce") if a_vals else np.nan,
            }
        )
        grp = df.groupby("date", sort=True)
        for d_str, g in grp:
            t_valid = g["t"].dropna()
            if len(t_valid) < 12:
                continue
            a_valid = g["a"].dropna()
            tmin = float(t_valid.min())
            tmax = float(t_valid.max())
            tmean = float(t_valid.mean())
            tapp_min = float(a_valid.min()) if len(a_valid) >= 12 else (tmin - 1.2)
            tapp_mean = float(a_valid.mean()) if len(a_valid) >= 12 else (tmean - 1.0)
            rows.append(
                (
                    anchor,
                    d_str,
                    int(k),
                    round(tmin, 2),
                    round(tmax, 2),
                    round(tmean, 2),
                    round(tapp_min, 2),
                    round(tapp_mean, 2),
                )
            )
    return rows


def sync_nwp_hindcasts(conn: sqlite3.Connection, force: bool = False) -> Dict[str, Any]:
    """Fetch and cache archived operational NWP forecasts (leads D+1..D+7) across all 22 anchors."""
    existing = int(conn.execute("SELECT COUNT(*) AS n FROM nwp_hindcast_daily").fetchone()["n"] or 0)
    if (not force) and existing >= 45000:
        logger.info("nwp_hindcast_daily already populated (%d rows); skipping remote fetch.", existing)
        return {"status": "cached", "rows": existing}

    names = list(SYNOPTIC_ANCHORS.keys())
    total_rows = 0
    chunk_size = 6
    for start_date, end_date in WINTER_HINDCAST_WINDOWS:
        n_days_win = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days + 1
        min_expected = int(0.80 * n_days_win * len(LEADS))
        missing_names = []
        for anc in names:
            cnt = int(
                conn.execute(
                    "SELECT COUNT(*) AS n FROM nwp_hindcast_daily WHERE anchor = ? AND date >= ? AND date <= ?",
                    (anc, start_date, end_date),
                ).fetchone()["n"]
                or 0
            )
            if force or cnt < min_expected:
                missing_names.append(anc)
        if not missing_names:
            logger.info("Window %s..%s already cached for all 22 anchors.", start_date, end_date)
            continue
        for i in range(0, len(missing_names), chunk_size):
            chunk = missing_names[i : i + chunk_size]
            payloads = _fetch_window_chunk(chunk, start_date, end_date)
            batch_rows: List[Tuple[Any, ...]] = []
            for anchor, loc in zip(chunk, payloads):
                batch_rows.extend(_aggregate_hourly_to_daily(anchor, loc))
            if batch_rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO nwp_hindcast_daily
                    (anchor, date, lead_days, tmin_c, tmax_c, tmean_c, tapp_min_c, tapp_mean_c)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch_rows,
                )
                conn.commit()
                total_rows += len(batch_rows)
            time.sleep(0.8)
        logger.info("Synced archived NWP hindcasts for %s to %s (new rows=%d).", start_date, end_date, total_rows)

    set_meta(conn, "nwp_hindcast_last_sync", utc_now_iso())
    final_cnt = int(conn.execute("SELECT COUNT(*) AS n FROM nwp_hindcast_daily").fetchone()["n"] or 0)
    return {"status": "ok", "inserted_rows": total_rows, "rows": final_cnt}
