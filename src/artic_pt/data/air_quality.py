"""Open-Meteo / CAMS European Air Quality connector (PM2.5, PM10, NO2, O3 across 9 national airshed anchors)."""

import logging
import sqlite3
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from artic_pt.config import SYNOPTIC_ANCHORS
from artic_pt.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

LISBON_TZ = ZoneInfo("Europe/Lisbon")
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

AIRSHED_ANCHORS: List[str] = [
    "Porto_Costa",
    "Braganca",
    "Guarda",
    "Coimbra",
    "Lisboa",
    "Evora",
    "Faro",
    "Funchal_Madeira",
    "Ponta_Delgada_Acores",
]


def _fetch_aq_chunk(start_date: str, end_date: str, today_str: str) -> List[tuple]:
    lats = ",".join(f"{SYNOPTIC_ANCHORS[a][0]:.4f}" for a in AIRSHED_ANCHORS)
    lons = ",".join(f"{SYNOPTIC_ANCHORS[a][1]:.4f}" for a in AIRSHED_ANCHORS)
    url = (
        f"{AQ_URL}?latitude={lats}&longitude={lons}"
        f"&hourly=pm2_5,pm10,nitrogen_dioxide,ozone"
        f"&start_date={start_date}&end_date={end_date}&timezone=Europe%2FLisbon"
    )
    payload = None
    for attempt in range(4):
        resp = requests.get(url, timeout=60)
        if resp.status_code == 429:
            wait_s = [6, 15, 30, 60][attempt]
            logger.warning("Open-Meteo AQ 429 throttle; sleeping %ds...", wait_s)
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        payload = resp.json()
        break
    if payload is None:
        resp.raise_for_status()
    if isinstance(payload, dict):
        payload = [payload]

    rows = []
    for anchor, loc in zip(AIRSHED_ANCHORS, payload):
        hr = loc.get("hourly", {})
        times = hr.get("time", [])
        if not times:
            continue
        df = pd.DataFrame(
            {
                "date": [t[:10] for t in times],
                "pm25": pd.to_numeric(hr.get("pm2_5", []), errors="coerce"),
                "pm10": pd.to_numeric(hr.get("pm10", []), errors="coerce"),
                "no2": pd.to_numeric(hr.get("nitrogen_dioxide", []), errors="coerce"),
                "o3": pd.to_numeric(hr.get("ozone", []), errors="coerce"),
            }
        )
        agg = df.groupby("date", as_index=False).agg(
            pm25_mean=("pm25", "mean"),
            pm25_max=("pm25", "max"),
            pm10_mean=("pm10", "mean"),
            no2_mean=("no2", "mean"),
            o3_max=("o3", "max"),
        )
        for r in agg.itertuples(index=False):
            if pd.isna(r.pm25_mean) and pd.isna(r.pm10_mean):
                continue
            rows.append(
                (
                    anchor,
                    r.date,
                    None if pd.isna(r.pm25_mean) else round(float(r.pm25_mean), 2),
                    None if pd.isna(r.pm25_max) else round(float(r.pm25_max), 2),
                    None if pd.isna(r.pm10_mean) else round(float(r.pm10_mean), 2),
                    None if pd.isna(r.no2_mean) else round(float(r.no2_mean), 2),
                    None if pd.isna(r.o3_max) else round(float(r.o3_max), 2),
                    1 if r.date > today_str else 0,
                )
            )
    return rows


def sync_air_quality(conn: sqlite3.Connection, force_full: bool = False) -> Dict[str, Any]:
    """Sync CAMS European Air Quality (2014-10-01 .. Today + 5d forecast) across 9 airshed anchors."""
    today_dt = datetime.now(LISBON_TZ)
    today_str = today_dt.strftime("%Y-%m-%d")
    fc_end = (today_dt + timedelta(days=5)).strftime("%Y-%m-%d")

    existing = conn.execute("SELECT COUNT(*) AS n, MIN(date) AS dmin, MAX(date) AS dmax FROM air_quality_daily").fetchone()
    n_exist = int(existing["n"] or 0) if existing else 0

    chunks = [
        ("2014-10-01", "2017-12-31"),
        ("2018-01-01", "2020-12-31"),
        ("2021-01-01", "2023-12-31"),
        ("2024-01-01", fc_end),
    ]

    total_upserted = 0
    if force_full or n_exist < 30000:
        for i, (s_dt, e_dt) in enumerate(chunks):
            rows = _fetch_aq_chunk(s_dt, e_dt, today_str)
            if rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO air_quality_daily
                    (anchor, date, pm25_mean, pm25_max, pm10_mean, no2_mean, o3_max, is_forecast)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()
                total_upserted += len(rows)
            if i < len(chunks) - 1:
                time.sleep(2.5)
    else:
        # Incremental 10-day rolling refresh + 5-day forecast
        inc_start = (today_dt - timedelta(days=10)).strftime("%Y-%m-%d")
        rows = _fetch_aq_chunk(inc_start, fc_end, today_str)
        if rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO air_quality_daily
                (anchor, date, pm25_mean, pm25_max, pm10_mean, no2_mean, o3_max, is_forecast)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            total_upserted += len(rows)

    set_meta(conn, "air_quality_last_sync", utc_now_iso())
    logger.info("Synced CAMS/Open-Meteo Air Quality: %d rows upserted.", total_upserted)
    return {"status": "ok", "upserted_rows": total_upserted, "today_date": today_str}
