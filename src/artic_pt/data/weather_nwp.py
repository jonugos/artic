"""National synoptic meteorology connector (Open-Meteo Archive 2016-2026 + 14-day Forecast across 22 anchors)."""

import logging
import sqlite3
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import numpy as np
import requests

from artic_pt.config import SYNOPTIC_ANCHORS
from artic_pt.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

LISBON_TZ = ZoneInfo("Europe/Lisbon")
ARCHIVE_START = "2013-10-01"
DAILY_VARS = [
    "temperature_2m_min",
    "temperature_2m_max",
    "apparent_temperature_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "relative_humidity_2m_max",
]


def get_today_lisbon_str() -> str:
    return datetime.now(LISBON_TZ).strftime("%Y-%m-%d")


def _clean_vals(vals: List[Any]) -> List[float]:
    if not any(v is None for v in vals):
        return [round(float(v), 2) for v in vals]
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=float)
    ok = np.where(~np.isnan(arr))[0]
    if len(ok) > 0:
        arr = np.interp(np.arange(len(arr)), ok, arr[ok])
    else:
        arr = np.zeros(len(arr), dtype=float)
    return [round(float(x), 2) for x in arr]


def _fetch_batched(base_url: str, names: List[str], extra_params: str, chunk_size: int = 11) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    vstr = ",".join(DAILY_VARS)
    for start in range(0, len(names), chunk_size):
        chunk = names[start : start + chunk_size]
        lats = ",".join(f"{SYNOPTIC_ANCHORS[n][0]:.4f}" for n in chunk)
        lons = ",".join(f"{SYNOPTIC_ANCHORS[n][1]:.4f}" for n in chunk)
        url = f"{base_url}?latitude={lats}&longitude={lons}&daily={vstr}&{extra_params}&timezone=Europe%2FLisbon"
        payload = None
        for attempt in range(4):
            resp = requests.get(url, timeout=45)
            if resp.status_code == 429:
                wait_s = 5 * (attempt + 1)
                logger.warning("Open-Meteo 429 throttle; sleeping %ds (attempt %d/4)...", wait_s, attempt + 1)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        if payload is None:
            resp.raise_for_status()
        if isinstance(payload, dict):
            payload = [payload]
        out.extend(payload)
        if start + chunk_size < len(names):
            time.sleep(2.2)
    return out


def _upsert_payloads(
    conn: sqlite3.Connection, names: List[str], payloads: List[Dict[str, Any]], today_str: str
) -> int:
    rows = []
    for name, loc in zip(names, payloads):
        daily = loc.get("daily", {})
        dates = daily.get("time", [])
        if not dates:
            continue
        elev = float(loc.get("elevation", 0.0))
        cleaned = {v: _clean_vals(daily[v]) for v in DAILY_VARS}
        for i, dt in enumerate(dates):
            rows.append(
                (
                    name,
                    dt,
                    elev,
                    cleaned["temperature_2m_min"][i],
                    cleaned["temperature_2m_max"][i],
                    cleaned["apparent_temperature_min"][i],
                    cleaned["precipitation_sum"][i],
                    cleaned["wind_speed_10m_max"][i],
                    cleaned["relative_humidity_2m_max"][i],
                    1 if dt > today_str else 0,
                )
            )
    conn.executemany(
        """
        INSERT OR REPLACE INTO synoptic_weather_daily(
            anchor, date, grid_elev_m, tmin_c, tmax_c, tapp_min_c,
            precip_mm, wind_max_kmh, rh_max_pct, is_forecast
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def sync_national_weather(conn: sqlite3.Connection, force_full: bool = False) -> Dict[str, Any]:
    """Sync 2016-10-01 .. (Today + 14d) daily weather across all 22 national synoptic anchors."""
    today_str = get_today_lisbon_str()
    today_dt = datetime.strptime(today_str, "%Y-%m-%d")
    arch_end = (today_dt - timedelta(days=7)).strftime("%Y-%m-%d")
    names = list(SYNOPTIC_ANCHORS.keys())

    st_counts = {
        r["anchor"]: r["n"]
        for r in conn.execute("SELECT anchor, COUNT(*) AS n FROM synoptic_weather_daily GROUP BY anchor").fetchall()
    }
    min_row = conn.execute("SELECT MIN(date) AS dmin, COUNT(DISTINCT anchor) AS na FROM synoptic_weather_daily").fetchone()
    dmin = min_row["dmin"] if min_row else None
    n_anchors = int(min_row["na"] or 0) if min_row else 0

    arch_rows = 0
    if not force_full and n_anchors == len(names) and dmin and dmin > "2013-10-15":
        early_end = (datetime.strptime(dmin, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        logger.info("Backfilling pre-2016 Open-Meteo archive (%s to %s) for %d anchors...", ARCHIVE_START, early_end, len(names))
        early_payloads = _fetch_batched(
            "https://archive-api.open-meteo.com/v1/archive",
            names,
            f"start_date={ARCHIVE_START}&end_date={early_end}",
            chunk_size=11,
        )
        arch_rows += _upsert_payloads(conn, names, early_payloads, today_str)
    else:
        missing = names if force_full else [n for n in names if st_counts.get(n, 0) < 4200]
        if missing:
            logger.info("Fetching national Open-Meteo archive (%s to %s) for %d anchors...", ARCHIVE_START, arch_end, len(missing))
            arch_payloads = _fetch_batched(
                "https://archive-api.open-meteo.com/v1/archive",
                missing,
                f"start_date={ARCHIVE_START}&end_date={arch_end}",
                chunk_size=11,
            )
            arch_rows += _upsert_payloads(conn, missing, arch_payloads, today_str)

    # Always fetch incremental recent 14 days + 14-day forecast (1 single request!)
    fc_payloads = _fetch_batched(
        "https://api.open-meteo.com/v1/forecast",
        names,
        "past_days=14&forecast_days=15",
        chunk_size=22,
    )
    fc_rows = _upsert_payloads(conn, names, fc_payloads, today_str)
    set_meta(conn, "weather_last_sync", utc_now_iso())
    logger.info("Synced national weather: %d archive rows, %d forecast rows.", arch_rows, fc_rows)
    return {"status": "ok", "today_date": today_str, "archive_rows": arch_rows, "forecast_rows": fc_rows}
