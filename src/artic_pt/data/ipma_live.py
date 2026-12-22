"""Live connector to IPMA Open Data API (227 physical surface stations, official warnings, and 35 city forecasts)."""

import json
import logging
import sqlite3
from typing import Any, Dict, List

import numpy as np
import requests
from scipy.spatial import cKDTree

from artic_pt.config import DATA_GEO_DIR, IPMA_AREA_TO_DISTRICT
from artic_pt.data.db import set_meta, utc_now_iso
from artic_pt.geo.builder import LISBOA_ULS_ANCHORS, PORTO_ULS_ANCHORS

logger = logging.getLogger(__name__)

IPMA_BASE = "https://api.ipma.pt/open-data"
_SEVERITY_RANK = {"red": 3, "orange": 2, "yellow": 1, "green": 0}


def _resolve_shared_city_uls(m_name: str, default_uls: str, lon: float, lat: float) -> str:
    if m_name == "Lisboa":
        anchors = LISBOA_ULS_ANCHORS
    elif m_name == "Porto":
        anchors = PORTO_ULS_ANCHORS
    else:
        return default_uls
    best_u = default_uls
    best_d2 = float("inf")
    for u_nm, (alon, alat) in anchors.items():
        d2 = (lon - alon) ** 2 + (lat - alat) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_u = u_nm
    return best_u


def sync_ipma_live(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Fetch 227 IPMA hourly surface stations + 201 official district warnings and map each station to its ULS/Municipality."""
    meta = json.loads((DATA_GEO_DIR / "national_metadata.json").read_text(encoding="utf-8"))
    muns = meta["municipalities_308"]
    mun_tree = cKDTree(np.column_stack([[m["lon"] for m in muns], [m["lat"] for m in muns]]))

    # 1. Surface Stations Metadata + Last 24h Hourly Observations
    st_meta = requests.get(f"{IPMA_BASE}/observation/meteorology/stations/stations.json", timeout=20).json()
    st_obs = requests.get(f"{IPMA_BASE}/observation/meteorology/stations/observations.json", timeout=20).json()

    timestamps = sorted(st_obs.keys())
    latest_ts = timestamps[-1] if timestamps else ""

    station_rows = []
    for feat in st_meta:
        props = feat.get("properties", {})
        sid = props.get("idEstacao")
        name = str(props.get("localEstacao", ""))
        coords = feat.get("geometry", {}).get("coordinates", [None, None])
        if sid is None or coords[0] is None or coords[1] is None:
            continue
        lon, lat = float(coords[0]), float(coords[1])

        # Aggregate last 24h observations for this physical station
        temps, hums, winds, precs = [], [], [], []
        latest_temp = None
        for ts in timestamps:
            rec = st_obs.get(ts, {}).get(str(sid))
            if not isinstance(rec, dict):
                continue
            t = rec.get("temperatura")
            if t is not None and float(t) > -50.0:
                temps.append(float(t))
                latest_temp = float(t)
            h = rec.get("humidade")
            if h is not None and float(h) >= 0.0:
                hums.append(float(h))
            w = rec.get("intensidadeVentoKM")
            if w is not None and float(w) >= 0.0:
                winds.append(float(w))
            pr = rec.get("precAcumulada")
            if pr is not None and float(pr) >= 0.0:
                precs.append(float(pr))

        if not temps:
            continue

        _, nn_idx = mun_tree.query([lon, lat], k=1)
        m_info = muns[int(nn_idx)]
        station_uls = _resolve_shared_city_uls(m_info["name"], m_info["uls"], lon, lat)
        station_rows.append(
            (
                int(sid),
                name,
                round(lat, 5),
                round(lon, 5),
                m_info["name"],
                station_uls,
                m_info["district"],
                round(latest_temp, 1) if latest_temp is not None else round(temps[-1], 1),
                round(min(temps), 1),
                round(max(temps), 1),
                round(float(np.mean(hums)), 1) if hums else None,
                round(max(winds), 1) if winds else None,
                round(sum(precs), 1) if precs else 0.0,
                latest_ts,
            )
        )

    conn.execute("DELETE FROM ipma_stations_live")
    conn.executemany(
        """
        INSERT INTO ipma_stations_live(
            station_id, name, lat, lon, municipality, uls, district,
            latest_temp_c, min_temp_24h_c, max_temp_24h_c,
            humidity_pct, wind_kmh, precip_24h_mm, observed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        station_rows,
    )

    # 2. Official IPMA Meteorological Warnings across all districts/islands (filter expired & dedup by max severity)
    warns = requests.get(f"{IPMA_BASE}/forecast/warnings/warnings_www.json", timeout=20).json()
    now_iso_min = utc_now_iso()[:16]
    dedup_warns: Dict[tuple, Dict[str, Any]] = {}
    for w in warns:
        ac = str(w.get("idAreaAviso", ""))
        dist = IPMA_AREA_TO_DISTRICT.get(ac, ac)
        lvl = str(w.get("awarenessLevelID", "green")).lower()
        atype = str(w.get("awarenessTypeName", "")).strip()
        st_t = str(w.get("startTime", ""))
        en_t = str(w.get("endTime", ""))
        if en_t and en_t[:16] < now_iso_min:
            continue
        key = (dist, atype)
        rank = _SEVERITY_RANK.get(lvl, 0)
        if key not in dedup_warns or rank > dedup_warns[key]["rank"]:
            dedup_warns[key] = {
                "rank": rank,
                "row": (ac, dist, atype, lvl, st_t, en_t, str(w.get("text", ""))),
            }
        elif rank == dedup_warns[key]["rank"]:
            prev = dedup_warns[key]["row"]
            dedup_warns[key]["row"] = (
                prev[0],
                prev[1],
                prev[2],
                prev[3],
                min(prev[4], st_t) if prev[4] and st_t else (prev[4] or st_t),
                max(prev[5], en_t) if prev[5] and en_t else (prev[5] or en_t),
                prev[6] or str(w.get("text", "")),
            )
    warn_rows = [v["row"] for v in dedup_warns.values()]

    conn.execute("DELETE FROM ipma_warnings_live")
    conn.executemany(
        """
        INSERT INTO ipma_warnings_live(area_code, district, awareness_type, level, start_time, end_time, text)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        warn_rows,
    )
    conn.commit()
    set_meta(conn, "ipma_last_sync", utc_now_iso())
    n_active = sum(1 for r in warn_rows if r[3] in ("yellow", "orange", "red"))
    logger.info("Synced IPMA live: %d active physical stations, %d active warnings (%d total).", len(station_rows), n_active, len(warn_rows))
    return {"status": "ok", "n_stations": len(station_rows), "n_active_warnings": n_active, "latest_timestamp": latest_ts}
