"""Connector to DGS eVM / SICO real-time mortality surveillance (https://evm.min-saude.pt).

Extracts real daily mortality (2017 - today) across all 41 ULS/SRS, 20 Districts/RA,
national elderly cohorts (65-74, 75-84, 85+), and weekly mortality for all 308 municipalities.
"""

import json
import logging
import re
import sqlite3
from typing import Any, Dict, List, Tuple

import requests

from artic_pt.config import ULS_TO_EVM_ACES
from artic_pt.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

EVM_BASE = "https://evm.min-saude.pt"

PT_MON_ABBR = {
    "jan": 1,
    "fev": 2,
    "mar": 3,
    "abr": 4,
    "mai": 5,
    "jun": 6,
    "jul": 7,
    "ago": 8,
    "set": 9,
    "out": 10,
    "nov": 11,
    "dez": 12,
}

ACORES_ISLANDS = {
    "Ilha de São Miguel",
    "Ilha Terceira",
    "Ilha do Faial",
    "Ilha do Pico",
    "Ilha de São Jorge",
    "Ilha da Graciosa",
    "Ilha de Santa Maria",
    "Ilha das Flores",
    "Ilha do Corvo",
}
MADEIRA_ISLANDS = {"Ilha da Madeira", "Ilha de Porto Santo"}


def _parse_mmdd(mmdd: str, year: int) -> str:
    """Convert eVM 'Dez-19' + year into 'YYYY-MM-DD'."""
    parts = str(mmdd).strip().split("-")
    if len(parts) != 2:
        return ""
    m = PT_MON_ABBR.get(parts[0].lower()[:3])
    if not m:
        return ""
    try:
        d = int(parts[1])
    except ValueError:
        return ""
    return f"{year:04d}-{m:02d}-{d:02d}"


def _extract_evm_year_blocks(endpoint: str) -> List[Tuple[int, List[Any]]]:
    """Fetch an eVM /table endpoint and pair its year tabs with embedded JSON data blocks."""
    r = requests.get(EVM_BASE + endpoint, timeout=45)
    r.raise_for_status()
    r.encoding = "utf-8"
    years = [int(y) for y in re.findall(r'<a[^>]*data-toggle="tab"[^>]*>\s*(20\d{2})\s*</a>', r.text)]
    blocks = re.findall(r'<script type="application/json"[^>]*>(.*?)</script>', r.text, re.S)
    parsed = [json.loads(b)["x"]["data"] for b in blocks]
    if len(years) != len(parsed):
        # Fallback: align from 2014 onward
        years = [2014 + i for i in range(len(parsed))]
    return list(zip(years, parsed))


def sync_evm_sico(conn: sqlite3.Connection, start_year: int = 2014) -> Dict[str, Any]:
    """Sync real daily SICO mortality for all 41 ULS/SRS, 20 Districts/RA, age groups, and 308 municipalities."""
    # Reverse lookup ACeS -> list of (uls_name, weight)
    aces_to_uls: Dict[str, List[Tuple[str, float]]] = {}
    for uls_nm, pairs in ULS_TO_EVM_ACES.items():
        for aces_nm, w in pairs:
            aces_to_uls.setdefault(aces_nm, []).append((uls_nm, w))

    # 1. Daily ACeS -> 41 ULS/SRS
    uls_blocks = _extract_evm_year_blocks("/table?t=ACES&s=0")
    uls_rows = []
    for yr, data in uls_blocks:
        if yr < start_year or len(data) < 3:
            continue
        acc: Dict[Tuple[str, str], float] = {}
        for mmdd, aces_nm, val in zip(data[0], data[1], data[2]):
            if val is None:
                continue
            targets = aces_to_uls.get(str(aces_nm))
            if not targets:
                continue
            iso = _parse_mmdd(mmdd, yr)
            if not iso:
                continue
            v = float(val)
            for uls_nm, w in targets:
                key = (uls_nm, iso)
                acc[key] = acc.get(key, 0.0) + v * w
        for (uls_nm, iso), tot in acc.items():
            uls_rows.append((uls_nm, iso, round(tot, 2)))

    conn.executemany(
        "INSERT OR REPLACE INTO sico_uls_daily(uls, date, deaths) VALUES (?, ?, ?)",
        uls_rows,
    )

    # 2. Daily Districts -> 20 Districts/RA (18 Mainland + Acores + Madeira)
    dist_blocks = _extract_evm_year_blocks("/table?t=distrito&s=0")
    dist_rows = []
    for yr, data in dist_blocks:
        if yr < start_year or len(data) < 3:
            continue
        acc_d: Dict[Tuple[str, str], float] = {}
        for mmdd, d_nm, val in zip(data[0], data[1], data[2]):
            if val is None:
                continue
            d_str = str(d_nm)
            if d_str in ("Desconhecido", "Estrangeiro"):
                continue
            if d_str in ACORES_ISLANDS:
                d_key = "Açores"
            elif d_str in MADEIRA_ISLANDS:
                d_key = "Madeira"
            else:
                d_key = d_str
            iso = _parse_mmdd(mmdd, yr)
            if not iso:
                continue
            acc_d[(d_key, iso)] = acc_d.get((d_key, iso), 0.0) + float(val)
        for (d_key, iso), tot in acc_d.items():
            dist_rows.append((d_key, iso, round(tot, 1)))

    conn.executemany(
        "INSERT OR REPLACE INTO sico_district_daily(district, date, deaths) VALUES (?, ?, ?)",
        dist_rows,
    )

    # 3. Daily National Age Cohorts (65-74, 75-84, 85+)
    age_blocks = _extract_evm_year_blocks("/table?t=idades&s=0")
    age_rows = []
    for yr, data in age_blocks:
        if yr < start_year or len(data) < 12:
            continue
        n_rows = len(data[0])
        for i in range(n_rows):
            iso = _parse_mmdd(data[0][i], yr)
            if not iso:
                continue
            vals = [float(data[c][i]) if data[c][i] is not None else 0.0 for c in range(1, len(data))]
            # Columns: <1, 1-4, 5-14, 15-24, 25-34, 35-44, 45-54, 55-64, 65-74 [idx 8], 75-84 [idx 9], >=85 [idx 10], desc [11]
            tot = sum(vals)
            if tot == 0 and data[9][i] is None:
                continue
            d65_74 = vals[8] if len(vals) > 8 else 0.0
            d75_84 = vals[9] if len(vals) > 9 else 0.0
            d85p = vals[10] if len(vals) > 10 else 0.0
            age_rows.append((iso, tot, d65_74, d75_84, d85p, d65_74 + d75_84 + d85p))

    conn.executemany(
        """
        INSERT OR REPLACE INTO sico_national_age_daily(
            date, deaths_total, deaths_65_74, deaths_75_84, deaths_85p, deaths_65p
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        age_rows,
    )

    # 4. Weekly Municipal Mortality (308 Municipalities, 2022 - 2026)
    mun_blocks = _extract_evm_year_blocks("/table?t=concelho&s=0")
    mun_rows = []
    for yr, data in mun_blocks:
        if yr < 2022 or len(data) < 2:
            continue
        m_names = data[0]
        n_weeks = len(data) - 1
        for w_idx in range(1, n_weeks + 1):
            yw = f"{yr}-W{w_idx:02d}"
            col_vals = data[w_idx]
            for m_nm, v in zip(m_names, col_vals):
                if v is None:
                    continue
                ms = str(m_nm).strip()
                if ms in ("Desconhecido", "Estrangeiro", "Total"):
                    continue
                mun_rows.append((ms, yw, float(v)))

    conn.executemany(
        "INSERT OR REPLACE INTO sico_municipality_weekly(municipality, year_week, deaths) VALUES (?, ?, ?)",
        mun_rows,
    )

    # 5. Daily National Natural vs External Causes (2014 - 2026)
    cause_rows = []
    try:
        c_blocks = _extract_evm_year_blocks("/table?t=causas&s=0")
        for yr, data in c_blocks:
            if yr < start_year or len(data) < 4:
                continue
            for mmdd, d_nat, d_ext, d_inv in zip(data[0], data[1], data[2], data[3]):
                iso = _parse_mmdd(mmdd, yr)
                if not iso or d_nat is None:
                    continue
                vn = float(d_nat or 0.0)
                ve = float(d_ext or 0.0)
                vi = float(d_inv or 0.0)
                tot = vn + ve + vi
                share = round(vn / tot, 4) if tot > 0 else None
                cause_rows.append((iso, vn, ve, vi, share))
        if cause_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO sico_national_causes_daily(
                    date, deaths_natural, deaths_external, deaths_investigation, natural_share
                ) VALUES (?, ?, ?, ?, ?)
                """,
                cause_rows,
            )
    except Exception as exc:
        logger.warning("eVM causas sync skipped: %s", exc)

    # 6. Daily National Place of Death (Hospital vs Home vs Other/ERPI, 2014 - 2026)
    place_rows = []
    try:
        p_blocks = _extract_evm_year_blocks("/table?t=local&s=0")
        for yr, data in p_blocks:
            if yr < start_year or len(data) < 5:
                continue
            for mmdd, d_unk, d_hosp, d_home, d_erpi in zip(data[0], data[1], data[2], data[3], data[4]):
                iso = _parse_mmdd(mmdd, yr)
                if not iso or (d_hosp is None and d_home is None):
                    continue
                vu = float(d_unk or 0.0)
                vh = float(d_hosp or 0.0)
                vhome = float(d_home or 0.0)
                verpi = float(d_erpi or 0.0)
                tot = vu + vh + vhome + verpi
                v_share = round((vhome + verpi) / tot, 4) if tot > 0 else None
                place_rows.append((iso, vh, vhome, verpi, v_share))
        if place_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO sico_national_place_daily(
                    date, deaths_hospital, deaths_home, deaths_other_erpi, vulnerable_place_share
                ) VALUES (?, ?, ?, ?, ?)
                """,
                place_rows,
            )
    except Exception as exc:
        logger.warning("eVM local/place sync skipped: %s", exc)

    conn.commit()
    set_meta(conn, "evm_sico_last_sync", utc_now_iso())
    logger.info(
        "Synced eVM/SICO: %d ULS daily rows, %d District daily rows, %d age rows, %d weekly mun rows, %d cause rows, %d place rows.",
        len(uls_rows),
        len(dist_rows),
        len(age_rows),
        len(mun_rows),
        len(cause_rows),
        len(place_rows),
    )
    return {
        "status": "ok",
        "uls_daily_rows": len(uls_rows),
        "district_daily_rows": len(dist_rows),
        "age_daily_rows": len(age_rows),
        "municipality_weekly_rows": len(mun_rows),
        "cause_daily_rows": len(cause_rows),
        "place_daily_rows": len(place_rows),
    }
