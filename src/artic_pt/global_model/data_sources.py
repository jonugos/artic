"""Zero-key, rate-limit-free open data connectors for Global (World Mortality) and Pan-European (Eurostat NUTS-2/3) ARTIC tiers.

Forecast-time meteorological inputs use Meteostat Bulk WMO CDN (daily physical stations, zero 429 rate limits)
plus live Open-Meteo +14d operational NWP forecasts. Mortality archives (World Mortality Dataset, Eurostat)
are used strictly for historical calibration and blind retrospective validation.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import io
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from shapely.geometry import shape

from artic_pt.config import DATA_CACHE_DIR, DATA_GEO_DIR

logger = logging.getLogger(__name__)

GLOBAL_CACHE_DIR = DATA_CACHE_DIR / "global"
METEOSTAT_DAILY_DIR = GLOBAL_CACHE_DIR / "meteostat_daily"

WORLD_MORTALITY_URL = "https://raw.githubusercontent.com/akarlinsky/world_mortality/main/world_mortality.csv"
EUROSTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
GISCO_CNTR_URL = "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson/CNTR_RG_60M_2020_4326.geojson"
GISCO_NUTS2_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2021_4326_LEVL_2.geojson"
GISCO_NUTS3_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_60M_2021_4326_LEVL_3.geojson"
METEOSTAT_STATIONS_URL = "https://bulk.meteostat.net/v2/stations/lite.json.gz"
METEOSTAT_DAILY_URL = "https://bulk.meteostat.net/v2/daily/{sid}.csv.gz"
WORLDBANK_BASE = "https://api.worldbank.org/v2/country/all/indicator"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _ensure_dirs() -> None:
    GLOBAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    METEOSTAT_DAILY_DIR.mkdir(parents=True, exist_ok=True)
    DATA_GEO_DIR.mkdir(parents=True, exist_ok=True)


def _haversine_km_vec(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _largest_poly_centroid(geom_dict: Dict[str, Any], europe_mainland_only: bool = False) -> Tuple[float, float]:
    """Return (lat, lon) centroid of the largest polygon (avoiding overseas territories pulling centroids into oceans)."""
    g = shape(geom_dict)
    if g.geom_type == "MultiPolygon":
        polys = list(g.geoms)
        if europe_mainland_only:
            eu_polys = [
                p for p in polys
                if (-26.0 <= p.centroid.x <= 46.0) and (34.0 <= p.centroid.y <= 72.0)
            ]
            if eu_polys:
                polys = eu_polys
        best = max(polys, key=lambda p: p.area)
        c = best.representative_point()
        return float(c.y), float(c.x)
    c = g.representative_point()
    return float(c.y), float(c.x)


def fetch_gisco_boundaries(force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache GISCO public-domain GeoJSONs for World Countries, Europe NUTS-2, and Europe NUTS-3."""
    _ensure_dirs()
    targets = {
        "world": (GISCO_CNTR_URL, DATA_GEO_DIR / "world_countries.geojson"),
        "nuts2": (GISCO_NUTS2_URL, DATA_GEO_DIR / "europe_nuts2.geojson"),
        "nuts3": (GISCO_NUTS3_URL, DATA_GEO_DIR / "europe_nuts3.geojson"),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for key, (url, path) in targets.items():
        if force or not path.exists():
            logger.info("Fetching GISCO boundary %s...", key)
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            path.write_bytes(r.content)
        out[key] = json.loads(path.read_text(encoding="utf-8"))
    return out


def extract_geo_centroids(gisco: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Extract clean (lat, lon, name, country) metadata dictionaries for World, NUTS-2, and NUTS-3."""
    world_meta: Dict[str, Dict[str, Any]] = {}
    for feat in gisco["world"].get("features", []):
        props = feat.get("properties", {})
        iso3 = str(props.get("ISO3_CODE") or "").strip().upper()
        iso2 = str(props.get("CNTR_ID") or "").strip().upper()
        if not iso3:
            continue
        lat, lon = _largest_poly_centroid(feat["geometry"], europe_mainland_only=False)
        world_meta[iso3] = {
            "id": iso3,
            "iso2": iso2,
            "name": str(props.get("NAME_ENGL") or iso3),
            "lat": round(lat, 3),
            "lon": round(lon, 3),
        }

    nuts2_meta: Dict[str, Dict[str, Any]] = {}
    for feat in gisco["nuts2"].get("features", []):
        props = feat.get("properties", {})
        nid = str(props.get("NUTS_ID") or "").strip().upper()
        if len(nid) != 4:
            continue
        lat, lon = _largest_poly_centroid(feat["geometry"], europe_mainland_only=True)
        nuts2_meta[nid] = {
            "id": nid,
            "country_iso2": str(props.get("CNTR_CODE") or nid[:2]).upper(),
            "name": str(props.get("NAME_LATN") or props.get("NUTS_NAME") or nid),
            "lat": round(lat, 3),
            "lon": round(lon, 3),
        }

    nuts3_meta: Dict[str, Dict[str, Any]] = {}
    for feat in gisco["nuts3"].get("features", []):
        props = feat.get("properties", {})
        nid = str(props.get("NUTS_ID") or "").strip().upper()
        if len(nid) != 5:
            continue
        lat, lon = _largest_poly_centroid(feat["geometry"], europe_mainland_only=True)
        nuts3_meta[nid] = {
            "id": nid,
            "country_iso2": str(props.get("CNTR_CODE") or nid[:2]).upper(),
            "name": str(props.get("NAME_LATN") or props.get("NUTS_NAME") or nid),
            "lat": round(lat, 3),
            "lon": round(lon, 3),
        }
    return {"world": world_meta, "nuts2": nuts2_meta, "nuts3": nuts3_meta}


def fetch_world_mortality(force: bool = False) -> pd.DataFrame:
    """Fetch and cache the open World Mortality Dataset (~128 countries, weekly & monthly)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "world_mortality.csv"
    if force or not path.exists():
        logger.info("Fetching World Mortality Dataset...")
        r = requests.get(WORLD_MORTALITY_URL, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
    df = pd.read_csv(path)
    df["deaths"] = pd.to_numeric(df["deaths"], errors="coerce")
    df = df.dropna(subset=["deaths", "iso3c", "year", "time"]).copy()
    df["year"] = df["year"].astype(int)
    df["time"] = df["time"].astype(int)
    return df


def _decode_eurostat_jsonstat(jd: Dict[str, Any]) -> pd.DataFrame:
    """Decode Eurostat JSON-stat v2 response into tidy (geo, time, deaths) DataFrame."""
    dims = jd["id"]
    sizes = jd["size"]
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    geo_dim = dims.index("geo")
    time_dim = dims.index("time")
    geo_inv = {int(v): str(k) for k, v in jd["dimension"]["geo"]["category"]["index"].items()}
    time_inv = {int(v): str(k) for k, v in jd["dimension"]["time"]["category"]["index"].items()}

    vals = jd.get("value", {})
    rows = []
    if isinstance(vals, dict):
        it = vals.items()
    else:
        it = ((i, v) for i, v in enumerate(vals) if v is not None)

    g_stride = strides[geo_dim]
    g_size = sizes[geo_dim]
    t_stride = strides[time_dim]
    t_size = sizes[time_dim]
    for k_raw, val in it:
        if val is None:
            continue
        idx = int(k_raw)
        g_idx = (idx // g_stride) % g_size
        t_idx = (idx // t_stride) % t_size
        rows.append((geo_inv[g_idx], time_inv[t_idx], float(val)))
    return pd.DataFrame(rows, columns=["geo", "time_str", "deaths"])


def fetch_eurostat_nuts2(force: bool = False) -> pd.DataFrame:
    """Fetch Eurostat weekly mortality for European NUTS-2 regions (2015-W01 .. latest)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_nuts2_weekly.parquet"
    if force or not path.exists():
        logger.info("Fetching Eurostat demo_r_mwk2_ts (NUTS-2 weekly mortality)...")
        url = f"{EUROSTAT_BASE}/demo_r_mwk2_ts?sex=T&sinceTimePeriod=2015-W01"
        r = requests.get(url, timeout=45)
        r.raise_for_status()
        df = _decode_eurostat_jsonstat(r.json())
        # Keep true 4-character NUTS-2 codes (exclude country aggregates and ZZ extra-regio)
        df = df[(df["geo"].str.len() == 4) & (~df["geo"].str.endswith("ZZ"))].copy()
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_eurostat_nuts3(force: bool = False) -> pd.DataFrame:
    """Fetch Eurostat weekly mortality for European NUTS-3 districts in 3 fast chunks (2015 - latest)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_nuts3_weekly.parquet"
    if force or not path.exists():
        chunks = [
            ("2015-W01", "2018-W52"),
            ("2019-W01", "2022-W52"),
            ("2023-W01", None),
        ]
        parts = []
        for s_wk, e_wk in chunks:
            url = f"{EUROSTAT_BASE}/demo_r_mwk3_t?sinceTimePeriod={s_wk}"
            if e_wk:
                url += f"&untilTimePeriod={e_wk}"
            logger.info("Fetching Eurostat demo_r_mwk3_t chunk %s..%s...", s_wk, e_wk or "latest")
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            df_c = _decode_eurostat_jsonstat(r.json())
            df_c = df_c[(df_c["geo"].str.len() == 5) & (~df_c["geo"].str.endswith("ZZZ"))].copy()
            parts.append(df_c)
        df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["geo", "time_str"])
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_worldbank_demography(force: bool = False) -> Dict[str, Dict[str, float]]:
    """Fetch World Bank % Population >= 65y (SP.POP.65UP.TO.ZS) and Total Population (SP.POP.TOTL)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "worldbank_demography.json"
    if force or not path.exists():
        demo: Dict[str, Dict[str, float]] = {}
        for ind, key in [("SP.POP.65UP.TO.ZS", "elderly_pct"), ("SP.POP.TOTL", "population")]:
            for yr in ("2023", "2022"):
                r = requests.get(f"{WORLDBANK_BASE}/{ind}?date={yr}&format=json&per_page=400", timeout=20)
                if r.status_code != 200:
                    continue
                payload = r.json()
                if not isinstance(payload, list) or len(payload) < 2:
                    continue
                for row in payload[1]:
                    iso3 = str(row.get("countryiso3code") or "").strip().upper()
                    val = row.get("value")
                    if iso3 and val is not None:
                        demo.setdefault(iso3, {})
                        if key not in demo[iso3]:
                            demo[iso3][key] = round(float(val), 2)
        path.write_text(json.dumps(demo, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_meteostat_station_catalog(force: bool = False) -> pd.DataFrame:
    """Fetch and cache the global Meteostat WMO station catalog (15,931 stations)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "meteostat_stations_active.parquet"
    if force or not path.exists():
        logger.info("Fetching Meteostat global WMO station catalog...")
        r = requests.get(METEOSTAT_STATIONS_URL, timeout=30)
        r.raise_for_status()
        raw = json.loads(gzip.decompress(r.content))
        rows = []
        for st in raw:
            inv = (st.get("inventory") or {}).get("daily") or {}
            d_start = str(inv.get("start") or "")
            d_end = str(inv.get("end") or "")
            loc = st.get("location") or {}
            lat = loc.get("latitude")
            lon = loc.get("longitude")
            if lat is None or lon is None or not d_start or not d_end:
                continue
            if d_start <= "2016-06-01" and d_end >= "2024-01-01":
                rows.append(
                    {
                        "id": str(st["id"]),
                        "country": str(st.get("country") or "").upper(),
                        "lat": float(lat),
                        "lon": float(lon),
                        "elev_m": float(loc.get("elevation") or 0.0),
                        "d_start": d_start,
                        "d_end": d_end,
                    }
                )
        df = pd.DataFrame(rows)
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def match_nearest_stations(
    lat: float,
    lon: float,
    stations_df: pd.DataFrame,
    country_iso2: Optional[str] = None,
    k: int = 1,
    max_km: float = 350.0,
) -> List[Tuple[str, float, float]]:
    """Return up to k nearest active WMO stations as (station_id, dist_km, elev_m)."""
    sub = stations_df
    if country_iso2:
        c_sub = stations_df[stations_df["country"] == country_iso2.upper()]
        if len(c_sub) >= k:
            sub = c_sub
    dists = _haversine_km_vec(lat, lon, sub["lat"].to_numpy(), sub["lon"].to_numpy())
    order = np.argsort(dists)
    picked = []
    for idx in order[: max(k * 2, 4)]:
        if dists[idx] <= max_km or not picked:
            row = sub.iloc[int(idx)]
            picked.append((str(row["id"]), float(dists[idx]), float(row["elev_m"])))
            if len(picked) >= k:
                break
    return picked


def _download_one_station(sid: str) -> Tuple[str, bool]:
    out_p = METEOSTAT_DAILY_DIR / f"{sid}.csv.gz"
    if out_p.exists() and out_p.stat().st_size > 80:
        return sid, True
    try:
        r = requests.get(METEOSTAT_DAILY_URL.format(sid=sid), timeout=20)
        if r.status_code == 200 and len(r.content) > 60:
            out_p.write_bytes(r.content)
            return sid, True
    except Exception:
        pass
    return sid, False


def sync_meteostat_daily_batch(station_ids: List[str], max_workers: int = 16) -> Dict[str, bool]:
    """Download unique Meteostat daily WMO station CSV.GZ files in parallel from Cloudflare CDN."""
    _ensure_dirs()
    unique_ids = sorted(set(station_ids))
    status: Dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_download_one_station, sid): sid for sid in unique_ids}
        for fut in as_completed(futs):
            sid, ok = fut.result()
            status[sid] = ok
    return status


def load_station_daily_weather(sid: str, start_date: str = "2014-01-01", end_date: str = "2026-12-31") -> Optional[pd.DataFrame]:
    """Parse cached Meteostat daily station file into clean daily (date, tavg, tmin, tmax, prcp, wspd) DataFrame."""
    p = METEOSTAT_DAILY_DIR / f"{sid}.csv.gz"
    if not p.exists():
        return None
    try:
        cols = ["date", "tavg", "tmin", "tmax", "prcp", "snow", "wdir", "wspd", "wpgt", "pres", "tsun"]
        df = pd.read_csv(p, compression="gzip", header=None, names=cols, usecols=["date", "tavg", "tmin", "tmax", "prcp", "wspd"])
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
        if len(df) < 1200:
            return None
        for c in ("tavg", "tmin", "tmax", "prcp", "wspd"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        # Impute tavg from (tmin+tmax)/2 and vice versa if partially missing
        df["tavg"] = df["tavg"].fillna(0.5 * (df["tmin"] + df["tmax"]))
        df["tmin"] = df["tmin"].fillna(df["tavg"] - 4.0)
        df["tmax"] = df["tmax"].fillna(df["tavg"] + 4.0)
        df["prcp"] = df["prcp"].fillna(0.0).clip(lower=0.0)
        df["wspd"] = df["wspd"].fillna(10.0).clip(lower=0.0)
        df = df.dropna(subset=["tavg"]).sort_values("date").drop_duplicates("date")
        if len(df) < 1200:
            return None
        return df.reset_index(drop=True)
    except Exception:
        return None


def fetch_live_openmeteo_forecast_batch(coords: List[Tuple[str, float, float]], chunk_size: int = 40) -> Dict[str, Dict[str, Any]]:
    """Fetch live +14d operational NWP forecasts from Open-Meteo Forecast API (graceful fallback if unavailable)."""
    out: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(coords), chunk_size):
        chunk = coords[i : i + chunk_size]
        lats = ",".join(f"{c[1]:.3f}" for c in chunk)
        lons = ",".join(f"{c[2]:.3f}" for c in chunk)
        try:
            r = requests.get(
                OPENMETEO_FORECAST_URL,
                params={
                    "latitude": lats,
                    "longitude": lons,
                    "daily": "temperature_2m_min,temperature_2m_max,temperature_2m_mean,precipitation_sum,wind_speed_10m_max",
                    "forecast_days": 14,
                    "timezone": "UTC",
                },
                timeout=20,
            )
            if r.status_code != 200:
                continue
            js = r.json()
            items = js if isinstance(js, list) else [js]
            for (rid, _, _), item in zip(chunk, items):
                daily = item.get("daily") or {}
                if daily.get("time"):
                    out[rid] = daily
        except Exception:
            continue
    return out
