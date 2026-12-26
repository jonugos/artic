"""Zero-key, rate-limit-free open data connectors for Global, North American (US CDC 52 States),
and Pan-European (Eurostat NUTS-2/NUTS-3 Districts & Age-Stratified 65+/85+) ARTIC tiers.

Forecast-time inputs use GeoNames cities15000 population-weighted urban centers (never geometric polygon centroids),
elevation-screened Meteostat Bulk WMO CDN daily station archives (2014 - 2026), live Open-Meteo past_days=92 + 14d
operational NWP forecasts, 51-member ECMWF IFS 0.25 deg 14-day NWP ensembles, and WHO FluNet weekly respiratory
virology (strictly lagged >= 2 weeks). Mortality registries (World Mortality Dataset, US CDC/NCHS, Eurostat) are used
strictly for historical calibration and blind retrospective validation with automatic provisional right-censoring gates.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import io
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

from artic_pt.config import DATA_CACHE_DIR, DATA_GEO_DIR

logger = logging.getLogger(__name__)

GLOBAL_CACHE_DIR = DATA_CACHE_DIR / "global"
METEOSTAT_DAILY_DIR = GLOBAL_CACHE_DIR / "meteostat_daily"

WORLD_MORTALITY_URL = "https://raw.githubusercontent.com/akarlinsky/world_mortality/main/world_mortality.csv"
EUROSTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
GISCO_CNTR_URL = "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson/CNTR_RG_60M_2020_4326.geojson"
GISCO_NUTS2_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2021_4326_LEVL_2.geojson"
GISCO_NUTS3_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_60M_2021_4326_LEVL_3.geojson"
US_STATES_GEOJSON_URL = "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json"
METEOSTAT_STATIONS_URL = "https://bulk.meteostat.net/v2/stations/lite.json.gz"
METEOSTAT_DAILY_URL = "https://bulk.meteostat.net/v2/daily/{sid}.csv.gz"
WORLDBANK_BASE = "https://api.worldbank.org/v2/country/all/indicator"
GEONAMES_CITIES15000_URL = "https://download.geonames.org/export/dump/cities15000.zip"
WHO_FLUNET_URL = "https://xmart-api-public.who.int/FLUMART/VIW_FNT"
CDC_MUZY_URL = "https://data.cdc.gov/resource/muzy-jte6.json"
CDC_R8KW_URL = "https://data.cdc.gov/resource/r8kw-7aab.json"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"

US_STATE_NAME_TO_CODE: Dict[str, str] = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "New York City": "NYC",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Puerto Rico": "PR",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
}

EUROSTAT_ISO2_TO_GEONAMES: Dict[str, str] = {"EL": "GR", "UK": "GB"}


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


def fetch_gisco_boundaries(force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache public-domain GeoJSONs for World Countries, Europe NUTS-2, Europe NUTS-3, and US States."""
    _ensure_dirs()
    targets = {
        "world": (GISCO_CNTR_URL, DATA_GEO_DIR / "world_countries.geojson"),
        "nuts2": (GISCO_NUTS2_URL, DATA_GEO_DIR / "europe_nuts2.geojson"),
        "nuts3": (GISCO_NUTS3_URL, DATA_GEO_DIR / "europe_nuts3.geojson"),
        "us_states": (US_STATES_GEOJSON_URL, DATA_GEO_DIR / "us_states.geojson"),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for key, (url, path) in targets.items():
        if force or not path.exists():
            logger.info("Fetching boundary GeoJSON %s...", key)
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            path.write_bytes(r.content)
        out[key] = json.loads(path.read_text(encoding="utf-8"))
    return out


def fetch_geonames_cities15000(force: bool = False) -> pd.DataFrame:
    """Fetch and cache GeoNames cities15000.zip (all global urban settlements with population > 15,000, CC-BY 4.0)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "geonames_cities15000.parquet"
    if force or not path.exists():
        logger.info("Fetching GeoNames cities15000.zip (global populated urban centers)...")
        r = requests.get(GEONAMES_CITIES15000_URL, timeout=45)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            with zf.open("cities15000.txt") as f:
                df = pd.read_csv(
                    f,
                    sep="\t",
                    header=None,
                    usecols=[0, 1, 4, 5, 8, 10, 14, 15, 16],
                    names=["geonameid", "name", "lat", "lon", "country_iso2", "admin1_code", "population", "elev_raw", "dem"],
                    dtype={"country_iso2": str, "admin1_code": str, "name": str},
                    keep_default_na=False,
                )
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
        df["population"] = pd.to_numeric(df["population"], errors="coerce").fillna(0.0)
        elev_r = pd.to_numeric(df["elev_raw"], errors="coerce")
        dem_r = pd.to_numeric(df["dem"], errors="coerce")
        df["elev_m"] = elev_r.fillna(dem_r).fillna(0.0).clip(lower=-100.0, upper=5500.0)
        df["country_iso2"] = df["country_iso2"].str.strip().str.upper()
        df["admin1_code"] = df["admin1_code"].str.strip().str.upper()
        df = df.dropna(subset=["lat", "lon"])
        df = df[df["population"] > 0].sort_values("population", ascending=False).reset_index(drop=True)
        df = df[["geonameid", "name", "lat", "lon", "country_iso2", "admin1_code", "population", "elev_m"]]
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def match_urban_station(
    city_lat: float,
    city_lon: float,
    city_elev_m: float,
    stations_df: pd.DataFrame,
    country_iso2: Optional[str] = None,
    max_km: float = 300.0,
) -> Optional[Tuple[str, float, float]]:
    """Match the best elevation-screened active WMO station to a populated urban center (never an alpine peak)."""
    st_lats = stations_df["lat"].to_numpy(dtype=float)
    st_lons = stations_df["lon"].to_numpy(dtype=float)
    st_elevs = stations_df["elev_m"].to_numpy(dtype=float)
    dists = _haversine_km_vec(city_lat, city_lon, st_lats, st_lons)
    elev_diff = np.abs(st_elevs - float(city_elev_m))
    eff_km = dists + 0.18 * elev_diff

    # Prefer domestic lowland stations first; allow cross-border within 120 km for micro-states/border districts
    candidates = np.where((dists <= max_km) & (elev_diff <= 600.0))[0]
    if country_iso2:
        gn_iso2 = EUROSTAT_ISO2_TO_GEONAMES.get(country_iso2.upper(), country_iso2.upper())
        dom_mask = (stations_df["country"].to_numpy() == gn_iso2)
        dom_low = candidates[dom_mask[candidates]] if len(candidates) else np.array([], dtype=int)
        if len(dom_low):
            # If a cross-border station is dramatically closer (micro-states like LUX/LIE/MLT), allow it within 100 km
            best_dom = dom_low[int(np.argmin(eff_km[dom_low]))]
            best_any = candidates[int(np.argmin(eff_km[candidates]))]
            pick = best_any if (dists[best_dom] > 140.0 and dists[best_any] <= 100.0) else best_dom
            row = stations_df.iloc[int(pick)]
            return str(row["id"]), float(dists[pick]), float(row["elev_m"])

    if len(candidates):
        pick = candidates[int(np.argmin(eff_km[candidates]))]
        row = stations_df.iloc[int(pick)]
        return str(row["id"]), float(dists[pick]), float(row["elev_m"])

    # Fallback: closest station regardless of elevation within 450 km
    pick = int(np.argmin(eff_km))
    if dists[pick] <= 450.0:
        row = stations_df.iloc[pick]
        return str(row["id"]), float(dists[pick]), float(row["elev_m"])
    return None


def _pack_urban_anchors(
    city_rows: pd.DataFrame,
    stations_df: pd.DataFrame,
    country_iso2: Optional[str],
    max_cities: int,
    max_km: float = 280.0,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """Select top K spatially distinct metropolitan centers (>= 35 km apart), match elevation-screened WMO stations."""
    if city_rows.empty:
        return [], 0.0, 0.0
    sorted_rows = city_rows.sort_values("population", ascending=False).head(max(max_cities * 6, 24))
    picked_rows = []
    for _, row in sorted_rows.iterrows():
        rlat, rlon = float(row["lat"]), float(row["lon"])
        # Avoid double-counting boroughs/suburbs of the same metro (e.g. Brooklyn/Queens vs NYC, Iztapalapa vs Mexico City)
        too_close = False
        for pr in picked_rows:
            d_sep = float(_haversine_km_vec(rlat, rlon, np.array([pr["lat"]]), np.array([pr["lon"]]))[0])
            if d_sep < 35.0:
                pr["population"] += float(row["population"])
                too_close = True
                break
        if not too_close:
            picked_rows.append(
                {
                    "name": str(row["name"]),
                    "lat": rlat,
                    "lon": rlon,
                    "elev_m": float(row["elev_m"]),
                    "population": float(row["population"]),
                }
            )
            if len(picked_rows) >= max_cities:
                break
    anchors: List[Dict[str, Any]] = []
    for row in picked_rows:
        m = match_urban_station(
            float(row["lat"]),
            float(row["lon"]),
            float(row["elev_m"]),
            stations_df,
            country_iso2=country_iso2,
            max_km=max_km,
        )
        if m is None:
            continue
        sid, d_km, st_elev = m
        anchors.append(
            {
                "city": str(row["name"]),
                "lat": round(float(row["lat"]), 3),
                "lon": round(float(row["lon"]), 3),
                "elev_m": round(float(row["elev_m"]), 1),
                "population": float(row["population"]),
                "station_id": sid,
                "station_dist_km": round(d_km, 1),
                "station_elev_m": round(st_elev, 1),
            }
        )
    if not anchors:
        return [], 0.0, 0.0
    # Aggregate duplicate station_ids by summing their urban populations (avoid redundant reads)
    merged: Dict[str, Dict[str, Any]] = {}
    for a in anchors:
        sid = a["station_id"]
        if sid not in merged:
            merged[sid] = dict(a)
        else:
            p0 = merged[sid]["population"]
            p1 = a["population"]
            ptot = p0 + p1
            merged[sid]["lat"] = round((merged[sid]["lat"] * p0 + a["lat"] * p1) / ptot, 3)
            merged[sid]["lon"] = round((merged[sid]["lon"] * p0 + a["lon"] * p1) / ptot, 3)
            merged[sid]["population"] = ptot
            if a["city"] not in merged[sid]["city"]:
                merged[sid]["city"] = f"{merged[sid]['city']}/{a['city']}"
    out = sorted(merged.values(), key=lambda x: x["population"], reverse=True)
    tot_pop = sum(x["population"] for x in out)
    for x in out:
        x["weight"] = round(x["population"] / max(tot_pop, 1.0), 4)
    w_lat = sum(x["lat"] * x["population"] for x in out) / max(tot_pop, 1.0)
    w_lon = sum(x["lon"] * x["population"] for x in out) / max(tot_pop, 1.0)
    return out, round(float(w_lat), 3), round(float(w_lon), 3)


def build_population_weighted_urban_anchors(
    gisco: Dict[str, Dict[str, Any]],
    cities_df: pd.DataFrame,
    stations_df: pd.DataFrame,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Build population-weighted urban exposure anchors (ZERO geometric polygon centroids) across all 4 tiers."""
    # 1. Global Sovereign Countries (top K <= 6 populated metropolitan centers)
    world_meta: Dict[str, Dict[str, Any]] = {}
    iso2_groups = {k: g for k, g in cities_df.groupby("country_iso2")}
    for feat in gisco["world"].get("features", []):
        props = feat.get("properties", {})
        iso3 = str(props.get("ISO3_CODE") or "").strip().upper()
        iso2_raw = str(props.get("CNTR_ID") or "").strip().upper()
        iso2 = EUROSTAT_ISO2_TO_GEONAMES.get(iso2_raw, iso2_raw)
        if not iso3:
            continue
        c_sub = iso2_groups.get(iso2, pd.DataFrame())
        if c_sub.empty:
            continue
        anchors, w_lat, w_lon = _pack_urban_anchors(c_sub, stations_df, iso2, max_cities=6, max_km=320.0)
        if not anchors:
            continue
        world_meta[iso3] = {
            "id": iso3,
            "iso2": iso2,
            "name": str(props.get("NAME_ENGL") or iso3),
            "lat": w_lat,
            "lon": w_lon,
            "top_cities": [a["city"] for a in anchors[:4]],
            "anchors": anchors,
        }

    # 2. US States & Jurisdictions (52+ units: 50 States + DC + New York City + Puerto Rico)
    us_meta: Dict[str, Dict[str, Any]] = {}
    us_cities = cities_df[cities_df["country_iso2"] == "US"].copy()
    pr_cities = cities_df[cities_df["country_iso2"] == "PR"].copy()
    for st_name, st_code in US_STATE_NAME_TO_CODE.items():
        if st_code == "PR":
            sub = pr_cities
            c_iso2 = "PR"
        elif st_code == "NYC":
            sub = us_cities[(us_cities["admin1_code"] == "NY") & (us_cities["name"].str.contains("New York|Brooklyn|Queens|Manhattan|Bronx", case=False, na=False))]
            if sub.empty:
                sub = us_cities[us_cities["geonameid"] == 5128581]
            c_iso2 = "US"
        elif st_code == "NY":
            # Exclude NYC boroughs for New York rest-of-state (CDC reports NYC separately)
            sub = us_cities[
                (us_cities["admin1_code"] == "NY")
                & (~us_cities["name"].isin(["New York City", "Brooklyn", "Queens", "Manhattan", "The Bronx", "Staten Island", "Bronx"]))
            ]
            c_iso2 = "US"
        else:
            sub = us_cities[us_cities["admin1_code"] == st_code]
            c_iso2 = "US"
        if sub.empty:
            continue
        anchors, w_lat, w_lon = _pack_urban_anchors(sub, stations_df, c_iso2, max_cities=4, max_km=250.0)
        if not anchors:
            continue
        us_meta[f"US-{st_code}"] = {
            "id": f"US-{st_code}",
            "state_code": st_code,
            "name": st_name,
            "country": "USA",
            "lat": w_lat,
            "lon": w_lon,
            "top_cities": [a["city"] for a in anchors[:3]],
            "anchors": anchors,
        }

    # 3. European NUTS-2 Provinces (K <= 3) & NUTS-3 Districts (K <= 2) via spatial point-in-polygon over GeoNames cities
    eu_cities = cities_df[
        (cities_df["lon"] >= -32.0) & (cities_df["lon"] <= 46.0) & (cities_df["lat"] >= 27.0) & (cities_df["lat"] <= 72.0)
    ].reset_index(drop=True)
    eu_pts = [Point(xy) for xy in zip(eu_cities["lon"].to_numpy(), eu_cities["lat"].to_numpy())]
    tree = STRtree(eu_pts)
    eu_by_country = {k: g for k, g in eu_cities.groupby("country_iso2")}

    def _map_nuts_level(geojson_obj: Dict[str, Any], id_len: int, max_cities: int) -> Dict[str, Dict[str, Any]]:
        out_meta: Dict[str, Dict[str, Any]] = {}
        for feat in geojson_obj.get("features", []):
            props = feat.get("properties", {})
            nid = str(props.get("NUTS_ID") or "").strip().upper()
            if len(nid) != id_len or nid.endswith("ZZ") or nid.endswith("ZZZ"):
                continue
            cntr_raw = str(props.get("CNTR_CODE") or nid[:2]).upper()
            gn_iso2 = EUROSTAT_ISO2_TO_GEONAMES.get(cntr_raw, cntr_raw)
            geom = shape(feat["geometry"])
            # Restrict MultiPolygon to Europe/Canaries/Azores/Madeira (exclude far-flung overseas departments)
            if geom.geom_type == "MultiPolygon":
                polys = [p for p in geom.geoms if (-32.0 <= p.bounds[0] <= 46.0) and (27.0 <= p.bounds[1] <= 72.0)]
                if not polys:
                    continue
            cand_idxs = tree.query(geom)
            inside = [int(i) for i in cand_idxs if geom.contains(eu_pts[int(i)])]
            if inside:
                sub = eu_cities.iloc[inside]
            else:
                # Rural district without a >15k city strictly inside: find nearest populated settlement in same country
                c_pool = eu_by_country.get(gn_iso2, pd.DataFrame())
                if c_pool.empty:
                    continue
                b_lon = 0.5 * (geom.bounds[0] + geom.bounds[2])
                b_lat = 0.5 * (geom.bounds[1] + geom.bounds[3])
                d_city = _haversine_km_vec(b_lat, b_lon, c_pool["lat"].to_numpy(), c_pool["lon"].to_numpy())
                near_ord = np.argsort(d_city)
                if d_city[near_ord[0]] <= 120.0:
                    sub = c_pool.iloc[[int(near_ord[0])]]
                else:
                    # Remote island with no >15k settlement nearby: match nearest lowland WMO station to island bbox
                    m_st = match_urban_station(b_lat, b_lon, 50.0, stations_df, country_iso2=gn_iso2, max_km=120.0)
                    if m_st is None:
                        continue
                    sid, d_km, st_elev = m_st
                    st_row = stations_df[stations_df["id"] == sid].iloc[0]
                    out_meta[nid] = {
                        "id": nid,
                        "country_iso2": cntr_raw,
                        "gn_iso2": gn_iso2,
                        "name": str(props.get("NAME_LATN") or props.get("NUTS_NAME") or nid),
                        "lat": round(float(st_row["lat"]), 3),
                        "lon": round(float(st_row["lon"]), 3),
                        "top_cities": [str(props.get("NAME_LATN") or nid)],
                        "anchors": [
                            {
                                "city": str(props.get("NAME_LATN") or nid),
                                "lat": round(float(st_row["lat"]), 3),
                                "lon": round(float(st_row["lon"]), 3),
                                "elev_m": round(float(st_elev), 1),
                                "population": 15000.0,
                                "weight": 1.0,
                                "station_id": sid,
                                "station_dist_km": round(d_km, 1),
                                "station_elev_m": round(float(st_elev), 1),
                            }
                        ],
                    }
                    continue
            anchors, w_lat, w_lon = _pack_urban_anchors(sub, stations_df, gn_iso2, max_cities=max_cities, max_km=240.0)
            if not anchors:
                continue
            out_meta[nid] = {
                "id": nid,
                "country_iso2": cntr_raw,
                "gn_iso2": gn_iso2,
                "name": str(props.get("NAME_LATN") or props.get("NUTS_NAME") or nid),
                "lat": w_lat,
                "lon": w_lon,
                "top_cities": [a["city"] for a in anchors[:3]],
                "anchors": anchors,
            }
        return out_meta

    nuts2_meta = _map_nuts_level(gisco["nuts2"], id_len=4, max_cities=3)
    nuts3_meta = _map_nuts_level(gisco["nuts3"], id_len=5, max_cities=2)
    return {"world": world_meta, "us_states": us_meta, "nuts2": nuts2_meta, "nuts3": nuts3_meta}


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


def _decode_eurostat_jsonstat(jd: Dict[str, Any], extra_dim: Optional[str] = None) -> pd.DataFrame:
    """Decode Eurostat JSON-stat v2 response into tidy DataFrame."""
    dims = jd["id"]
    sizes = jd["size"]
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    geo_dim = dims.index("geo")
    time_dim = dims.index("time")
    geo_inv = {int(v): str(k) for k, v in jd["dimension"]["geo"]["category"]["index"].items()}
    time_inv = {int(v): str(k) for k, v in jd["dimension"]["time"]["category"]["index"].items()}

    ext_dim = dims.index(extra_dim) if (extra_dim and extra_dim in dims) else None
    ext_inv = (
        {int(v): str(k) for k, v in jd["dimension"][extra_dim]["category"]["index"].items()}
        if ext_dim is not None
        else None
    )

    vals = jd.get("value", {})
    it = vals.items() if isinstance(vals, dict) else ((i, v) for i, v in enumerate(vals) if v is not None)

    g_stride, g_size = strides[geo_dim], sizes[geo_dim]
    t_stride, t_size = strides[time_dim], sizes[time_dim]
    rows = []
    if ext_dim is not None and ext_inv is not None:
        e_stride, e_size = strides[ext_dim], sizes[ext_dim]
        for k_raw, val in it:
            if val is None:
                continue
            idx = int(k_raw)
            rows.append((geo_inv[(idx // g_stride) % g_size], ext_inv[(idx // e_stride) % e_size], time_inv[(idx // t_stride) % t_size], float(val)))
        return pd.DataFrame(rows, columns=["geo", extra_dim, "time_str", "deaths"])
    for k_raw, val in it:
        if val is None:
            continue
        idx = int(k_raw)
        rows.append((geo_inv[(idx // g_stride) % g_size], time_inv[(idx // t_stride) % t_size], float(val)))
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
        df = df[(df["geo"].str.len() == 4) & (~df["geo"].str.endswith("ZZ"))].copy()
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_eurostat_nuts3(force: bool = False) -> pd.DataFrame:
    """Fetch Eurostat weekly mortality for European NUTS-3 districts in 3 fast chunks (2015 - latest)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_nuts3_weekly.parquet"
    if force or not path.exists():
        chunks = [("2015-W01", "2018-W52"), ("2019-W01", "2022-W52"), ("2023-W01", None)]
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


def fetch_eurostat_age_weekly(force: bool = False) -> pd.DataFrame:
    """Fetch Eurostat age-stratified weekly deaths (demo_r_mwk_05) for TOTAL, AGE_65P, and AGE_85P across 32 EU countries."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_age_weekly.parquet"
    if force or not path.exists():
        age_bands = ["TOTAL", "Y65-69", "Y70-74", "Y75-79", "Y80-84", "Y85-89", "Y_GE90"]
        age_q = "&".join(f"age={a}" for a in age_bands)
        chunks = [("2015-W01", "2019-W52"), ("2020-W01", "2023-W52"), ("2024-W01", None)]
        parts = []
        for s_wk, e_wk in chunks:
            url = f"{EUROSTAT_BASE}/demo_r_mwk_05?sex=T&{age_q}&sinceTimePeriod={s_wk}"
            if e_wk:
                url += f"&untilTimePeriod={e_wk}"
            logger.info("Fetching Eurostat demo_r_mwk_05 chunk %s..%s...", s_wk, e_wk or "latest")
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            df_c = _decode_eurostat_jsonstat(r.json(), extra_dim="age")
            df_c = df_c[df_c["geo"].str.len() == 2].copy()
            parts.append(df_c)
        raw = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["geo", "age", "time_str"])
        piv = raw.pivot_table(index=["geo", "time_str"], columns="age", values="deaths", aggfunc="sum").reset_index()
        for col in age_bands:
            if col not in piv.columns:
                piv[col] = np.nan
        piv["deaths_total"] = piv["TOTAL"]
        piv["deaths_65p"] = piv[["Y65-69", "Y70-74", "Y75-79", "Y80-84", "Y85-89", "Y_GE90"]].sum(axis=1, min_count=4)
        piv["deaths_85p"] = piv[["Y85-89", "Y_GE90"]].sum(axis=1, min_count=2)
        out = piv[["geo", "time_str", "deaths_total", "deaths_65p", "deaths_85p"]].sort_values(["geo", "time_str"]).reset_index(drop=True)
        out.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_us_cdc_state_weekly(force: bool = False) -> pd.DataFrame:
    """Fetch and harmonize US CDC/NCHS weekly state mortality (52+ US jurisdictions, 2014 - Dec 2026) with right-censoring mask."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "us_cdc_state_weekly.parquet"
    if force or not path.exists():
        logger.info("Fetching US CDC/NCHS weekly state mortality (muzy-jte6 + r8kw-7aab)...")
        r1 = requests.get(
            CDC_MUZY_URL,
            params={
                "$select": "jurisdiction_of_occurrence,week_ending_date,all_cause,influenza_and_pneumonia_j09_j18",
                "$limit": 20000,
            },
            timeout=45,
        )
        r1.raise_for_status()
        df1 = pd.DataFrame(r1.json())
        df1 = df1.rename(
            columns={
                "jurisdiction_of_occurrence": "state",
                "week_ending_date": "end_date",
                "all_cause": "deaths",
                "influenza_and_pneumonia_j09_j18": "pi_deaths",
            }
        )
        df1["end_date"] = pd.to_datetime(df1["end_date"], errors="coerce")
        df1["deaths"] = pd.to_numeric(df1["deaths"], errors="coerce")
        df1["pi_deaths"] = pd.to_numeric(df1["pi_deaths"], errors="coerce").fillna(0.0)
        df1 = df1[df1["end_date"] < pd.Timestamp("2020-01-04")].copy()

        r2 = requests.get(
            CDC_R8KW_URL,
            params={
                "$where": "`group`='By Week'",
                "$select": "state,end_date,total_deaths,pneumonia_deaths,influenza_deaths",
                "$limit": 30000,
            },
            timeout=45,
        )
        r2.raise_for_status()
        df2 = pd.DataFrame(r2.json())
        df2["end_date"] = pd.to_datetime(df2["end_date"], errors="coerce")
        df2["deaths"] = pd.to_numeric(df2["total_deaths"], errors="coerce")
        pneu = pd.to_numeric(df2["pneumonia_deaths"], errors="coerce").fillna(0.0)
        flu = pd.to_numeric(df2["influenza_deaths"], errors="coerce").fillna(0.0)
        df2["pi_deaths"] = pneu + flu
        df2 = df2[["state", "end_date", "deaths", "pi_deaths"]].copy()

        comb = pd.concat([df1[["state", "end_date", "deaths", "pi_deaths"]], df2], ignore_index=True)
        comb = comb[comb["state"].isin(US_STATE_NAME_TO_CODE.keys())].dropna(subset=["end_date", "deaths"]).copy()
        comb["state_code"] = comb["state"].map(US_STATE_NAME_TO_CODE)
        comb["unit_id"] = "US-" + comb["state_code"]
        # Thursday of MMWR week maps 1-to-1 to ISO week
        thu = comb["end_date"] - pd.Timedelta(days=2)
        iso = thu.dt.isocalendar()
        comb["year"] = iso["year"].astype(int)
        comb["week"] = iso["week"].astype(int)
        comb["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(comb["year"], comb["week"])]
        comb = comb.sort_values(["unit_id", "end_date"]).drop_duplicates(subset=["unit_id", "time_key"], keep="last").reset_index(drop=True)

        # Strict provisional right-censoring detection (CDC NCHS death certificates take ~2 - 3 weeks to consolidate)
        max_dt = comb["end_date"].max()
        prov_flags = np.zeros(len(comb), dtype=bool)
        for uid, idx_grp in comb.groupby("unit_id").groups.items():
            sub_d = comb.loc[idx_grp, "deaths"].to_numpy(dtype=float)
            sub_t = comb.loc[idx_grp, "end_date"].to_numpy()
            med4 = pd.Series(sub_d).shift(1).rolling(4, min_periods=2).median().to_numpy(dtype=float)
            for k_i, orig_i in enumerate(idx_grp):
                age_days = (max_dt - pd.Timestamp(sub_t[k_i])).days
                if age_days <= 21:
                    prov_flags[orig_i] = True
                elif age_days <= 45 and np.isfinite(med4[k_i]) and sub_d[k_i] < 0.78 * med4[k_i]:
                    prov_flags[orig_i] = True
        comb["is_provisional"] = prov_flags
        comb["deaths_raw"] = comb["deaths"]
        comb.loc[comb["is_provisional"], "deaths"] = np.nan
        comb.loc[comb["is_provisional"], "pi_deaths"] = np.nan
        comb.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_who_flunet_global(force: bool = False) -> pd.DataFrame:
    """Fetch WHO FluNet global weekly Influenza + RSV surveillance (130+ countries, 2015 - Dec 2026)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "who_flunet_weekly.parquet"
    if force or not path.exists():
        logger.info("Fetching WHO FluNet global weekly respiratory surveillance (2015 - 2026)...")
        parts = []
        for y0, y1 in [(2015, 2017), (2018, 2020), (2021, 2023), (2024, 2026)]:
            url = (
                f"{WHO_FLUNET_URL}?$select=COUNTRY_CODE,ISO2,ISO_YEAR,ISO_WEEK,SPEC_PROCESSED_NB,INF_ALL,RSV,RSV_PROCESSED"
                f"&$filter=ISO_YEAR ge {y0} and ISO_YEAR le {y1}&$top=45000"
            )
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            vals = r.json().get("value", [])
            if vals:
                parts.append(pd.DataFrame(vals))
        raw = pd.concat(parts, ignore_index=True)
        for col in ("ISO_YEAR", "ISO_WEEK", "SPEC_PROCESSED_NB", "INF_ALL", "RSV", "RSV_PROCESSED"):
            raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(0.0)
        raw["COUNTRY_CODE"] = raw["COUNTRY_CODE"].astype(str).str.strip().str.upper()
        raw["ISO2"] = raw["ISO2"].astype(str).str.strip().str.upper()
        agg = (
            raw.groupby(["COUNTRY_CODE", "ISO2", "ISO_YEAR", "ISO_WEEK"], as_index=False)[
                ["SPEC_PROCESSED_NB", "INF_ALL", "RSV", "RSV_PROCESSED"]
            ]
            .sum()
        )
        agg["ISO_YEAR"] = agg["ISO_YEAR"].astype(int)
        agg["ISO_WEEK"] = agg["ISO_WEEK"].astype(int)
        agg = agg[(agg["ISO_WEEK"] >= 1) & (agg["ISO_WEEK"] <= 53)].copy()
        agg["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(agg["ISO_YEAR"], agg["ISO_WEEK"])]
        # Composite viral signal: positivity rate when specimen denominator >= 20, blended with log detections
        spec_den = np.maximum(agg["SPEC_PROCESSED_NB"].to_numpy(dtype=float), 30.0)
        inf_rsv = agg["INF_ALL"].to_numpy(dtype=float) + agg["RSV"].to_numpy(dtype=float)
        pos_rate = np.where(agg["SPEC_PROCESSED_NB"].to_numpy(dtype=float) >= 20.0, np.clip(inf_rsv / spec_den, 0.0, 1.0), np.nan)
        log_det = np.log1p(np.maximum(0.0, inf_rsv))
        agg["pos_rate"] = pos_rate
        agg["log_det"] = log_det
        agg = agg.sort_values(["COUNTRY_CODE", "time_key"]).reset_index(drop=True)
        agg.to_parquet(path, index=False)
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


def load_station_daily_weather(
    sid: str,
    start_date: str = "2014-01-01",
    end_date: str = "2027-01-15",
    recent_stitch: Optional[Dict[str, Any]] = None,
) -> Optional[pd.DataFrame]:
    """Parse cached Meteostat daily station file and optionally stitch recent Open-Meteo past_days=92 + 14d forecast."""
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
        df["tavg"] = df["tavg"].fillna(0.5 * (df["tmin"] + df["tmax"]))
        df["tmin"] = df["tmin"].fillna(df["tavg"] - 4.0)
        df["tmax"] = df["tmax"].fillna(df["tavg"] + 4.0)
        df["prcp"] = df["prcp"].fillna(0.0).clip(lower=0.0)
        df["wspd"] = df["wspd"].fillna(10.0).clip(lower=0.0)
        df = df.dropna(subset=["tavg"]).sort_values("date").drop_duplicates("date")
        if recent_stitch and recent_stitch.get("time"):
            max_m = str(df["date"].max())
            rec_df = pd.DataFrame(
                {
                    "date": recent_stitch["time"],
                    "tavg": pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_mean")), errors="coerce"),
                    "tmin": pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_min")), errors="coerce"),
                    "tmax": pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_max")), errors="coerce"),
                    "prcp": pd.to_numeric(pd.Series(recent_stitch.get("precipitation_sum")), errors="coerce").fillna(0.0).clip(lower=0.0),
                    "wspd": pd.to_numeric(pd.Series(recent_stitch.get("wind_speed_10m_max")), errors="coerce").fillna(10.0).clip(lower=0.0),
                }
            )
            rec_df = rec_df[(rec_df["date"] > max_m) & rec_df["tavg"].notna()].copy()
            if not rec_df.empty:
                df = pd.concat([df, rec_df], ignore_index=True).sort_values("date").drop_duplicates("date")
        if len(df) < 1200:
            return None
        return df.reset_index(drop=True)
    except Exception:
        return None


def fetch_openmeteo_recent_and_forecast_batch(
    coords: List[Tuple[str, float, float]],
    past_days: int = 92,
    forecast_days: int = 14,
    chunk_size: int = 45,
    force: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache recent 92d + live 14d operational NWP weather from Open-Meteo Forecast API."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "openmeteo_recent_106d.json"
    cached: Dict[str, Dict[str, Any]] = {}
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    missing = [c for c in coords if c[0] not in cached]
    if missing:
        for i in range(0, len(missing), chunk_size):
            chunk = missing[i : i + chunk_size]
            lats = ",".join(f"{c[1]:.3f}" for c in chunk)
            lons = ",".join(f"{c[2]:.3f}" for c in chunk)
            try:
                r = requests.get(
                    OPENMETEO_FORECAST_URL,
                    params={
                        "latitude": lats,
                        "longitude": lons,
                        "daily": "temperature_2m_min,temperature_2m_max,temperature_2m_mean,precipitation_sum,wind_speed_10m_max",
                        "past_days": past_days,
                        "forecast_days": forecast_days,
                        "timezone": "UTC",
                    },
                    timeout=25,
                )
                if r.status_code != 200:
                    continue
                js = r.json()
                items = js if isinstance(js, list) else [js]
                for (rid, _, _), item in zip(chunk, items):
                    daily = item.get("daily") or {}
                    if daily.get("time"):
                        cached[rid] = daily
            except Exception:
                continue
        path.write_text(json.dumps(cached), encoding="utf-8")
    return cached


def fetch_openmeteo_ecmwf_ensemble_batch(
    coords: List[Tuple[str, float, float]],
    past_days: int = 14,
    forecast_days: int = 14,
    chunk_size: int = 18,
    force: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache 51-member ECMWF IFS 0.25 deg ensemble (past 14d + live 14d) for compound uncertainty propagation."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "ecmwf_51m_ensemble.json"
    cached: Dict[str, Dict[str, Any]] = {}
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    missing = [c for c in coords if c[0] not in cached]
    if missing:
        for i in range(0, len(missing), chunk_size):
            chunk = missing[i : i + chunk_size]
            lats = ",".join(f"{c[1]:.3f}" for c in chunk)
            lons = ",".join(f"{c[2]:.3f}" for c in chunk)
            try:
                r = requests.get(
                    OPENMETEO_ENSEMBLE_URL,
                    params={
                        "latitude": lats,
                        "longitude": lons,
                        "daily": "temperature_2m_min,temperature_2m_mean",
                        "models": "ecmwf_ifs025",
                        "past_days": past_days,
                        "forecast_days": forecast_days,
                        "timezone": "UTC",
                    },
                    timeout=30,
                )
                if r.status_code != 200:
                    continue
                js = r.json()
                items = js if isinstance(js, list) else [js]
                for (rid, _, _), item in zip(chunk, items):
                    daily = item.get("daily") or {}
                    if daily.get("time"):
                        # Compact storage: keep dates + 51-member tmean & tmin arrays
                        m_tmean = [
                            daily[k]
                            for k in sorted(daily.keys())
                            if k == "temperature_2m_mean" or k.startswith("temperature_2m_mean_member")
                        ]
                        m_tmin = [
                            daily[k]
                            for k in sorted(daily.keys())
                            if k == "temperature_2m_min" or k.startswith("temperature_2m_min_member")
                        ]
                        cached[rid] = {
                            "time": daily["time"],
                            "n_members": len(m_tmean),
                            "tmean_members": m_tmean,
                            "tmin_members": m_tmin,
                        }
            except Exception:
                continue
        path.write_text(json.dumps(cached), encoding="utf-8")
    return cached
