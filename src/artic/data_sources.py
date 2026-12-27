"""Open-access public data connectors for ARTIC (Assessment of Respiratory and Thermal Impact from Cold).

Ingests continuously updated weekly mortality registries (Eurostat 2000 - 2026, Statistics Canada 2010 - 2026,
US CDC/NCHS 2014 - 2026, OECD SDMX 2015 - 2026), official pre-holdout resident demographic denominators
(Eurostat demo_r_pjangrp3, US Census Bureau 2022, Statistics Canada 17-10-0005-01, World Bank),
GeoNames cities15000 population-weighted urban exposure anchors (zero geometric polygon centroids),
daily meteorology (Meteostat WMO stations fused with NASA POWER MERRA-2 2000 - 2026),
real archived operational NOAA NCEP GFS-MEX 00 UTC forecasts (all 53 US jurisdictions, D+1 - D+8),
live 51-member ECMWF IFS 14-day ensembles, and weekly respiratory surveillance (CDC NHSN, ECDC ERVISS, WHO FluNet 2000 - 2026).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import io
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

from artic.config import DATA_CACHE_DIR, DATA_GEO_DIR

logger = logging.getLogger(__name__)

GLOBAL_CACHE_DIR = DATA_CACHE_DIR / "global"
METEOSTAT_DAILY_DIR = GLOBAL_CACHE_DIR / "meteostat_daily"
NASA_POWER_DAILY_DIR = GLOBAL_CACHE_DIR / "nasa_power_daily"

OECD_MORTALITY_URL = (
    "https://sdmx.oecd.org/public/rest/data/"
    "OECD.ELS.HD,DSD_HEALTH_MORTALITY@DF_MORTALITY,1.0/.W.M._T+Y_GE65._T.DT"
    "?startPeriod=2015-W01&format=csvfile"
)
EUROSTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
GISCO_CNTR_URL = "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson/CNTR_RG_60M_2020_4326.geojson"
GISCO_NUTS2_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2021_4326_LEVL_2.geojson"
GISCO_NUTS3_URL = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_60M_2021_4326_LEVL_3.geojson"
US_STATES_GEOJSON_URL = "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json"
CANADA_PROVINCES_GEOJSON_URL = "https://raw.githubusercontent.com/codeforamerica/click_that_hood/master/public/data/canada.geojson"
STATCAN_WEEKLY_ZIP_URL = "https://www150.statcan.gc.ca/n1/tbl/csv/13100768-eng.zip"
METEOSTAT_STATIONS_URL = "https://bulk.meteostat.net/v2/stations/lite.json.gz"
METEOSTAT_DAILY_URL = "https://bulk.meteostat.net/v2/daily/{sid}.csv.gz"
NASA_POWER_DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
WORLDBANK_BASE = "https://api.worldbank.org/v2/country/all/indicator"
GEONAMES_CITIES15000_URL = "https://download.geonames.org/export/dump/cities15000.zip"
WHO_FLUNET_URL = "https://xmart-api-public.who.int/FLUMART/VIW_FNT"
ECDC_ERVISS_POS_URL = "https://raw.githubusercontent.com/EU-ECDC/Respiratory_viruses_weekly_data/main/data/sentinelTestsDetectionsPositivity.csv"
ECDC_ERVISS_ILI_URL = "https://raw.githubusercontent.com/EU-ECDC/Respiratory_viruses_weekly_data/main/data/ILIARIRates.csv"
CDC_3YF8_URL = "https://data.cdc.gov/resource/3yf8-kanr.json"
CDC_MUZY_URL = "https://data.cdc.gov/resource/muzy-jte6.json"
CDC_R8KW_URL = "https://data.cdc.gov/resource/r8kw-7aab.json"
CDC_AGE_Y5BJ_URL = "https://data.cdc.gov/resource/y5bj-9g5w.json"
CDC_NHSN_HIST_URL = "https://data.cdc.gov/resource/ua7e-t2fy.json"
CDC_NHSN_PRELIM_URL = "https://data.cdc.gov/resource/mpgq-jmmr.json"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
OPENMETEO_PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
OPENMETEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
IEM_MOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
US_CENSUS_AGE_CSV_URL = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/state/asrh/sc-est2023-agesex-civ.csv"
STATCAN_POP_AGE_ZIP_URL = "https://www150.statcan.gc.ca/n1/tbl/csv/17100005-eng.zip"

NOAA_GFSMEX_US_53_STATIONS: Dict[str, str] = {
    "US-AL": "KBHM", "US-AK": "PANC", "US-AZ": "KPHX", "US-AR": "KLIT", "US-CA": "KLAX",
    "US-CO": "KDEN", "US-CT": "KBDL", "US-DE": "KILG", "US-DC": "KDCA", "US-FL": "KMIA",
    "US-GA": "KATL", "US-HI": "PHNL", "US-ID": "KBOI", "US-IL": "KORD", "US-IN": "KIND",
    "US-IA": "KDSM", "US-KS": "KICT", "US-KY": "KSDF", "US-LA": "KMSY", "US-ME": "KPWM",
    "US-MD": "KBWI", "US-MA": "KBOS", "US-MI": "KDTW", "US-MN": "KMSP", "US-MS": "KJAN",
    "US-MO": "KSTL", "US-MT": "KBIL", "US-NE": "KOMA", "US-NV": "KLAS", "US-NH": "KMHT",
    "US-NJ": "KEWR", "US-NM": "KABQ", "US-NY": "KJFK", "US-NYC": "KLGA", "US-NC": "KCLT",
    "US-ND": "KFAR", "US-OH": "KCMH", "US-OK": "KOKC", "US-OR": "KPDX", "US-PA": "KPHL",
    "US-PR": "TJSJ", "US-RI": "KPVD", "US-SC": "KCAE", "US-SD": "KFSD", "US-TN": "KBNA",
    "US-TX": "KIAH", "US-UT": "KSLC", "US-VT": "KBTV", "US-VA": "KRIC", "US-WA": "KSEA",
    "US-WV": "KCRW", "US-WI": "KMKE", "US-WY": "KCYS",
}
NOAA_GFSMEX_FLAGSHIP_STATIONS = NOAA_GFSMEX_US_53_STATIONS

CA_PROVINCE_NAME_TO_CODE: Dict[str, str] = {
    "Alberta": "AB",
    "British Columbia": "BC",
    "Manitoba": "MB",
    "New Brunswick": "NB",
    "Newfoundland and Labrador": "NL",
    "Nova Scotia": "NS",
    "Ontario": "ON",
    "Prince Edward Island": "PE",
    "Quebec": "QC",
    "Saskatchewan": "SK",
}

CA_GEONAMES_ADMIN1_TO_CODE: Dict[str, str] = {
    "01": "AB",
    "02": "BC",
    "03": "MB",
    "04": "NB",
    "05": "NL",
    "07": "NS",
    "08": "ON",
    "09": "PE",
    "10": "QC",
    "11": "SK",
}

EUROSTAT_TO_ISO3: Dict[str, str] = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CH": "CHE", "CY": "CYP", "CZ": "CZE",
    "DE": "DEU", "DK": "DNK", "EE": "EST", "EL": "GRC", "GR": "GRC", "ES": "ESP",
    "FI": "FIN", "FR": "FRA", "HR": "HRV", "HU": "HUN", "IE": "IRL", "IS": "ISL",
    "IT": "ITA", "LI": "LIE", "LT": "LTU", "LU": "LUX", "LV": "LVA", "ME": "MNE",
    "MT": "MLT", "NL": "NLD", "NO": "NOR", "PL": "POL", "PT": "PRT", "RO": "ROU",
    "RS": "SRB", "SE": "SWE", "SI": "SVN", "SK": "SVK", "UK": "GBR", "GB": "GBR",
    "AM": "ARM", "GE": "GEO", "TR": "TUR", "AL": "ALB", "AD": "AND",
}

ECDC_COUNTRY_TO_ISO3: Dict[str, str] = {
    "Austria": "AUT", "Belgium": "BEL", "Bulgaria": "BGR", "Croatia": "HRV",
    "Cyprus": "CYP", "Czechia": "CZE", "Czech Republic": "CZE", "Denmark": "DNK",
    "Estonia": "EST", "Finland": "FIN", "France": "FRA", "Germany": "DEU",
    "Greece": "GRC", "Hungary": "HUN", "Iceland": "ISL", "Ireland": "IRL",
    "Italy": "ITA", "Latvia": "LVA", "Liechtenstein": "LIE", "Lithuania": "LTU",
    "Luxembourg": "LUX", "Malta": "MLT", "Netherlands": "NLD", "Norway": "NOR",
    "Poland": "POL", "Portugal": "PRT", "Romania": "ROU", "Slovakia": "SVK",
    "Slovenia": "SVN", "Spain": "ESP", "Sweden": "SWE", "Switzerland": "CHE",
    "United Kingdom": "GBR", "Serbia": "SRB", "Montenegro": "MNE",
}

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
    NASA_POWER_DAILY_DIR.mkdir(parents=True, exist_ok=True)
    DATA_GEO_DIR.mkdir(parents=True, exist_ok=True)


def dewpoint_to_qv2m_gkg(tdew_c: np.ndarray, elev_m: float = 50.0) -> np.ndarray:
    """Convert 2 m dew-point temperature (C) and elevation (m) to specific humidity QV2M (g/kg)."""
    td = np.asarray(tdew_c, dtype=float)
    z = float(np.clip(elev_m, -50.0, 4500.0))
    p_hpa = 1013.25 * ((1.0 - 2.25577e-5 * z) ** 5.25588)
    e_hpa = 6.112 * np.exp((17.67 * td) / np.maximum(td + 243.5, 5.0))
    qv = 1000.0 * (0.622 * e_hpa) / np.maximum(p_hpa - 0.378 * e_hpa, 50.0)
    return np.clip(qv, 0.05, 35.0)


def _iso_week_end_date(time_key: str) -> pd.Timestamp:
    parts = str(time_key).split("-W")
    yr, wk = int(parts[0]), int(parts[1])
    try:
        return pd.Timestamp.fromisocalendar(yr, wk, 7)
    except ValueError:
        return pd.Timestamp.fromisocalendar(yr, min(wk, 52), 7)


def _apply_provisional_right_censoring_mask(
    df: pd.DataFrame,
    group_col: str,
    death_cols: List[str],
    recent_days_strict: int = 14,
    recent_days_drop: int = 42,
) -> pd.DataFrame:
    """Mask trailing provisional under-reported weeks per unit before model fitting or validation."""
    out = df.sort_values([group_col, "end_date"]).reset_index(drop=True).copy()
    prov = np.zeros(len(out), dtype=bool)
    base_col = death_cols[0]
    for _, idx_grp in out.groupby(group_col).groups.items():
        idx_arr = np.asarray(list(idx_grp), dtype=int)
        sub_d = out.loc[idx_arr, base_col].to_numpy(dtype=float)
        sub_t = out.loc[idx_arr, "end_date"].to_numpy()
        max_dt = pd.Timestamp(np.max(sub_t))
        med4 = pd.Series(sub_d).shift(1).rolling(4, min_periods=2).median().to_numpy(dtype=float)
        for k_i, orig_i in enumerate(idx_arr):
            if not np.isfinite(sub_d[k_i]):
                continue
            age_days = (max_dt - pd.Timestamp(sub_t[k_i])).days
            if age_days <= recent_days_strict and np.isfinite(med4[k_i]) and sub_d[k_i] < 0.90 * med4[k_i]:
                prov[orig_i] = True
            elif age_days <= recent_days_drop and np.isfinite(med4[k_i]) and sub_d[k_i] < 0.78 * med4[k_i]:
                prov[orig_i] = True
    out["is_provisional"] = prov
    for dc in death_cols:
        out[f"{dc}_raw"] = out[dc]
        out.loc[out["is_provisional"], dc] = np.nan
    return out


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
        "canada_provinces": (CANADA_PROVINCES_GEOJSON_URL, DATA_GEO_DIR / "canada_provinces.geojson"),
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

    # 2B. Canadian Provinces (10 provinces via GeoNames CA admin1 codes)
    ca_meta: Dict[str, Dict[str, Any]] = {}
    ca_cities = cities_df[cities_df["country_iso2"] == "CA"].copy()
    ca_cities["prov_code"] = ca_cities["admin1_code"].map(CA_GEONAMES_ADMIN1_TO_CODE)
    for prov_name, prov_code in CA_PROVINCE_NAME_TO_CODE.items():
        sub = ca_cities[ca_cities["prov_code"] == prov_code]
        if sub.empty:
            continue
        anchors, w_lat, w_lon = _pack_urban_anchors(sub, stations_df, "CA", max_cities=4, max_km=320.0)
        if not anchors:
            continue
        ca_meta[f"CA-{prov_code}"] = {
            "id": f"CA-{prov_code}",
            "state_code": prov_code,
            "name": prov_name,
            "country": "CAN",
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
    return {"world": world_meta, "us_states": us_meta, "ca_provinces": ca_meta, "nuts2": nuts2_meta, "nuts3": nuts3_meta}


def fetch_statcan_weekly_mortality(force: bool = False) -> pd.DataFrame:
    """Fetch Statistics Canada official weekly death counts (Table 13-10-0768-01, national CAN + 10 provinces, 2010 - 2026)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "statcan_weekly.parquet"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            chk = pd.read_parquet(path, columns=["year"])
            if int(chk["year"].min()) > 2010:
                needs_refresh = True
        except Exception:
            needs_refresh = True
    if needs_refresh:
        logger.info("Fetching Statistics Canada weekly mortality (13100768-eng.zip, 2010 - 2026)...")
        r = requests.get(STATCAN_WEEKLY_ZIP_URL, timeout=60)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            df = pd.read_csv(
                zf.open("13100768.csv"),
                low_memory=False,
                usecols=["REF_DATE", "GEO", "Age at time of death", "Sex", "VALUE"],
            )
        df = df[df["Sex"] == "Both sexes"].copy()
        df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
        df["end_date"] = pd.to_datetime(df["REF_DATE"], errors="coerce")
        df = df[(df["end_date"] >= pd.Timestamp("2010-01-01")) & df["VALUE"].notna()].copy()
        geo_clean = df["GEO"].astype(str).str.replace(", place of occurrence", "", regex=False).str.strip()
        df["geo_name"] = geo_clean
        name_to_uid = {"Canada": "CAN", **{k: f"CA-{v}" for k, v in CA_PROVINCE_NAME_TO_CODE.items()}}
        df["unit_id"] = df["geo_name"].map(name_to_uid)
        df = df.dropna(subset=["unit_id"]).copy()
        piv = df.pivot_table(
            index=["unit_id", "geo_name", "end_date"],
            columns="Age at time of death",
            values="VALUE",
            aggfunc="last",
        ).reset_index()
        c_all = "Age at time of death, all ages"
        c_65_84 = "Age at time of death, 65 to 84 years"
        c_85p = "Age at time of death, 85 years and over"
        out = pd.DataFrame(
            {
                "unit_id": piv["unit_id"].astype(str),
                "geo_name": piv["geo_name"].astype(str),
                "end_date": piv["end_date"],
                "deaths": pd.to_numeric(piv.get(c_all, np.nan), errors="coerce"),
                "deaths_65p": pd.to_numeric(piv.get(c_65_84, np.nan), errors="coerce").fillna(0.0)
                + pd.to_numeric(piv.get(c_85p, np.nan), errors="coerce").fillna(0.0),
                "deaths_85p": pd.to_numeric(piv.get(c_85p, np.nan), errors="coerce"),
            }
        )
        out.loc[out["deaths_65p"] <= 0.0, "deaths_65p"] = np.nan
        thu = out["end_date"] - pd.Timedelta(days=2)
        iso = thu.dt.isocalendar()
        out["year"] = iso["year"].astype(int)
        out["week"] = iso["week"].astype(int)
        out["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(out["year"], out["week"])]
        out = out.sort_values(["unit_id", "end_date"]).drop_duplicates(subset=["unit_id", "time_key"], keep="last").reset_index(drop=True)
        out = _apply_provisional_right_censoring_mask(
            out,
            group_col="unit_id",
            death_cols=["deaths", "deaths_65p", "deaths_85p"],
            recent_days_strict=28,
            recent_days_drop=56,
        )
        out.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_oecd_eu_sovereign_weekly(force: bool = False, min_latest_week: str = "2024-W20", active_cutoff_week: str = "2025-W15") -> pd.DataFrame:
    """Fetch continuously updated weekly sovereign mortality (OECD SDMX + Eurostat age-stratified + US CDC + StatCan).

    Tags active feeds (`is_active_feed = latest_week >= active_cutoff_week`) while retaining recently stalled feeds
    (>= min_latest_week, e.g., ISR 2024-W46) for transparent unfiltered sensitivity analysis.
    """
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "oecd_eu_sovereign_weekly.parquet"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            chk = pd.read_parquet(path, columns=["is_active_feed", "source", "year"])
            if "STATCAN" not in set(chk["source"].dropna().unique()) or int(chk["year"].min()) > 2005:
                needs_refresh = True
        except Exception:
            needs_refresh = True
    if needs_refresh:
        logger.info("Fetching OECD SDMX DF_MORTALITY weekly sovereign mortality (2015-W01 .. latest)...")
        oecd_clean = pd.DataFrame(columns=["iso3", "time_key", "deaths_total", "deaths_65p", "deaths_85p", "source"])
        r_oecd = None
        for attempt in range(3):
            try:
                r_try = requests.get(OECD_MORTALITY_URL, timeout=60)
                r_try.raise_for_status()
                r_oecd = r_try
                break
            except Exception as exc:
                logger.warning("OECD SDMX attempt %d/3 failed: %s", attempt + 1, exc)
                time.sleep(2.0 * (attempt + 1))
        if r_oecd is not None:
            df_o = pd.read_csv(io.StringIO(r_oecd.text), low_memory=False)
            df_o["OBS_VALUE"] = pd.to_numeric(df_o["OBS_VALUE"], errors="coerce")
            df_o["REF_AREA"] = df_o["REF_AREA"].astype(str).str.strip().str.upper()
            df_o["AGE"] = df_o["AGE"].astype(str).str.strip().str.upper()
            df_o["TIME_PERIOD"] = df_o["TIME_PERIOD"].astype(str).str.strip()
            df_o = df_o[df_o["TIME_PERIOD"].str.match(r"^\d{4}-W\d{2}$")].dropna(subset=["OBS_VALUE"]).copy()
            piv_o = df_o.pivot_table(index=["REF_AREA", "TIME_PERIOD"], columns="AGE", values="OBS_VALUE", aggfunc="last").reset_index()
            oecd_clean = pd.DataFrame(
                {
                    "iso3": piv_o["REF_AREA"],
                    "time_key": piv_o["TIME_PERIOD"],
                    "deaths_total": piv_o["_T"] if "_T" in piv_o.columns else np.nan,
                    "deaths_65p": piv_o["Y_GE65"] if "Y_GE65" in piv_o.columns else np.nan,
                    "deaths_85p": np.nan,
                    "source": "OECD_SDMX",
                }
            )
        elif path.exists():
            logger.warning("Using previously cached OECD rows from %s as fallback while fusing StatCan...", path.name)
            prev_o = pd.read_parquet(path)
            if "deaths_total_raw" in prev_o.columns:
                prev_o["deaths_total"] = prev_o["deaths_total_raw"]
                prev_o["deaths_65p"] = prev_o.get("deaths_65p_raw", prev_o["deaths_65p"])
                prev_o["deaths_85p"] = prev_o.get("deaths_85p_raw", prev_o["deaths_85p"])
            oecd_clean = prev_o[["iso3", "time_key", "deaths_total", "deaths_65p", "deaths_85p", "source"]].copy()
        else:
            raise RuntimeError("OECD SDMX fetch failed after 3 attempts and no local cache exists.")

        # Fuse Eurostat age-stratified weekly deaths (extends EU/EFTA right up to late 2026 and adds >= 85y)
        eu_df = fetch_eurostat_age_weekly(force=force)
        eu_df = eu_df.copy()
        eu_df["iso3"] = eu_df["geo"].map(EUROSTAT_TO_ISO3)
        eu_df = eu_df.dropna(subset=["iso3"]).copy()
        eu_clean = pd.DataFrame(
            {
                "iso3": eu_df["iso3"].astype(str),
                "time_key": eu_df["time_str"].astype(str),
                "deaths_total": pd.to_numeric(eu_df["deaths_total"], errors="coerce"),
                "deaths_65p": pd.to_numeric(eu_df["deaths_65p"], errors="coerce"),
                "deaths_85p": pd.to_numeric(eu_df["deaths_85p"], errors="coerce"),
                "source": "EUROSTAT",
            }
        )

        # Extend USA total deaths through Dec 2026 via US CDC national/state weekly series
        extra_nat_parts = []
        try:
            cdc_st = fetch_us_cdc_state_weekly(force=False)
            us_sum = cdc_st.groupby("time_key", as_index=False).agg(
                deaths_total=("deaths", "sum"),
                n_st=("unit_id", "nunique"),
            )
            us_sum = us_sum[us_sum["n_st"] >= 48].copy()
            extra_nat_parts.append(
                pd.DataFrame(
                    {
                        "iso3": "USA",
                        "time_key": us_sum["time_key"],
                        "deaths_total": us_sum["deaths_total"],
                        "deaths_65p": np.nan,
                        "deaths_85p": np.nan,
                        "source": "US_CDC_SUM",
                    }
                )
            )
        except Exception as exc:
            logger.warning("Could not fuse US CDC national extension: %s", exc)

        # Extend Canada (CAN) through 2026 via Statistics Canada 13-10-0768-01 (incl. >= 65y and >= 85y)
        try:
            sc_df = fetch_statcan_weekly_mortality(force=force)
            sc_can = sc_df[sc_df["unit_id"] == "CAN"].copy()
            if not sc_can.empty:
                extra_nat_parts.append(
                    pd.DataFrame(
                        {
                            "iso3": "CAN",
                            "time_key": sc_can["time_key"],
                            "deaths_total": sc_can["deaths"],
                            "deaths_65p": sc_can["deaths_65p"],
                            "deaths_85p": sc_can["deaths_85p"],
                            "source": "STATCAN",
                        }
                    )
                )
        except Exception as exc:
            logger.warning("Could not fuse StatCan national extension: %s", exc)

        comb = pd.concat([oecd_clean, eu_clean] + extra_nat_parts, ignore_index=True)
        # Prefer Eurostat / StatCan / US CDC over OECD; keep OECD deaths_65p where absent
        comb["prio"] = comb["source"].map({"EUROSTAT": 4, "STATCAN": 3, "US_CDC_SUM": 2, "OECD_SDMX": 1}).fillna(0)
        comb = comb.sort_values(["iso3", "time_key", "prio"], ascending=[True, True, False])
        agg = comb.groupby(["iso3", "time_key"], as_index=False).agg(
            deaths_total=("deaths_total", "first"),
            deaths_65p=("deaths_65p", "first"),
            deaths_85p=("deaths_85p", "first"),
            source=("source", "first"),
        )
        agg = agg[agg["time_key"].str.match(r"^\d{4}-W(0[1-9]|[1-4]\d|5[0-3])$")].copy()
        agg["year"] = agg["time_key"].str.slice(0, 4).astype(int)
        agg["week"] = agg["time_key"].str.slice(6, 8).astype(int)
        agg["end_date"] = [_iso_week_end_date(tk) for tk in agg["time_key"]]

        # Operational freshness gate: keep >= min_latest_week and tag active >= active_cutoff_week
        keep_isos = []
        active_isos = set()
        for iso, g in agg.groupby("iso3"):
            gv = g.dropna(subset=["deaths_total"])
            if len(gv) >= 120 and str(gv["time_key"].max()) >= min_latest_week:
                keep_isos.append(iso)
                if str(gv["time_key"].max()) >= active_cutoff_week:
                    active_isos.add(iso)
        agg = agg[agg["iso3"].isin(keep_isos)].copy()
        agg["is_active_feed"] = agg["iso3"].isin(active_isos)

        # Apply strict right-censoring gate per country (trailing 2 - 6 weeks)
        agg = _apply_provisional_right_censoring_mask(
            agg, group_col="iso3", death_cols=["deaths_total", "deaths_65p", "deaths_85p"],
            recent_days_strict=21, recent_days_drop=45,
        )
        agg.to_parquet(path, index=False)
    return pd.read_parquet(path)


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
    """Fetch Eurostat weekly mortality for European NUTS-2 regions (2000-W01 .. latest)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_nuts2_weekly.parquet"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            chk = pd.read_parquet(path, columns=["time_str"])
            if str(chk["time_str"].min()) > "2005-W01":
                needs_refresh = True
        except Exception:
            needs_refresh = True
    if needs_refresh:
        chunks = [("2000-W01", "2007-W52"), ("2008-W01", "2015-W53"), ("2016-W01", None)]
        parts = []
        for s_wk, e_wk in chunks:
            url = f"{EUROSTAT_BASE}/demo_r_mwk2_ts?sex=T&sinceTimePeriod={s_wk}"
            if e_wk:
                url += f"&untilTimePeriod={e_wk}"
            logger.info("Fetching Eurostat demo_r_mwk2_ts chunk %s..%s...", s_wk, e_wk or "latest")
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            df_c = _decode_eurostat_jsonstat(r.json())
            df_c = df_c[(df_c["geo"].str.len() == 4) & (~df_c["geo"].str.endswith("ZZ"))].copy()
            parts.append(df_c)
        df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["geo", "time_str"])
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_eurostat_nuts3(force: bool = False) -> pd.DataFrame:
    """Fetch Eurostat weekly mortality for European NUTS-3 districts in 7 fast chunks (2000 - latest)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_nuts3_weekly.parquet"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            chk = pd.read_parquet(path, columns=["time_str"])
            if str(chk["time_str"].min()) > "2005-W01":
                needs_refresh = True
        except Exception:
            needs_refresh = True
    if needs_refresh:
        chunks = [
            ("2000-W01", "2003-W52"), ("2004-W01", "2007-W52"),
            ("2008-W01", "2011-W52"), ("2012-W01", "2015-W53"),
            ("2016-W01", "2019-W52"), ("2020-W01", "2023-W52"),
            ("2024-W01", None),
        ]
        parts = []
        for s_wk, e_wk in chunks:
            url = f"{EUROSTAT_BASE}/demo_r_mwk3_t?sinceTimePeriod={s_wk}"
            if e_wk:
                url += f"&untilTimePeriod={e_wk}"
            logger.info("Fetching Eurostat demo_r_mwk3_t chunk %s..%s...", s_wk, e_wk or "latest")
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            df_c = _decode_eurostat_jsonstat(r.json())
            df_c = df_c[(df_c["geo"].str.len() == 5) & (~df_c["geo"].str.endswith("ZZZ"))].copy()
            parts.append(df_c)
        df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["geo", "time_str"])
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_eurostat_age_weekly(force: bool = False) -> pd.DataFrame:
    """Fetch Eurostat age-stratified weekly deaths (demo_r_mwk_05, 2000 - latest) for TOTAL, AGE_65P, and AGE_85P."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_age_weekly.parquet"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            chk = pd.read_parquet(path, columns=["time_str"])
            if str(chk["time_str"].min()) > "2005-W01":
                needs_refresh = True
        except Exception:
            needs_refresh = True
    if needs_refresh:
        age_bands = ["TOTAL", "Y65-69", "Y70-74", "Y75-79", "Y80-84", "Y85-89", "Y_GE90"]
        age_q = "&".join(f"age={a}" for a in age_bands)
        chunks = [
            ("2000-W01", "2004-W53"), ("2005-W01", "2009-W53"),
            ("2010-W01", "2014-W52"), ("2015-W01", "2019-W52"),
            ("2020-W01", "2023-W52"), ("2024-W01", None),
        ]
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
    """Fetch and harmonize full 13-year US CDC/NCHS weekly state mortality (53 jurisdictions, 2014 - Dec 2026) with right-censoring mask."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "us_cdc_state_weekly.parquet"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            cached_chk = pd.read_parquet(path, columns=["year"])
            if int((cached_chk["year"] <= 2019).sum()) < 5000:
                logger.info("Cached US CDC file lacks 2014 - 2019 history (3yf8-kanr); auto-upgrading...")
                needs_refresh = True
        except Exception:
            needs_refresh = True

    if needs_refresh:
        logger.info("Fetching US CDC/NCHS weekly state mortality (3yf8-kanr 2014-2019 + r8kw-7aab 2020-2026)...")
        r0 = requests.get(
            CDC_3YF8_URL,
            params={
                "$select": "jurisdiction_of_occurrence,weekendingdate,allcause,influenza_and_pneumonia_j10",
                "$limit": 50000,
            },
            timeout=60,
        )
        r0.raise_for_status()
        df0 = pd.DataFrame(r0.json()).rename(
            columns={
                "jurisdiction_of_occurrence": "state",
                "weekendingdate": "end_date",
                "allcause": "deaths",
                "influenza_and_pneumonia_j10": "pi_deaths",
            }
        )
        df0["end_date"] = pd.to_datetime(df0["end_date"], errors="coerce")
        df0["deaths"] = pd.to_numeric(df0["deaths"], errors="coerce")
        df0["pi_deaths"] = pd.to_numeric(df0["pi_deaths"], errors="coerce").fillna(0.0)
        df0 = df0[df0["end_date"] < pd.Timestamp("2020-01-04")].copy()

        r2 = requests.get(
            CDC_R8KW_URL,
            params={
                "$where": "`group`='By Week'",
                "$select": "state,end_date,total_deaths,pneumonia_deaths,influenza_deaths",
                "$limit": 50000,
            },
            timeout=60,
        )
        r2.raise_for_status()
        df2 = pd.DataFrame(r2.json())
        df2["end_date"] = pd.to_datetime(df2["end_date"], errors="coerce")
        df2["deaths"] = pd.to_numeric(df2["total_deaths"], errors="coerce")
        pneu = pd.to_numeric(df2["pneumonia_deaths"], errors="coerce").fillna(0.0)
        flu = pd.to_numeric(df2["influenza_deaths"], errors="coerce").fillna(0.0)
        df2["pi_deaths"] = pneu + flu
        df2 = df2[["state", "end_date", "deaths", "pi_deaths"]].copy()

        comb = pd.concat([df0[["state", "end_date", "deaths", "pi_deaths"]], df2], ignore_index=True)
        comb = comb[comb["state"].isin(US_STATE_NAME_TO_CODE.keys())].dropna(subset=["end_date", "deaths"]).copy()
        comb["state_code"] = comb["state"].map(US_STATE_NAME_TO_CODE)
        comb["unit_id"] = "US-" + comb["state_code"]
        thu = comb["end_date"] - pd.Timedelta(days=2)
        iso = thu.dt.isocalendar()
        comb["year"] = iso["year"].astype(int)
        comb["week"] = iso["week"].astype(int)
        comb["time_key"] = [f"{y:04d}-W{w:02d}" for y, w in zip(comb["year"], comb["week"])]
        comb = comb.sort_values(["unit_id", "end_date"]).drop_duplicates(subset=["unit_id", "time_key"], keep="last").reset_index(drop=True)

        # Strict provisional right-censoring detection (CDC NCHS death certificates consolidate in ~2 - 3 weeks)
        max_dt = comb["end_date"].max()
        prov_flags = np.zeros(len(comb), dtype=bool)
        for _, idx_grp in comb.groupby("unit_id").groups.items():
            idx_arr = np.asarray(list(idx_grp), dtype=int)
            sub_d = comb.loc[idx_arr, "deaths"].to_numpy(dtype=float)
            sub_t = comb.loc[idx_arr, "end_date"].to_numpy()
            med4 = pd.Series(sub_d).shift(1).rolling(4, min_periods=2).median().to_numpy(dtype=float)
            for k_i, orig_i in enumerate(idx_arr):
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


def fetch_us_cdc_nhsn_respiratory_weekly(force: bool = False) -> pd.DataFrame:
    """Fetch live US CDC NHSN Weekly Hospital Respiratory Data (real Influenza, RSV, COVID-19 new hospital admissions by state)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "us_cdc_nhsn_hrd_weekly.parquet"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            chk = pd.read_parquet(path)
            if "schema_v2_real_adm" not in chk.columns:
                needs_refresh = True
        except Exception:
            needs_refresh = True
    if needs_refresh:
        logger.info("Fetching US CDC NHSN weekly state respiratory hospital admissions (real counts: ua7e-t2fy + mpgq-jmmr)...")
        sel = "jurisdiction,weekendingdate,totalconfflunewadm,totalconfrsvnewadm,totalconfc19newadm"
        parts = []
        for label, url in [("hist", CDC_NHSN_HIST_URL), ("prelim", CDC_NHSN_PRELIM_URL)]:
            try:
                r = requests.get(url, params={"$select": sel, "$limit": 50000}, timeout=60)
                r.raise_for_status()
                df_p = pd.DataFrame(r.json())
                if not df_p.empty:
                    df_p["prio"] = 2 if label == "prelim" else 1
                    parts.append(df_p)
            except Exception as exc:
                logger.warning("NHSN fetch warning (%s): %s", label, exc)
        if not parts:
            return pd.DataFrame(columns=["unit_id", "time_key", "flu_adm", "rsv_adm", "c19_adm", "resp_adm", "schema_v2_real_adm"])
        raw = pd.concat(parts, ignore_index=True)
        raw["end_date"] = pd.to_datetime(raw["weekendingdate"], errors="coerce")
        raw = raw.dropna(subset=["end_date", "jurisdiction"]).copy()
        for col in ("totalconfflunewadm", "totalconfrsvnewadm", "totalconfc19newadm"):
            raw[col] = pd.to_numeric(raw.get(col), errors="coerce").fillna(0.0).clip(lower=0.0)
        raw["jur"] = raw["jurisdiction"].astype(str).str.strip().str.upper()
        raw = raw[raw["jur"].str.len() == 2].copy()
        thu = raw["end_date"] - pd.Timedelta(days=2)
        iso = thu.dt.isocalendar()
        raw["time_key"] = [f"{int(y):04d}-W{int(w):02d}" for y, w in zip(iso["year"], iso["week"])]
        raw = raw.sort_values(["jur", "time_key", "prio"]).drop_duplicates(subset=["jur", "time_key"], keep="last")
        out = pd.DataFrame(
            {
                "unit_id": "US-" + raw["jur"],
                "time_key": raw["time_key"],
                "flu_adm": raw["totalconfflunewadm"],
                "rsv_adm": raw["totalconfrsvnewadm"],
                "c19_adm": raw["totalconfc19newadm"],
                # Use Influenza + 0.35 * RSV + 0.25 * COVID-19 (prioritizes acute winter Flu/RSV wave dynamics without reporting step-jumps)
                "resp_adm": raw["totalconfflunewadm"] + 0.35 * raw["totalconfrsvnewadm"] + 0.25 * raw["totalconfc19newadm"],
                "schema_v2_real_adm": 1,
            }
        )
        ny_rows = out[out["unit_id"] == "US-NY"].copy()
        if not ny_rows.empty:
            ny_rows["unit_id"] = "US-NYC"
            out = pd.concat([out, ny_rows], ignore_index=True)
        out = out.sort_values(["unit_id", "time_key"]).reset_index(drop=True)
        out.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_ecdc_erviss_weekly(force: bool = False) -> pd.DataFrame:
    """Fetch live ECDC ERVISS weekly European sentinel positivity & ILI/ARI consultation rates (through 2026-W51+)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "ecdc_erviss_weekly.parquet"
    if force or not path.exists():
        logger.info("Fetching ECDC ERVISS weekly sentinel positivity & ILI/ARI rates...")
        r_pos = requests.get(ECDC_ERVISS_POS_URL, timeout=45)
        r_pos.raise_for_status()
        df_pos = pd.read_csv(io.StringIO(r_pos.text), low_memory=False)
        df_pos["value"] = pd.to_numeric(df_pos["value"], errors="coerce")
        df_pos["iso3"] = df_pos["countryname"].map(ECDC_COUNTRY_TO_ISO3)
        df_pos = df_pos.dropna(subset=["iso3", "value"]).copy()
        p_sub = df_pos[(df_pos["indicator"] == "positivity") & (df_pos["age"].astype(str).str.lower() == "total")].copy()
        if p_sub.empty:
            p_sub = df_pos[df_pos["indicator"] == "positivity"].copy()
        piv_p = p_sub.pivot_table(index=["iso3", "yearweek"], columns="pathogen", values="value", aggfunc="mean").reset_index()
        pos_flu = pd.to_numeric(piv_p.get("Influenza", 0.0), errors="coerce").fillna(0.0)
        pos_rsv = pd.to_numeric(piv_p.get("RSV", 0.0), errors="coerce").fillna(0.0)
        pos_c19 = pd.to_numeric(piv_p.get("SARS-CoV-2", 0.0), errors="coerce").fillna(0.0)
        piv_p["pos_comp"] = np.clip((pos_flu + pos_rsv + 0.35 * pos_c19) / 100.0, 0.0, 1.5)
        pos_out = piv_p[["iso3", "yearweek", "pos_comp"]].rename(columns={"yearweek": "time_key"})

        r_ili = requests.get(ECDC_ERVISS_ILI_URL, timeout=45)
        r_ili.raise_for_status()
        df_ili = pd.read_csv(io.StringIO(r_ili.text), low_memory=False)
        df_ili["value"] = pd.to_numeric(df_ili["value"], errors="coerce")
        df_ili["iso3"] = df_ili["countryname"].map(ECDC_COUNTRY_TO_ISO3)
        df_ili = df_ili.dropna(subset=["iso3", "value"]).copy()
        i_sub = df_ili[df_ili["age"].astype(str).str.lower() == "total"].copy()
        piv_i = i_sub.pivot_table(index=["iso3", "yearweek"], columns="indicator", values="value", aggfunc="mean").reset_index()
        ili_col = pd.to_numeric(piv_i.get("ILIconsultationrate", np.nan), errors="coerce")
        ari_col = pd.to_numeric(piv_i.get("ARIconsultationrate", np.nan), errors="coerce")
        piv_i["ili_rate"] = ili_col
        piv_i["ari_rate"] = ari_col
        ili_out = piv_i[["iso3", "yearweek", "ili_rate", "ari_rate"]].rename(columns={"yearweek": "time_key"})

        out = pos_out.merge(ili_out, on=["iso3", "time_key"], how="outer")
        out = out[out["time_key"].astype(str).str.match(r"^\d{4}-W(0[1-9]|[1-4]\d|5[0-3])$")].copy()
        out = out.sort_values(["iso3", "time_key"]).reset_index(drop=True)
        out.to_parquet(path, index=False)
    return pd.read_parquet(path)


def fetch_who_flunet_global(force: bool = False) -> pd.DataFrame:
    """Fetch WHO FluNet global weekly Influenza + RSV surveillance (190 countries, 2000 - 2026)."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "who_flunet_weekly.parquet"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            chk = pd.read_parquet(path, columns=["ISO_YEAR"])
            if int(chk["ISO_YEAR"].min()) > 2005:
                needs_refresh = True
        except Exception:
            needs_refresh = True
    if needs_refresh:
        logger.info("Fetching WHO FluNet global weekly respiratory surveillance (2000 - 2026)...")
        parts = []
        for y0, y1 in [(2000, 2004), (2005, 2009), (2010, 2014), (2015, 2017), (2018, 2020), (2021, 2023), (2024, 2026)]:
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


def snap_to_synoptic_cell(lat: float, lon: float, step_deg: float = 1.5) -> Tuple[float, float]:
    """Snap geographic coordinates to a shared synoptic MERRA-2 grid cell (1.5 deg default)."""
    return (round(round(float(lat) / step_deg) * step_deg, 1), round(round(float(lon) / step_deg) * step_deg, 1))


def _fetch_one_nasa_power_cell(cell: Tuple[float, float], end_ymd: str, force: bool = False) -> Tuple[Tuple[float, float], Optional[pd.DataFrame]]:
    clat, clon = cell
    out_p = NASA_POWER_DAILY_DIR / f"{clat:.1f}_{clon:.1f}.parquet"
    if out_p.exists() and not force:
        try:
            df = pd.read_parquet(out_p)
            if len(df) >= 8500 and str(df["date"].min()) <= "2000-01-15":
                return cell, df
        except Exception:
            pass
    try:
        r = requests.get(
            NASA_POWER_DAILY_URL,
            params={
                "parameters": "T2M,T2M_MIN,T2M_MAX,QV2M,WS10M,PRECTOTCORR",
                "community": "SB",
                "latitude": clat,
                "longitude": clon,
                "start": "20000101",
                "end": end_ymd,
                "format": "JSON",
            },
            timeout=45,
        )
        if r.status_code != 200:
            return cell, None
        param = (r.json().get("properties") or {}).get("parameter") or {}
        if "T2M" not in param or "QV2M" not in param:
            return cell, None
        keys = sorted(param["T2M"].keys())
        dates = [f"{k[:4]}-{k[4:6]}-{k[6:8]}" for k in keys]
        df = pd.DataFrame(
            {
                "date": dates,
                "tavg_nasa": [np.nan if float(param["T2M"][k]) <= -900.0 else float(param["T2M"][k]) for k in keys],
                "tmin_nasa": [np.nan if float(param.get("T2M_MIN", {}).get(k, -999.0)) <= -900.0 else float(param["T2M_MIN"][k]) for k in keys],
                "tmax_nasa": [np.nan if float(param.get("T2M_MAX", {}).get(k, -999.0)) <= -900.0 else float(param["T2M_MAX"][k]) for k in keys],
                "qv2m_nasa": [np.nan if float(param["QV2M"][k]) <= -900.0 else float(param["QV2M"][k]) for k in keys],
                "wspd_nasa": [np.nan if float(param.get("WS10M", {}).get(k, -999.0)) <= -900.0 else float(param["WS10M"][k]) * 3.6 for k in keys],
                "prcp_nasa": [np.nan if float(param.get("PRECTOTCORR", {}).get(k, -999.0)) <= -900.0 else float(param["PRECTOTCORR"][k]) for k in keys],
            }
        )
        df = df.dropna(subset=["tavg_nasa"]).reset_index(drop=True)
        if len(df) >= 2000:
            df.to_parquet(out_p, index=False)
            return cell, df
    except Exception:
        pass
    return cell, None


def sync_nasa_power_synoptic_grid(
    cells: List[Tuple[float, float]],
    max_workers: int = 12,
    force: bool = False,
) -> Dict[Tuple[float, float], pd.DataFrame]:
    """Download & cache uninterrupted 2015 - latest NASA POWER MERRA-2 daily meteorology + Specific Humidity QV2M (g/kg)."""
    _ensure_dirs()
    unique_cells = sorted(set(cells))
    end_ymd = pd.Timestamp.utcnow().strftime("%Y%m%d")
    out: Dict[Tuple[float, float], pd.DataFrame] = {}
    need_dl = []
    for c in unique_cells:
        p = NASA_POWER_DAILY_DIR / f"{c[0]:.1f}_{c[1]:.1f}.parquet"
        if p.exists() and not force:
            try:
                df_c = pd.read_parquet(p)
                if len(df_c) >= 8500 and str(df_c["date"].min()) <= "2000-01-15":
                    out[c] = df_c
                    continue
            except Exception:
                pass
        need_dl.append(c)
    if need_dl:
        logger.info("Fetching %d unique 1.5-deg NASA POWER MERRA-2 daily cells (2000 - %s)...", len(need_dl), end_ymd)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_fetch_one_nasa_power_cell, c, end_ymd, force): c for c in need_dl}
            for fut in as_completed(futs):
                c, df = fut.result()
                if df is not None:
                    out[c] = df
    logger.info("NASA POWER MERRA-2 synoptic grid ready: %d / %d cells cached.", len(out), len(unique_cells))
    return out


def load_station_daily_weather(
    sid: str,
    start_date: str = "2000-01-01",
    end_date: str = "2027-01-15",
    elev_m: float = 50.0,
    nasa_df: Optional[pd.DataFrame] = None,
    recent_stitch: Optional[Dict[str, Any]] = None,
) -> Optional[pd.DataFrame]:
    """Load Meteostat WMO station daily data fused seamlessly with bias-corrected NASA POWER MERRA-2 (incl. QV2M) and Open-Meteo."""
    p = METEOSTAT_DAILY_DIR / f"{sid}.csv.gz"
    st_df: Optional[pd.DataFrame] = None
    if p.exists():
        try:
            cols = ["date", "tavg", "tmin", "tmax", "prcp", "snow", "wdir", "wspd", "wpgt", "pres", "tsun"]
            d = pd.read_csv(p, compression="gzip", header=None, names=cols, usecols=["date", "tavg", "tmin", "tmax", "prcp", "wspd"])
            d = d[(d["date"] >= start_date) & (d["date"] <= end_date)].copy()
            for c in ("tavg", "tmin", "tmax", "prcp", "wspd"):
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d["tavg"] = d["tavg"].fillna(0.5 * (d["tmin"] + d["tmax"]))
            d["tmin"] = d["tmin"].fillna(d["tavg"] - 4.0)
            d["tmax"] = d["tmax"].fillna(d["tavg"] + 4.0)
            d = d.dropna(subset=["tavg"]).sort_values("date").drop_duplicates("date")
            if len(d) >= 500:
                st_df = d
        except Exception:
            st_df = None

    if nasa_df is not None and len(nasa_df) >= 1200:
        n_df = nasa_df[(nasa_df["date"] >= start_date) & (nasa_df["date"] <= end_date)].copy()
        n_df = n_df.sort_values("date").drop_duplicates("date")
        if st_df is not None:
            merged = n_df.merge(st_df, on="date", how="outer").sort_values("date").reset_index(drop=True)
            # Monthly additive bias correction so NASA gap-fills match station elevation/microclimate seamlessly
            ov = merged["tavg"].notna() & merged["tavg_nasa"].notna()
            if int(ov.sum()) >= 120:
                mo_all = pd.to_datetime(merged["date"]).dt.month
                b_avg_map = (merged.loc[ov, "tavg"] - merged.loc[ov, "tavg_nasa"]).groupby(mo_all[ov]).median().to_dict()
                b_min_map = (merged.loc[ov, "tmin"] - merged.loc[ov, "tmin_nasa"]).groupby(mo_all[ov]).median().to_dict()
                b_max_map = (merged.loc[ov, "tmax"] - merged.loc[ov, "tmax_nasa"]).groupby(mo_all[ov]).median().to_dict()
                g_avg = float(np.median(merged.loc[ov, "tavg"] - merged.loc[ov, "tavg_nasa"]))
                g_min = float(np.median(merged.loc[ov, "tmin"] - merged.loc[ov, "tmin_nasa"]))
                g_max = float(np.median(merged.loc[ov, "tmax"] - merged.loc[ov, "tmax_nasa"]))
                ba = mo_all.map(b_avg_map).fillna(g_avg).to_numpy(dtype=float)
                bn = mo_all.map(b_min_map).fillna(g_min).to_numpy(dtype=float)
                bx = mo_all.map(b_max_map).fillna(g_max).to_numpy(dtype=float)
            else:
                ba = bn = bx = np.zeros(len(merged), dtype=float)
            df = pd.DataFrame(
                {
                    "date": merged["date"],
                    "tavg": merged["tavg"].fillna(merged["tavg_nasa"] + ba),
                    "tmin": merged["tmin"].fillna(merged["tmin_nasa"] + bn),
                    "tmax": merged["tmax"].fillna(merged["tmax_nasa"] + bx),
                    "prcp": merged["prcp"].fillna(merged["prcp_nasa"]).fillna(0.0).clip(lower=0.0),
                    "wspd": merged["wspd"].fillna(merged["wspd_nasa"]).fillna(10.0).clip(lower=0.0),
                    "qv2m": merged["qv2m_nasa"].interpolate(limit=5).ffill().bfill().fillna(5.5).clip(lower=0.05, upper=35.0),
                }
            )
        else:
            df = pd.DataFrame(
                {
                    "date": n_df["date"],
                    "tavg": n_df["tavg_nasa"],
                    "tmin": n_df["tmin_nasa"].fillna(n_df["tavg_nasa"] - 4.0),
                    "tmax": n_df["tmax_nasa"].fillna(n_df["tavg_nasa"] + 4.0),
                    "prcp": n_df["prcp_nasa"].fillna(0.0).clip(lower=0.0),
                    "wspd": n_df["wspd_nasa"].fillna(10.0).clip(lower=0.0),
                    "qv2m": n_df["qv2m_nasa"].interpolate(limit=5).ffill().bfill().fillna(5.5).clip(lower=0.05, upper=35.0),
                }
            )
    elif st_df is not None and len(st_df) >= 1200:
        # Fallback if NASA cell missing: estimate QV2M roughly from Tmin saturation proxy (Tdew ~ Tmin - 1 C)
        st_df["prcp"] = st_df["prcp"].fillna(0.0).clip(lower=0.0)
        st_df["wspd"] = st_df["wspd"].fillna(10.0).clip(lower=0.0)
        st_df["qv2m"] = dewpoint_to_qv2m_gkg(st_df["tmin"].to_numpy(dtype=float) - 1.0, elev_m=elev_m)
        df = st_df[["date", "tavg", "tmin", "tmax", "prcp", "wspd", "qv2m"]].copy()
    else:
        return None

    df = df.dropna(subset=["tavg"]).sort_values("date").drop_duplicates("date")
    if recent_stitch and recent_stitch.get("time"):
        max_m = str(df["date"].max())
        tdew_list = recent_stitch.get("dew_point_2m_mean")
        tavg_s = pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_mean")), errors="coerce")
        tmin_s = pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_min")), errors="coerce")
        tmax_s = pd.to_numeric(pd.Series(recent_stitch.get("temperature_2m_max")), errors="coerce")
        if tdew_list is not None:
            td_s = pd.to_numeric(pd.Series(tdew_list), errors="coerce").fillna(tmin_s - 1.0)
        else:
            td_s = tmin_s.fillna(tavg_s - 4.0) - 1.0
        qv_rec = dewpoint_to_qv2m_gkg(td_s.to_numpy(dtype=float), elev_m=elev_m)
        rec_df = pd.DataFrame(
            {
                "date": recent_stitch["time"],
                "tavg": tavg_s,
                "tmin": tmin_s.fillna(tavg_s - 4.0),
                "tmax": tmax_s.fillna(tavg_s + 4.0),
                "prcp": pd.to_numeric(pd.Series(recent_stitch.get("precipitation_sum")), errors="coerce").fillna(0.0).clip(lower=0.0),
                "wspd": pd.to_numeric(pd.Series(recent_stitch.get("wind_speed_10m_max")), errors="coerce").fillna(10.0).clip(lower=0.0),
                "qv2m": qv_rec,
            }
        )
        rec_df = rec_df[(rec_df["date"] > max_m) & rec_df["tavg"].notna()].copy()
        if not rec_df.empty:
            df = pd.concat([df, rec_df], ignore_index=True).sort_values("date").drop_duplicates("date")
    if len(df) < 1200:
        return None
    return df.reset_index(drop=True)


def fetch_openmeteo_recent_and_forecast_batch(
    coords: List[Tuple[str, float, float]],
    past_days: int = 92,
    forecast_days: int = 14,
    chunk_size: int = 45,
    force: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache recent 92d + live 14d operational NWP weather (including dew_point_2m_mean for QV2M) from Open-Meteo."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "openmeteo_recent_106d.json"
    cached: Dict[str, Dict[str, Any]] = {}
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    # Auto-invalidate cached items missing dew_point_2m_mean
    missing = [c for c in coords if (c[0] not in cached) or ("dew_point_2m_mean" not in cached[c[0]])]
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
                        "daily": "temperature_2m_min,temperature_2m_max,temperature_2m_mean,dew_point_2m_mean,precipitation_sum,wind_speed_10m_max",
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
                        cached[rid] = daily
            except Exception:
                continue
        path.write_text(json.dumps(cached), encoding="utf-8")
    return cached


def fetch_openmeteo_ecmwf_ensemble_batch(
    coords: List[Tuple[str, float, float]],
    past_days: int = 14,
    forecast_days: int = 14,
    chunk_size: int = 15,
    force: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache 51-member ECMWF IFS 0.25 deg ensemble (Tmean, Tmin, Tdew for QV2M) for compound uncertainty propagation."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "ecmwf_51m_ensemble.json"
    cached: Dict[str, Dict[str, Any]] = {}
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    # Auto-invalidate cached items missing 51-member dew point
    missing = [c for c in coords if (c[0] not in cached) or ("tdew_members" not in cached[c[0]])]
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
                        "daily": "temperature_2m_min,temperature_2m_mean,dew_point_2m_mean",
                        "models": "ecmwf_ifs025",
                        "past_days": past_days,
                        "forecast_days": forecast_days,
                        "timezone": "UTC",
                    },
                    timeout=35,
                )
                if r.status_code != 200:
                    continue
                js = r.json()
                items = js if isinstance(js, list) else [js]
                for (rid, _, _), item in zip(chunk, items):
                    daily = item.get("daily") or {}
                    if daily.get("time"):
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
                        m_tdew = [
                            daily[k]
                            for k in sorted(daily.keys())
                            if k == "dew_point_2m_mean" or k.startswith("dew_point_2m_mean_member")
                        ]
                        cached[rid] = {
                            "time": daily["time"],
                            "n_members": len(m_tmean),
                            "tmean_members": m_tmean,
                            "tmin_members": m_tmin,
                            "tdew_members": m_tdew,
                        }
            except Exception:
                continue
        path.write_text(json.dumps(cached), encoding="utf-8")
    return cached


def fetch_eurostat_subnational_demography(force: bool = False) -> Dict[str, float]:
    """Fetch official Eurostat 1-Jan sub-national % population >= 65y (demo_r_pjangrp3) for NUTS-2 and NUTS-3 regions."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "eurostat_subnational_demography.json"
    needs_refresh = force or (not path.exists())
    if not needs_refresh:
        try:
            chk = json.loads(path.read_text(encoding="utf-8"))
            if len(chk) < 500:
                needs_refresh = True
        except Exception:
            needs_refresh = True
    if needs_refresh:
        logger.info("Fetching Eurostat demo_r_pjangrp3 sub-national elderly demography (5-year bands Y65-69 .. Y_GE90)...")
        age_bands = ["TOTAL", "Y65-69", "Y70-74", "Y75-79", "Y80-84", "Y85-89", "Y_GE90"]
        age_q = "&".join(f"age={a}" for a in age_bands)
        url = f"{EUROSTAT_BASE}/demo_r_pjangrp3?sex=T&unit=NR&sinceTimePeriod=2022&{age_q}"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        df = _decode_eurostat_jsonstat(r.json(), extra_dim="age")
        piv = df.pivot_table(index=["geo", "time_str"], columns="age", values="deaths", aggfunc="last").reset_index()
        if "TOTAL" not in piv.columns:
            path.write_text("{}", encoding="utf-8")
            return {}
        elder_cols = [c for c in ["Y65-69", "Y70-74", "Y75-79", "Y80-84", "Y85-89", "Y_GE90"] if c in piv.columns]
        piv["Y_GE65"] = piv[elder_cols].sum(axis=1, min_count=4)
        piv = piv.dropna(subset=["TOTAL", "Y_GE65"]).copy()
        piv = piv[piv["TOTAL"] > 0].sort_values(["geo", "time_str"]).drop_duplicates("geo", keep="last")
        piv["elderly_pct"] = (100.0 * piv["Y_GE65"] / piv["TOTAL"]).clip(5.0, 48.0)
        out = {str(g): round(float(v), 2) for g, v in zip(piv["geo"], piv["elderly_pct"])}
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def compute_canadian_province_elderly_index(statcan_df: pd.DataFrame, national_elderly_pct: float = 19.3) -> Dict[str, float]:
    """Compute strictly pre-holdout (< 2023-10-01) Canadian provincial elderly vulnerability index from StatCan 13-10-0768."""
    sub = statcan_df[(statcan_df["unit_id"].str.startswith("CA-")) & (statcan_df["end_date"] < pd.Timestamp("2023-10-01"))].copy()
    sub = sub.dropna(subset=["deaths", "deaths_65p"])
    if sub.empty:
        return {}
    grp = sub.groupby("unit_id").apply(
        lambda g: float(g["deaths_65p"].sum()) / max(float(g["deaths"].sum()), 1.0),
        include_groups=False,
    )
    mean_share = float(grp.mean()) if len(grp) else 0.80
    return {
        str(uid): round(float(np.clip(national_elderly_pct * (val / max(mean_share, 0.2)), 12.0, 28.0)), 2)
        for uid, val in grp.items()
    }


def fetch_noaa_gfsmex_archived_nwp(
    start_ts: str = "2023-09-01T00:00Z",
    end_ts: str = "2026-12-22T00:00Z",
    station_map: Optional[Dict[str, str]] = None,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch archived operational NOAA NCEP GFS-MEX 00 UTC forecasts (all daily leads D+1..D+8) across US jurisdictions."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "noaa_gfsmex_archived_nwp.parquet"
    st_map = station_map or NOAA_GFSMEX_US_53_STATIONS
    existing_df = pd.DataFrame()
    done_ids: set = set()
    if path.exists() and not force:
        try:
            existing_df = pd.read_parquet(path)
            if not existing_df.empty and "unit_id" in existing_df.columns:
                for uid_k, g_u in existing_df.groupby("unit_id"):
                    leads_u = set(g_u["lead_d"].unique())
                    if {1, 2, 3, 4, 5, 6, 7, 8}.issubset(leads_u) and str(g_u["date"].min()) <= "2023-09-15":
                        done_ids.add(str(uid_k))
        except Exception:
            existing_df = pd.DataFrame()
            done_ids = set()

    missing = [(uid, st) for uid, st in sorted(st_map.items()) if uid not in done_ids]
    new_parts: List[pd.DataFrame] = []
    if missing:
        logger.info("Fetching archived operational NOAA GFS-MEX (D+1..D+8) for %d US jurisdictions...", len(missing))
        for idx, (uid, st_code) in enumerate(missing):
            if idx > 0:
                time.sleep(1.7)
            txt = None
            for attempt in range(4):
                try:
                    r = requests.get(
                        IEM_MOS_URL,
                        params={"station": st_code, "model": "MEX", "sts": start_ts, "ets": end_ts, "format": "csv"},
                        timeout=45,
                    )
                    if r.status_code == 200 and len(r.text) > 400 and "Too many requests" not in r.text[:120]:
                        txt = r.text
                        break
                    time.sleep(3.5 * (attempt + 1))
                except Exception:
                    time.sleep(2.5 * (attempt + 1))
            if not txt:
                logger.warning("NOAA GFS-MEX skipped %s (%s)", uid, st_code)
                continue
            try:
                raw = pd.read_csv(io.StringIO(txt), usecols=["runtime", "ftime", "n_x", "tmp", "dpt"], low_memory=False)
                raw["runtime_dt"] = pd.to_datetime(raw["runtime"], errors="coerce")
                raw["ftime_dt"] = pd.to_datetime(raw["ftime"], errors="coerce")
                raw = raw.dropna(subset=["runtime_dt", "ftime_dt"]).copy()
                raw = raw[raw["runtime_dt"].dt.hour == 0].copy()
                raw["lead_d"] = np.round((raw["ftime_dt"] - raw["runtime_dt"]).dt.total_seconds() / 86400.0).astype(int)
                raw = raw[raw["lead_d"].isin([1, 2, 3, 4, 5, 6, 7, 8])].copy()
                raw["date"] = raw["ftime_dt"].dt.strftime("%Y-%m-%d")
                for c in ("n_x", "tmp", "dpt"):
                    raw[c] = (pd.to_numeric(raw[c], errors="coerce") - 32.0) * (5.0 / 9.0)
                agg = raw.groupby(["date", "lead_d"], as_index=False).agg(
                    tavg=("tmp", "mean"),
                    tmin_nx=("n_x", "min"),
                    tmin_tmp=("tmp", "min"),
                    tdew=("dpt", "mean"),
                )
                agg["tmin"] = agg["tmin_nx"].fillna(agg["tmin_tmp"]).fillna(agg["tavg"] - 4.0)
                agg["tavg"] = agg["tavg"].fillna(agg["tmin"] + 4.0)
                agg["qv2m"] = dewpoint_to_qv2m_gkg(agg["tdew"].fillna(agg["tmin"] - 1.0).to_numpy(dtype=float), elev_m=80.0)
                agg["unit_id"] = str(uid)
                agg["station"] = str(st_code)
                new_parts.append(agg[["unit_id", "station", "date", "lead_d", "tavg", "tmin", "qv2m"]])
                if len(new_parts) % 12 == 0:
                    comb_i = pd.concat([existing_df] + new_parts, ignore_index=True) if not existing_df.empty else pd.concat(new_parts, ignore_index=True)
                    comb_i = comb_i.drop_duplicates(subset=["unit_id", "date", "lead_d"], keep="last").sort_values(["unit_id", "lead_d", "date"]).reset_index(drop=True)
                    comb_i.to_parquet(path, index=False)
            except Exception as exc:
                logger.warning("NOAA GFS-MEX parse error for %s (%s): %s", uid, st_code, exc)

    if new_parts:
        comb = pd.concat([existing_df] + new_parts, ignore_index=True) if not existing_df.empty else pd.concat(new_parts, ignore_index=True)
        comb = comb.drop_duplicates(subset=["unit_id", "date", "lead_d"], keep="last").sort_values(["unit_id", "lead_d", "date"]).reset_index(drop=True)
        comb.to_parquet(path, index=False)
        return comb
    return existing_df


def fetch_noaa_gfsmex_daily_localday(
    start_ts: str = "2023-09-01T00:00Z",
    end_ts: str = "2026-12-22T00:00Z",
    station_map: Optional[Dict[str, str]] = None,
    force: bool = False,
) -> pd.DataFrame:
    """Archived operational NOAA NCEP GFS-MEX 00 UTC MOS guidance converted to local-day daily forecasts.

    MEX projections from a 00 UTC run on calendar date R are valid every 12 h from +24 h to +192 h. In all US time
    zones 12 UTC falls in the local night (minimum) and 00 UTC in the local late afternoon or evening (maximum).
    Local day D = R + L (lead L = 1..7) therefore takes Tmin = n_x at +(12 + 24 L) h and Tmax = n_x at +(24 + 24 L) h.
    Day R itself has no minimum projection and is not used. Daily mean temperature is (Tmax + Tmin) / 2 and dew
    point is the mean of the two synoptic values. Raw MOS rows are cached so the construction is auditable.

    Returns columns: unit_id, station, run_date, date (valid local day), lead_d, tavg, tmin, tmax, qv2m.
    """
    _ensure_dirs()
    raw_path = GLOBAL_CACHE_DIR / "noaa_gfsmex_raw_mos_00z.parquet"
    out_path = GLOBAL_CACHE_DIR / "noaa_gfsmex_daily_localday.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    st_map = station_map or NOAA_GFSMEX_US_53_STATIONS
    raw_parts: List[pd.DataFrame] = []
    have: set = set()
    if raw_path.exists():
        raw_prev = pd.read_parquet(raw_path)
        have = set(raw_prev["unit_id"].unique())
        raw_parts.append(raw_prev)
    missing = [(uid, st) for uid, st in sorted(st_map.items()) if uid not in have]
    for idx, (uid, st_code) in enumerate(missing):
        if idx > 0:
            time.sleep(1.7)
        txt = None
        for attempt in range(4):
            try:
                r = requests.get(
                    IEM_MOS_URL,
                    params={"station": st_code, "model": "MEX", "sts": start_ts, "ets": end_ts, "format": "csv"},
                    timeout=60,
                )
                if r.status_code == 200 and len(r.text) > 400 and "Too many requests" not in r.text[:120]:
                    txt = r.text
                    break
                time.sleep(3.5 * (attempt + 1))
            except Exception:
                time.sleep(2.5 * (attempt + 1))
        if not txt:
            logger.warning("NOAA GFS-MEX raw fetch skipped %s (%s)", uid, st_code)
            continue
        try:
            raw = pd.read_csv(io.StringIO(txt), usecols=["runtime", "ftime", "n_x", "tmp", "dpt"], low_memory=False)
        except Exception as exc:
            logger.warning("NOAA GFS-MEX raw parse error %s: %s", uid, exc)
            continue
        raw["unit_id"] = str(uid)
        raw["station"] = str(st_code)
        raw_parts.append(raw)
    if not raw_parts:
        return pd.DataFrame()
    raw_all = pd.concat(raw_parts, ignore_index=True).drop_duplicates(subset=["unit_id", "runtime", "ftime"], keep="last")
    raw_all.to_parquet(raw_path, index=False)

    df = raw_all.copy()
    df["runtime_dt"] = pd.to_datetime(df["runtime"], errors="coerce")
    df["ftime_dt"] = pd.to_datetime(df["ftime"], errors="coerce")
    df = df.dropna(subset=["runtime_dt", "ftime_dt"])
    df = df[df["runtime_dt"].dt.hour == 0].copy()
    df["h"] = ((df["ftime_dt"] - df["runtime_dt"]).dt.total_seconds() / 3600.0).round().astype(int)
    for c in ("n_x", "tmp", "dpt"):
        df[c] = (pd.to_numeric(df[c], errors="coerce") - 32.0) * (5.0 / 9.0)
    df["run_date"] = df["runtime_dt"].dt.normalize()
    df = df.drop_duplicates(subset=["unit_id", "run_date", "h"], keep="last")
    df["tx"] = df["n_x"].where(np.isfinite(df["n_x"]), df["tmp"])
    mn = df[(df["h"] % 24 == 12) & (df["h"] >= 36)].copy()
    mn["lead_d"] = (mn["h"] - 12) // 24
    mx = df[(df["h"] % 24 == 0) & (df["h"] >= 48)].copy()
    mx["lead_d"] = (mx["h"] - 24) // 24
    out = mn[["unit_id", "station", "run_date", "lead_d", "tx", "dpt"]].rename(columns={"tx": "tmin", "dpt": "dpt_min"}).merge(
        mx[["unit_id", "run_date", "lead_d", "tx", "dpt"]].rename(columns={"tx": "tmax", "dpt": "dpt_max"}),
        on=["unit_id", "run_date", "lead_d"], how="inner",
    )
    out = out[out["lead_d"].between(1, 7)].dropna(subset=["tmin", "tmax"]).copy()
    out["date"] = out["run_date"] + pd.to_timedelta(out["lead_d"], unit="D")
    out["tavg"] = 0.5 * (out["tmin"] + out["tmax"])
    tdew = out[["dpt_min", "dpt_max"]].mean(axis=1).fillna(out["tmin"] - 1.0)
    out["qv2m"] = dewpoint_to_qv2m_gkg(tdew.to_numpy(dtype=float), elev_m=80.0)
    out["lead_d"] = out["lead_d"].astype(int)
    out["run_date"] = out["run_date"].dt.strftime("%Y-%m-%d")
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out = out[["unit_id", "station", "run_date", "date", "lead_d", "tavg", "tmin", "tmax", "qv2m"]]
    out = out.sort_values(["unit_id", "lead_d", "date"]).reset_index(drop=True)
    out.to_parquet(out_path, index=False)
    logger.info("GFS-MEX local-day daily forecasts: %d rows across %d jurisdictions.", len(out), out["unit_id"].nunique())
    return out


def fetch_us_census_state_elderly_share(force: bool = False) -> Dict[str, float]:
    """Fetch official pre-holdout (2022) US Census resident population share aged >= 65 years by state."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "us_census_elderly_share.json"
    if force or not path.exists():
        logger.info("Fetching official US Census Bureau 2022 state population age structure...")
        r = requests.get(US_CENSUS_AGE_CSV_URL, timeout=45)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), low_memory=False)
        df = df[(df["SUMLEV"] == 40) & (df["SEX"] == 0)].copy()
        df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
        df["POP"] = pd.to_numeric(df["POPEST2022_CIV"], errors="coerce")
        out: Dict[str, float] = {}
        for name, grp in df.groupby("NAME"):
            code = US_STATE_NAME_TO_CODE.get(str(name).strip())
            if not code:
                continue
            tot = float(grp.loc[grp["AGE"] == 999, "POP"].sum())
            p65 = float(grp.loc[(grp["AGE"] >= 65) & (grp["AGE"] < 999), "POP"].sum())
            if tot > 0 and p65 > 0:
                out[f"US-{code}"] = round(100.0 * p65 / tot, 2)
        if "US-NY" in out:
            out["US-NYC"] = out["US-NY"]
        # Puerto Rico official 2022 share from World Bank (PRI)
        wb = fetch_worldbank_demography(force=False)
        out["US-PR"] = round(float((wb.get("PRI") or {}).get("elderly_pct", 22.8)), 2)
        path.write_text(json.dumps(dict(sorted(out.items())), indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_statcan_provincial_elderly_share(force: bool = False) -> Dict[str, float]:
    """Fetch official pre-holdout (2022) Statistics Canada Table 17-10-0005-01 resident population share >= 65 years."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "statcan_provincial_elderly_share.json"
    if force or not path.exists():
        logger.info("Fetching official Statistics Canada 17-10-0005-01 (2022) provincial population age structure...")
        r = requests.get(STATCAN_POP_AGE_ZIP_URL, timeout=60)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv") and "MetaData" not in n][0]
            df = pd.read_csv(zf.open(csv_name), low_memory=False, usecols=["REF_DATE", "GEO", "Gender", "Age group", "VALUE"])
        df["REF_DATE"] = pd.to_numeric(df["REF_DATE"], errors="coerce")
        df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
        df = df[(df["REF_DATE"] == 2022) & (df["Gender"].astype(str).str.contains("Total|Both", case=False, na=False))].copy()
        out: Dict[str, float] = {}
        for prov_name, pcode in CA_PROVINCE_NAME_TO_CODE.items():
            grp = df[df["GEO"].astype(str).str.strip() == prov_name]
            tot_r = grp[grp["Age group"].astype(str).str.strip().str.lower() == "all ages"]["VALUE"]
            p65_r = grp[grp["Age group"].astype(str).str.strip().str.lower().isin({"65 years and older", "65 years and over"})]["VALUE"]
            if not tot_r.empty and not p65_r.empty and float(tot_r.iloc[0]) > 0:
                out[f"CA-{pcode}"] = round(100.0 * float(p65_r.iloc[0]) / float(tot_r.iloc[0]), 2)
        path.write_text(json.dumps(dict(sorted(out.items())), indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


# Backwards-compatible alias pointing directly to official Census resident shares
fetch_us_cdc_state_elderly_index = fetch_us_census_state_elderly_share


def fetch_openmeteo_previous_runs_nwp(
    coords: List[Tuple[str, float, float, float]],
    start_date: str = "2023-10-01",
    end_date: str = "2026-12-20",
    chunk_size: int = 6,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch and cache REAL archived operational NWP forecast runs (D+0, D+1, D+3, D+5, D+7) from Open-Meteo Previous-Runs API."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "openmeteo_previous_runs_nwp.parquet"
    existing_df = pd.DataFrame()
    done_ids: set = set()
    if path.exists() and not force:
        try:
            existing_df = pd.read_parquet(path)
            if not existing_df.empty and "unit_id" in existing_df.columns:
                done_ids = set(existing_df["unit_id"].unique())
        except Exception:
            existing_df = pd.DataFrame()
            done_ids = set()

    missing = [c for c in coords if c[0] not in done_ids]
    new_parts: List[pd.DataFrame] = []
    if missing:
        logger.info("Fetching REAL archived operational NWP runs (D+0..D+7) for %d locations...", len(missing))
        hourly_vars = (
            "temperature_2m,temperature_2m_previous_day1,temperature_2m_previous_day3,"
            "temperature_2m_previous_day5,temperature_2m_previous_day7,"
            "dew_point_2m,dew_point_2m_previous_day3,dew_point_2m_previous_day7"
        )
        for i in range(0, len(missing), chunk_size):
            chunk = missing[i : i + chunk_size]
            lats = ",".join(f"{c[1]:.3f}" for c in chunk)
            lons = ",".join(f"{c[2]:.3f}" for c in chunk)
            js = None
            for attempt in range(3):
                try:
                    r = requests.get(
                        OPENMETEO_PREV_RUNS_URL,
                        params={
                            "latitude": lats,
                            "longitude": lons,
                            "start_date": start_date,
                            "end_date": end_date,
                            "hourly": hourly_vars,
                            "timezone": "UTC",
                        },
                        timeout=45,
                    )
                    if r.status_code == 200:
                        js = r.json()
                        break
                    if r.status_code == 429:
                        time.sleep(1.5 * (attempt + 1))
                except Exception:
                    time.sleep(0.8 * (attempt + 1))
            if js is None:
                continue
            items = js if isinstance(js, list) else [js]
            for (uid, _, _, elev_m), item in zip(chunk, items):
                hr = item.get("hourly") or {}
                times = hr.get("time")
                if not times:
                    continue
                df_h = pd.DataFrame({"date": [t[:10] for t in times]})
                for col_src, col_dst in [
                    ("temperature_2m", "t0"),
                    ("temperature_2m_previous_day1", "t1"),
                    ("temperature_2m_previous_day3", "t3"),
                    ("temperature_2m_previous_day5", "t5"),
                    ("temperature_2m_previous_day7", "t7"),
                    ("dew_point_2m", "td0"),
                    ("dew_point_2m_previous_day3", "td3"),
                    ("dew_point_2m_previous_day7", "td7"),
                ]:
                    vals = hr.get(col_src)
                    df_h[col_dst] = pd.to_numeric(pd.Series(vals), errors="coerce") if vals is not None else np.nan
                agg = df_h.groupby("date", as_index=False).agg(
                    tavg_d0=("t0", "mean"), tmin_d0=("t0", "min"),
                    tavg_d1=("t1", "mean"), tmin_d1=("t1", "min"),
                    tavg_d3=("t3", "mean"), tmin_d3=("t3", "min"),
                    tavg_d5=("t5", "mean"), tmin_d5=("t5", "min"),
                    tavg_d7=("t7", "mean"), tmin_d7=("t7", "min"),
                    td_d0=("td0", "mean"), td_d3=("td3", "mean"), td_d7=("td7", "mean"),
                )
                agg["qv2m_d0"] = dewpoint_to_qv2m_gkg(agg["td_d0"].fillna(agg["tmin_d0"] - 1.0).to_numpy(dtype=float), elev_m=elev_m)
                agg["qv2m_d3"] = dewpoint_to_qv2m_gkg(agg["td_d3"].fillna(agg["tmin_d3"] - 1.0).to_numpy(dtype=float), elev_m=elev_m)
                agg["qv2m_d7"] = dewpoint_to_qv2m_gkg(agg["td_d7"].fillna(agg["tmin_d7"] - 1.0).to_numpy(dtype=float), elev_m=elev_m)
                agg["unit_id"] = str(uid)
                new_parts.append(
                    agg[
                        [
                            "unit_id", "date",
                            "tavg_d0", "tmin_d0", "qv2m_d0",
                            "tavg_d1", "tmin_d1",
                            "tavg_d3", "tmin_d3", "qv2m_d3",
                            "tavg_d5", "tmin_d5",
                            "tavg_d7", "tmin_d7", "qv2m_d7",
                        ]
                    ]
                )
            time.sleep(0.25)

    if new_parts:
        comb = pd.concat([existing_df] + new_parts, ignore_index=True) if not existing_df.empty else pd.concat(new_parts, ignore_index=True)
        comb = comb.drop_duplicates(subset=["unit_id", "date"], keep="last").sort_values(["unit_id", "date"]).reset_index(drop=True)
        comb.to_parquet(path, index=False)
        return comb
    return existing_df


def fetch_openmeteo_cams_pm25(
    coords: List[Tuple[str, float, float]],
    start_date: str = "2022-01-01",
    end_date: str = "2026-12-20",
    chunk_size: int = 8,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch and cache daily urban PM2.5 (ug/m3) from Open-Meteo CAMS Air Quality API for winter inversion co-exposure audit."""
    _ensure_dirs()
    path = GLOBAL_CACHE_DIR / "openmeteo_cams_pm25.parquet"
    existing_df = pd.DataFrame()
    done_ids: set = set()
    if path.exists() and not force:
        try:
            existing_df = pd.read_parquet(path)
            if not existing_df.empty and "unit_id" in existing_df.columns:
                done_ids = set(existing_df["unit_id"].unique())
        except Exception:
            existing_df = pd.DataFrame()
            done_ids = set()

    missing = [c for c in coords if c[0] not in done_ids]
    new_parts: List[pd.DataFrame] = []
    if missing:
        logger.info("Fetching Open-Meteo CAMS daily PM2.5 (2022 - 2026) for %d urban hubs...", len(missing))
        for i in range(0, len(missing), chunk_size):
            chunk = missing[i : i + chunk_size]
            lats = ",".join(f"{c[1]:.3f}" for c in chunk)
            lons = ",".join(f"{c[2]:.3f}" for c in chunk)
            js = None
            for attempt in range(3):
                try:
                    r = requests.get(
                        OPENMETEO_AIR_QUALITY_URL,
                        params={
                            "latitude": lats,
                            "longitude": lons,
                            "start_date": start_date,
                            "end_date": end_date,
                            "hourly": "pm2_5",
                            "timezone": "UTC",
                        },
                        timeout=45,
                    )
                    if r.status_code == 200:
                        js = r.json()
                        break
                    if r.status_code == 429:
                        time.sleep(1.5 * (attempt + 1))
                except Exception:
                    time.sleep(0.8 * (attempt + 1))
            if js is None:
                continue
            items = js if isinstance(js, list) else [js]
            for (uid, _, _), item in zip(chunk, items):
                hr = item.get("hourly") or {}
                times = hr.get("time")
                vals = hr.get("pm2_5")
                if not times or vals is None:
                    continue
                df_h = pd.DataFrame({"date": [t[:10] for t in times], "pm25": pd.to_numeric(pd.Series(vals), errors="coerce")})
                agg = df_h.groupby("date", as_index=False)["pm25"].mean()
                agg["unit_id"] = str(uid)
                new_parts.append(agg[["unit_id", "date", "pm25"]])
            time.sleep(0.25)

    if new_parts:
        comb = pd.concat([existing_df] + new_parts, ignore_index=True) if not existing_df.empty else pd.concat(new_parts, ignore_index=True)
        comb = comb.drop_duplicates(subset=["unit_id", "date"], keep="last").sort_values(["unit_id", "date"]).reset_index(drop=True)
        comb.to_parquet(path, index=False)
        return comb
    return existing_df
