"""Build compact national TopoJSONs for all 41 Health Regions (39 Mainland ULS + Acores + Madeira),
20 Districts/Autonomous Regions, and 308 CAOP 2025 Municipalities (zero pyproj).
"""

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shapely.geometry
import shapely.ops
import topojson
from scipy.spatial import cKDTree

from artic_pt.config import (
    DATA_GEO_DIR,
    SOURCE_CAOP_2025_GEOJSON,
    SOURCE_H3_FEATURES_PARQUET,
    SOURCE_PT278_BENCHMARK_CSV,
    SOURCE_ULS_CROSSWALK_JSON,
    ULS_TO_MACRO_REGION,
)

logger = logging.getLogger(__name__)

# Urban hospital anchors to cleanly partition shared municipalities (Lisboa & Porto)
# so every one of the 41 ULS/SRS has a distinct, non-overlapping clickable polygon!
LISBOA_ULS_ANCHORS = {
    "ULS Santa Maria": (-9.160, 38.748),
    "ULS São José": (-9.136, 38.717),
    "ULS Lisboa Ocidental": (-9.217, 38.707),
}
PORTO_ULS_ANCHORS = {
    "ULS Santo António": (-8.625, 41.150),
    "ULS São João": (-8.596, 41.178),
}


def _round_coords(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, (list, tuple)):
        if obj and isinstance(obj[0], (int, float)):
            return [round(float(x), ndigits) for x in obj]
        return [_round_coords(x, ndigits) for x in obj]
    return obj


def _simplify_geom(geom: shapely.geometry.base.BaseGeometry, tol: float = 0.0025) -> shapely.geometry.base.BaseGeometry:
    """Simplify polygon safely while preserving topology and non-empty area."""
    s = geom.simplify(tol, preserve_topology=True)
    if s.is_empty:
        return geom
    return s


def _partition_polygon_by_anchors(
    poly: shapely.geometry.base.BaseGeometry, anchors: Dict[str, Tuple[float, float]]
) -> Dict[str, shapely.geometry.base.BaseGeometry]:
    """Split a municipality polygon into distinct Voronoi slices around hospital anchors."""
    minx, miny, maxx, maxy = poly.bounds
    pad = 0.25
    env = shapely.geometry.box(minx - pad, miny - pad, maxx + pad, maxy + pad)
    pts = [shapely.geometry.Point(xy) for xy in anchors.values()]
    names = list(anchors.keys())
    vor = shapely.ops.voronoi_diagram(shapely.geometry.MultiPoint(pts), envelope=env)
    out: Dict[str, shapely.geometry.base.BaseGeometry] = {}
    for cell in vor.geoms:
        for nm, pt in zip(names, pts):
            if cell.contains(pt):
                clipped = poly.intersection(cell)
                if not clipped.is_empty:
                    out[nm] = clipped
                break
    return out


def _estimate_municipal_elevations(mun_centroids: List[Tuple[float, float]]) -> np.ndarray:
    """Map mean elevation from local mainland H3 feature store (zero pyproj); islands use sensible defaults."""
    if not SOURCE_H3_FEATURES_PARQUET.exists():
        return np.full(len(mun_centroids), 200.0)
    feat = pd.read_parquet(SOURCE_H3_FEATURES_PARQUET)[["hex_id", "elevation_mean"]]
    # Load grid centroids from vector_map/data/processed/grid.parquet
    grid_path = SOURCE_H3_FEATURES_PARQUET.parent / "grid.parquet"
    if not grid_path.exists():
        return np.full(len(mun_centroids), 200.0)
    gdf = pd.read_parquet(grid_path)[["hex_id", "centroid_lat", "centroid_lon"]].merge(feat, on="hex_id", how="inner")
    tree = cKDTree(np.column_stack([gdf["centroid_lon"].to_numpy(), gdf["centroid_lat"].to_numpy()]))
    elevs = gdf["elevation_mean"].to_numpy(dtype=float)

    out = []
    for lon, lat in mun_centroids:
        if lon < -11.0:  # Azores / Madeira
            out.append(220.0 if lat > 35.0 else 310.0)
        else:
            dists, idxs = tree.query([lon, lat], k=5)
            out.append(float(np.mean(elevs[idxs])))
    return np.array(out, dtype=float)


def build_national_geometries() -> Dict[str, Path]:
    """Generate compact national TopoJSONs for 41 ULS/SRS, 20 Districts/RA, and 308 Municipalities."""
    DATA_GEO_DIR.mkdir(parents=True, exist_ok=True)

    prebuilt = {
        "uls_41": DATA_GEO_DIR / "pt_uls_41.topojson",
        "districts_20": DATA_GEO_DIR / "pt_districts_20.topojson",
        "municipalities_308": DATA_GEO_DIR / "pt_municipalities_308.topojson",
        "metadata": DATA_GEO_DIR / "national_metadata.json",
    }
    if not SOURCE_CAOP_2025_GEOJSON.exists() and all(p.exists() for p in prebuilt.values()):
        print("Prebuilt national geometries already present in data/geo/.")
        return prebuilt

    with open(SOURCE_CAOP_2025_GEOJSON, "r", encoding="utf-8") as f:
        caop = json.load(f)
    with open(SOURCE_ULS_CROSSWALK_JSON, "r", encoding="utf-8") as f:
        cw = json.load(f)
    pt278 = pd.read_csv(SOURCE_PT278_BENCHMARK_CSV)
    pt278["DICO_STR"] = pt278["DICO"].astype(str).str.zfill(4)
    bench_by_dtmn = pt278.set_index("DICO_STR").to_dict(orient="index")

    # Map dtmn -> list of ULS
    dtmn_to_uls: Dict[str, List[str]] = {}
    for rel in cw["relations"]:
        d = str(rel["dtmn"]).zfill(4)
        dtmn_to_uls.setdefault(d, []).append(rel["uls"])

    # Compute elevations for all 308 municipalities
    raw_feats = caop["features"]
    shps = [shapely.geometry.shape(ft["geometry"]) for ft in raw_feats]
    centroids = [(float(s.representative_point().x), float(s.representative_point().y)) for s in shps]
    elevs = _estimate_municipal_elevations(centroids)

    mun_features_out = []
    uls_geoms_acc: Dict[str, List[shapely.geometry.base.BaseGeometry]] = {}
    uls_muns_acc: Dict[str, List[str]] = {}
    uls_pop_acc: Dict[str, float] = {}
    uls_aging_acc: Dict[str, List[Tuple[float, float]]] = {}
    uls_elev_acc: Dict[str, List[float]] = {}
    uls_districts_acc: Dict[str, set] = {}

    dist_geoms_acc: Dict[str, List[shapely.geometry.base.BaseGeometry]] = {}
    dist_pop_acc: Dict[str, float] = {}
    dist_elev_acc: Dict[str, List[float]] = {}
    dist_macro_acc: Dict[str, str] = {}

    for idx, (ft, shp, (clon, clat), elev) in enumerate(zip(raw_feats, shps, centroids, elevs)):
        props = ft["properties"]
        dtmn = str(props["dtmn"]).zfill(4)
        mname = str(props["municipality"])
        terr = str(props.get("territory", "Continente"))
        raw_dist = str(props.get("district_or_island", ""))

        if "Açores" in terr:
            dist_group = "Açores"
            uls_list = ["SRS Açores"]
            primary_uls = "SRS Açores"
        elif "Madeira" in terr:
            dist_group = "Madeira"
            uls_list = ["SESARAM Madeira"]
            primary_uls = "SESARAM Madeira"
        else:
            dist_group = raw_dist
            uls_list = dtmn_to_uls.get(dtmn, ["ULS Coimbra"])
            # For shared municipalities (Loures -> Loures/Odivelas primary; Lisboa/Porto partitioned below)
            primary_uls = "ULS Loures / Odivelas" if mname == "Loures" else uls_list[0]

        macro = ULS_TO_MACRO_REGION.get(primary_uls, "Centro")
        b = bench_by_dtmn.get(dtmn, {})
        pop25 = float(b.get("pop2025") or (14000.0 if dist_group in ("Açores", "Madeira") else 22000.0))
        aging25 = float(b.get("aging_2025") or 175.0)
        old_dep25 = float(b.get("old_dep_2025") or 34.0)
        elderly_pct = round(min(45.0, max(12.0, old_dep25 * 0.64)), 1)
        rural_flag = str(b.get("oecd_rural_2025") or "Intermédio")
        transit_pen = float(b.get("transit_penalty") or 1.4)

        # Accumulate into Districts (20)
        dist_geoms_acc.setdefault(dist_group, []).append(shp)
        dist_pop_acc[dist_group] = dist_pop_acc.get(dist_group, 0.0) + pop25
        dist_elev_acc.setdefault(dist_group, []).append(float(elev))
        dist_macro_acc[dist_group] = macro

        elev = float(elev) if (elev is not None and np.isfinite(float(elev))) else 200.0
        pop25 = float(pop25) if (pop25 is not None and np.isfinite(float(pop25))) else 15000.0
        elderly_pct = float(elderly_pct) if (elderly_pct is not None and np.isfinite(float(elderly_pct))) else 23.0
        aging25 = float(aging25) if (aging25 is not None and np.isfinite(float(aging25))) else 160.0
        transit_pen = float(transit_pen) if (transit_pen is not None and np.isfinite(float(transit_pen))) else 0.0

        # Accumulate into 41 ULS/SRS (partitioning Lisboa and Porto cleanly so all 41 ULS are clickable!)
        if mname == "Lisboa":
            parts = _partition_polygon_by_anchors(shp, LISBOA_ULS_ANCHORS)
            weights = {"ULS Santa Maria": 0.36, "ULS São José": 0.36, "ULS Lisboa Ocidental": 0.28}
            for u_nm, p_geom in parts.items():
                uls_geoms_acc.setdefault(u_nm, []).append(p_geom)
                uls_muns_acc.setdefault(u_nm, []).append(mname)
                uls_pop_acc[u_nm] = uls_pop_acc.get(u_nm, 0.0) + pop25 * weights[u_nm]
                uls_aging_acc.setdefault(u_nm, []).append((elderly_pct, pop25 * weights[u_nm]))
                uls_elev_acc.setdefault(u_nm, []).append(float(elev))
                uls_districts_acc.setdefault(u_nm, set()).add(dist_group)
        elif mname == "Porto":
            parts = _partition_polygon_by_anchors(shp, PORTO_ULS_ANCHORS)
            weights = {"ULS Santo António": 0.52, "ULS São João": 0.48}
            for u_nm, p_geom in parts.items():
                uls_geoms_acc.setdefault(u_nm, []).append(p_geom)
                uls_muns_acc.setdefault(u_nm, []).append(mname)
                uls_pop_acc[u_nm] = uls_pop_acc.get(u_nm, 0.0) + pop25 * weights[u_nm]
                uls_aging_acc.setdefault(u_nm, []).append((elderly_pct, pop25 * weights[u_nm]))
                uls_elev_acc.setdefault(u_nm, []).append(float(elev))
                uls_districts_acc.setdefault(u_nm, set()).add(dist_group)
        else:
            u_nm = primary_uls
            uls_geoms_acc.setdefault(u_nm, []).append(shp)
            uls_muns_acc.setdefault(u_nm, []).append(mname)
            uls_pop_acc[u_nm] = uls_pop_acc.get(u_nm, 0.0) + pop25
            uls_aging_acc.setdefault(u_nm, []).append((elderly_pct, pop25))
            uls_elev_acc.setdefault(u_nm, []).append(float(elev))
            uls_districts_acc.setdefault(u_nm, set()).add(dist_group)

        simp = _simplify_geom(shp, tol=0.0022)
        gmap = shapely.geometry.mapping(simp)
        mun_features_out.append(
            {
                "type": "Feature",
                "id": idx,
                "properties": {
                    "id": dtmn,
                    "name": mname,
                    "uls": primary_uls,
                    "district": dist_group,
                    "macro": macro,
                    "nuts3": str(props.get("nuts3_name") or ""),
                    "lat": round(clat, 5),
                    "lon": round(clon, 5),
                    "elev_m": round(float(elev), 1),
                    "pop": int(round(pop25)),
                    "elderly_pct": elderly_pct,
                    "aging_idx": round(aging25, 1),
                    "rural": rural_flag,
                    "transit_pen": round(transit_pen, 2),
                },
                "geometry": {
                    "type": gmap["type"],
                    "coordinates": _round_coords(gmap["coordinates"], 4),
                },
            }
        )

    # 1. Export 308 Municipalities TopoJSON
    mun_topo = topojson.Topology({"type": "FeatureCollection", "features": mun_features_out}, prequantize=True)
    mun_path = DATA_GEO_DIR / "pt_municipalities_308.topojson"
    mun_path.write_text(mun_topo.to_json(), encoding="utf-8")

    # 2. Export 41 ULS/SRS TopoJSON + metadata JSON
    uls_features_out = []
    uls_meta_list = []
    for uid, u_nm in enumerate(sorted(ULS_TO_MACRO_REGION.keys())):
        merged = shapely.ops.unary_union(uls_geoms_acc[u_nm])
        simp = _simplify_geom(merged, tol=0.0028)
        rep_pt = simp.representative_point()
        minx, miny, maxx, maxy = simp.bounds
        pop_tot = int(round(uls_pop_acc.get(u_nm, 50000.0)))
        pairs = uls_aging_acc.get(u_nm, [(22.0, 1.0)])
        w_sum = sum(w for _, w in pairs)
        e_pct = round(sum(e * w for e, w in pairs) / max(w_sum, 1.0), 1)
        el_vals = [v for v in uls_elev_acc.get(u_nm, [200.0]) if np.isfinite(v)]
        el_mean = round(float(np.mean(el_vals)) if el_vals else 200.0, 1)
        macro = ULS_TO_MACRO_REGION[u_nm]
        muns = sorted(set(uls_muns_acc.get(u_nm, [])))
        dists = sorted(uls_districts_acc.get(u_nm, set()))
        gmap = shapely.geometry.mapping(simp)

        meta_rec = {
            "id": u_nm,
            "name": u_nm,
            "macro_region": macro,
            "districts": dists,
            "municipalities": muns,
            "n_municipalities": len(muns),
            "pop": pop_tot,
            "elderly_pct": e_pct,
            "pop_65_plus": int(round(pop_tot * e_pct / 100.0)),
            "elev_m": el_mean,
            "lat": round(float(rep_pt.y), 5),
            "lon": round(float(rep_pt.x), 5),
            "bbox": [round(minx, 4), round(miny, 4), round(maxx, 4), round(maxy, 4)],
        }
        uls_meta_list.append(meta_rec)
        uls_features_out.append(
            {
                "type": "Feature",
                "id": uid,
                "properties": {
                    "id": u_nm,
                    "name": u_nm,
                    "macro": macro,
                    "pop": pop_tot,
                    "elderly_pct": e_pct,
                    "elev_m": el_mean,
                    "n_mun": len(muns),
                    "lat": meta_rec["lat"],
                    "lon": meta_rec["lon"],
                },
                "geometry": {
                    "type": gmap["type"],
                    "coordinates": _round_coords(gmap["coordinates"], 4),
                },
            }
        )

    uls_topo = topojson.Topology({"type": "FeatureCollection", "features": uls_features_out}, prequantize=True)
    uls_path = DATA_GEO_DIR / "pt_uls_41.topojson"
    uls_path.write_text(uls_topo.to_json(), encoding="utf-8")

    # 3. Export 20 Districts/RA TopoJSON
    dist_features_out = []
    dist_meta_list = []
    for did, d_nm in enumerate(sorted(dist_geoms_acc.keys())):
        merged = shapely.ops.unary_union(dist_geoms_acc[d_nm])
        simp = _simplify_geom(merged, tol=0.003)
        rep_pt = simp.representative_point()
        minx, miny, maxx, maxy = simp.bounds
        gmap = shapely.geometry.mapping(simp)
        drec = {
            "id": d_nm,
            "name": d_nm,
            "macro_region": dist_macro_acc[d_nm],
            "pop": int(round(dist_pop_acc[d_nm])),
            "elev_m": round(float(np.nanmean(dist_elev_acc[d_nm])) if len(dist_elev_acc[d_nm]) else 200.0, 1),
            "lat": round(float(rep_pt.y), 5),
            "lon": round(float(rep_pt.x), 5),
            "bbox": [round(minx, 4), round(miny, 4), round(maxx, 4), round(maxy, 4)],
        }
        dist_meta_list.append(drec)
        dist_features_out.append(
            {
                "type": "Feature",
                "id": did,
                "properties": {
                    "id": d_nm,
                    "name": d_nm,
                    "macro": drec["macro_region"],
                    "pop": drec["pop"],
                    "elev_m": drec["elev_m"],
                    "lat": drec["lat"],
                    "lon": drec["lon"],
                },
                "geometry": {
                    "type": gmap["type"],
                    "coordinates": _round_coords(gmap["coordinates"], 4),
                },
            }
        )

    dist_topo = topojson.Topology({"type": "FeatureCollection", "features": dist_features_out}, prequantize=True)
    dist_path = DATA_GEO_DIR / "pt_districts_20.topojson"
    dist_path.write_text(dist_topo.to_json(), encoding="utf-8")

    meta_path = DATA_GEO_DIR / "national_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "uls_41": uls_meta_list,
                "districts_20": dist_meta_list,
                "municipalities_308": [f["properties"] for f in mun_features_out],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return {
        "uls_41": uls_path,
        "districts_20": dist_path,
        "municipalities_308": mun_path,
        "metadata": meta_path,
    }
