"""Export static GitHub Pages bundle (index.html + geo/*.topojson + static_api/*.json)."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient
from artic_pt.config import DATA_GEO_DIR, WEB_DIR
from artic_pt.server import app


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static ARTIC web snapshot for GitHub Pages")
    parser.add_argument("--out-dir", default=str(ROOT / "dist_pages"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "geo").mkdir(parents=True, exist_ok=True)
    (out_dir / "static_api").mkdir(parents=True, exist_ok=True)

    shutil.copy2(WEB_DIR / "index.html", out_dir / "index.html")
    for f in DATA_GEO_DIR.glob("*.topojson"):
        shutil.copy2(f, out_dir / "geo" / f.name)
    for gname in ("world_countries.geojson", "europe_nuts2.geojson"):
        gp = DATA_GEO_DIR / gname
        if gp.exists():
            shutil.copy2(gp, out_dir / "geo" / gname)

    client = TestClient(app)
    ov = client.get("/api/national/overview").json()
    (out_dir / "static_api" / "overview.json").write_text(json.dumps(ov, ensure_ascii=False), encoding="utf-8")

    dossiers = {}
    histories = {}
    seasons_to_export = ov.get("seasons", ["2026-2027"])[-5:]
    latest_season = seasons_to_export[-1] if seasons_to_export else "2026-2027"
    for uid in ov["uls"].keys():
        dossiers[f"uls::{uid}"] = client.get(f"/api/region/uls/{uid}").json()
        for sn in seasons_to_export:
            h_obj = client.get(f"/api/history/uls/{uid}?season={sn}").json()
            histories[f"uls::{uid}::{sn}"] = h_obj
            if sn == latest_season:
                histories[f"uls::{uid}"] = h_obj
    for did in ov["districts"].keys():
        dossiers[f"district::{did}"] = client.get(f"/api/region/district/{did}").json()
        for sn in seasons_to_export:
            h_obj = client.get(f"/api/history/district/{did}?season={sn}").json()
            histories[f"district::{did}::{sn}"] = h_obj
            if sn == latest_season:
                histories[f"district::{did}"] = h_obj

    (out_dir / "static_api" / "dossiers.json").write_text(json.dumps(dossiers, ensure_ascii=False), encoding="utf-8")
    (out_dir / "static_api" / "histories.json").write_text(json.dumps(histories, ensure_ascii=False), encoding="utf-8")
    (out_dir / "static_api" / "audit.json").write_text(
        json.dumps(client.get("/api/audit/report").json(), ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "static_api" / "global_live.json").write_text(
        json.dumps(client.get("/api/global/live").json(), ensure_ascii=False), encoding="utf-8"
    )
    print(f"Exported static ARTIC snapshot to {out_dir}")


if __name__ == "__main__":
    main()
