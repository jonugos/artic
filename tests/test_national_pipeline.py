"""End-to-end automated tests for ARTIC national pipeline, ARTIC index, Dec 1 window, and A-Z ordering."""

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.config import DATA_GEO_DIR, pt_sort_key
from artic_pt.data.db import get_connection, get_db_summary
from artic_pt.models.national_dlnm import MODEL_STATE_PATH
from artic_pt.server import app


def test_national_geometries_present():
    meta = json.loads((DATA_GEO_DIR / "national_metadata.json").read_text(encoding="utf-8"))
    assert len(meta["uls_41"]) == 41
    assert len(meta["districts_20"]) == 20
    assert len(meta["municipalities_308"]) == 308
    for fname in ["pt_uls_41.topojson", "pt_districts_20.topojson", "pt_municipalities_308.topojson"]:
        assert (DATA_GEO_DIR / fname).exists()


def test_sqlite_real_data_populated():
    conn = get_connection()
    try:
        s = get_db_summary(conn)
        assert s["sico_uls"]["n_units"] == 41
        assert s["sico_uls"]["n"] > 100000
        assert s["sico_districts"]["n_units"] == 20
        assert s["ipma_stations"]["n"] >= 100
        assert s["synoptic_weather"]["n_units"] == 22
        assert s["synoptic_weather"]["n"] > 70000
        assert s["sns_flu"]["n"] > 5000
        assert s["improvement_runs"]["n"] >= 3
    finally:
        conn.close()


def test_self_improvement_non_degrading():
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT mean_rmse_baseline, mean_rmse_dlnm, mean_rmse_champion FROM self_improvement_runs ORDER BY run_id"
        ).fetchall()
        assert len(rows) >= 3
        latest = rows[-1]
        assert latest["mean_rmse_champion"] <= latest["mean_rmse_dlnm"]
        assert latest["mean_rmse_champion"] < latest["mean_rmse_baseline"]
    finally:
        conn.close()


def test_artic_dec01_window_and_alphabetical_ordering():
    assert MODEL_STATE_PATH.exists()
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "ARTIC" in r_root.text
    assert "Alerta de Risco Térmico e Impacto Climático" in r_root.text
    assert "João Rocha Gomes" in r_root.text

    r_ov = client.get("/api/national/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["national_kpis"]["total_uls"] == 41
    assert ov["national_kpis"]["total_districts"] == 20
    assert ov["national_kpis"]["total_municipalities"] == 308
    # Strict post-Dec-1 operational window (zero November dates)
    assert ov["win_dates"][0] == "2026-12-01"
    # ULS keys returned in strict Portuguese alphabetical order
    uls_keys = list(ov["uls"].keys())
    assert uls_keys == sorted(uls_keys, key=pt_sort_key)

    # Check Portuguese accent-aware alphabetical sorting of municipalities (Évora right after Estremoz!)
    r_al = client.get("/api/region/uls/ULS Alentejo Central")
    assert r_al.status_code == 200
    al = r_al.json()
    mnames = [m["name"] for m in al["municipalities"]]
    assert mnames == sorted(mnames, key=pt_sort_key)
    assert mnames.index("Estremoz") < mnames.index("Évora") < mnames.index("Montemor-o-Novo")
    assert 0.0 <= al["summary"]["today_artic"] <= 100.0

    # Check IPMA stations alphabetical sorting in ULS Guarda
    r_gd = client.get("/api/region/uls/ULS Guarda")
    assert r_gd.status_code == 200
    gd = r_gd.json()
    st_names = [s["name"] for s in gd["ipma_stations"]]
    assert st_names == sorted(st_names, key=pt_sort_key)

    # Check historical winter season starts strictly on Dec 1 (12-01)
    r_hist = client.get("/api/history/uls/ULS Guarda?season=2025-2026")
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert hist["dates"][0] == "2025-12-01"
    assert len(hist["artic"]) == len(hist["artic_nacional_mean"])
