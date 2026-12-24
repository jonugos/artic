"""End-to-end automated tests for ARTIC national pipeline, calibrated index, SICO censoring, and A-Z ordering."""

import json
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from artic_pt.config import DATA_CACHE_DIR, DATA_GEO_DIR, pt_sort_key
from artic_pt.data.db import get_connection, get_db_summary
from artic_pt.models.national_dlnm import (
    MODEL_STATE_PATH,
    fit_serfling_and_dlnm,
    load_regional_respiratory_series,
    load_synoptic_weather_pivots,
    downscale_point_weather,
)
from artic_pt.server import app


def test_national_geometries_present():
    meta = json.loads((DATA_GEO_DIR / "national_metadata.json").read_text(encoding="utf-8"))
    assert len(meta["uls_41"]) == 41
    assert len(meta["districts_20"]) == 20
    assert len(meta["municipalities_308"]) == 308
    for fname in ["pt_uls_41.topojson", "pt_districts_20.topojson", "pt_municipalities_308.topojson"]:
        assert (DATA_GEO_DIR / fname).exists()


def test_sqlite_real_data_and_all_6_flu_regions():
    conn = get_connection()
    try:
        s = get_db_summary(conn)
        assert s["sico_uls"]["n_units"] == 41
        assert s["sico_uls"]["n"] > 100000
        assert s["sico_districts"]["n_units"] == 20
        assert s["ipma_stations"]["n"] >= 100
        assert s["synoptic_weather"]["n_units"] == 22
        assert s["synoptic_weather"]["n"] > 70000
        assert s["sns_flu"]["n_units"] == 6, "All 6 SNS flu regions (including Alentejo) must be populated"
        ed_cnt = conn.execute(
            "SELECT COUNT(ed_resp_pct) AS n_r, COUNT(ed_wait_min) AS n_w FROM sns_flu_regional_daily"
        ).fetchone()
        assert ed_cnt["n_r"] >= 18000 and ed_cnt["n_w"] >= 18000, "Full 10-year 24/7 Hospital ED CSH series must be populated"
        assert s["air_quality"]["n_units"] == 9, "All 9 CAMS airshed anchors must be populated"
        assert s["air_quality"]["n"] > 30000
        assert s["virology_weekly"]["n"] >= 150
        assert s["sico_causes"]["n"] > 3000
        assert s["sico_places"]["n"] > 3000
        assert s["improvement_runs"]["n"] >= 5
    finally:
        conn.close()


def test_self_improvement_5_cycles_non_degrading():
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT mean_rmse_baseline, mean_rmse_dlnm, mean_rmse_champion FROM self_improvement_runs ORDER BY run_id"
        ).fetchall()
        assert len(rows) >= 5
        first = rows[0]
        latest = rows[-1]
        assert latest["mean_rmse_champion"] <= first["mean_rmse_champion"] + 0.02
        assert latest["mean_rmse_champion"] < latest["mean_rmse_baseline"]
    finally:
        conn.close()


def test_artic_calibration_provisional_censoring_and_alphabetical_ordering():
    assert MODEL_STATE_PATH.exists()
    state = json.loads(MODEL_STATE_PATH.read_text(encoding="utf-8"))
    # Verify calibrated ARTIC (0 - 100) spans realistic operational levels across 10 years of winter (Dec - Mar)
    win_idx = [i for i, d in enumerate(state["dates"]) if d[5:7] in ("12", "01", "02", "03")]
    win_p95_vals = [float(np.percentile([r["full_history"]["artic"][i] for i in win_idx], 95)) for r in state["uls"].values()]
    floor_le5_pcts = [100.0 * float(np.mean([r["full_history"]["artic"][i] <= 5.0 for i in win_idx])) for r in state["uls"].values()]
    max_vals = [float(max(r["full_history"]["artic"])) for r in state["uls"].values()]
    assert float(np.median(win_p95_vals)) >= 52.0
    assert float(np.median(max_vals)) >= 80.0
    assert float(np.median(floor_le5_pcts)) < 20.0, "Off-peak floor censoring (<=5) must remain below 20%"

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
    assert ov["win_dates"][0] == "2026-12-01"
    assert "2014-2015" in ov["seasons"]
    assert ov["provisional_cutoff_date"] < ov["today_date"]

    uls_keys = list(ov["uls"].keys())
    assert uls_keys == sorted(uls_keys, key=pt_sort_key)

    r_al = client.get("/api/region/uls/ULS Alentejo Central")
    assert r_al.status_code == 200
    al = r_al.json()
    mnames = [m["name"] for m in al["municipalities"]]
    assert mnames == sorted(mnames, key=pt_sort_key)
    assert mnames.index("Estremoz") < mnames.index("Évora") < mnames.index("Montemor-o-Novo")
    assert "deaths_provisional" in al["window_series"]
    assert "pred_lo" in al["window_series"] and "pred_hi" in al["window_series"]
    assert "excess_aq" in al["window_series"]
    assert all(np.isfinite(x) for x in al["window_series"]["excess_aq"])
    assert "today_pm25" in al["summary"] and "today_solar_mj" in al["summary"]
    for k in ("today_artic_65p", "today_artic_cr", "today_artic_frio", "today_prob_exc15_pct"):
        assert k in al["summary"] and np.isfinite(al["summary"][k])

    r_gd = client.get("/api/region/uls/ULS Guarda")
    assert r_gd.status_code == 200
    gd = r_gd.json()
    st_names = [s["name"] for s in gd["ipma_stations"]]
    assert st_names == sorted(st_names, key=pt_sort_key)

    r_hist = client.get("/api/history/uls/ULS Guarda?season=2025-2026")
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert hist["dates"][0] == "2025-12-01"
    assert len(hist["artic"]) == len(hist["artic_nacional_mean"])

    r_aud = client.get("/api/audit/report")
    assert r_aud.status_code == 200
    aud = r_aud.json()
    assert aud["champion_summary"]["n_regions"] == 41
    assert aud["audit_report"]["pre2016_untreated_holdout"]["n_regions"] == 41


def test_clinical_failover_gate_resilience():
    conn = get_connection()
    try:
        wp = load_synoptic_weather_pivots(conn)
        dates = wp["dates"]
        resp = load_regional_respiratory_series(conn, dates)
        ca = resp["LVT"]["clinical_avail"]
        idx_pre = [i for i, d in enumerate(dates) if d < "2016-11-01"]
        idx_post = [i for i, d in enumerate(dates) if "2016-11-01" <= d <= "2026-12-20"]
        assert idx_pre and not any(ca[i] for i in idx_pre), "Pre-2016 clinical_avail must be False"
        assert idx_post and all(ca[i] for i in idx_post), "Post-2016 clinical_avail must be True"

        import pandas as pd
        sico = pd.read_sql_query("SELECT date, deaths FROM sico_uls_daily WHERE uls = 'ULS Santa Maria'", conn)
        y = sico.set_index("date")["deaths"].reindex(dates).to_numpy(dtype=float)
        w = downscale_point_weather(38.75, -9.16, 95.0, wp)
        dt = pd.to_datetime(dates)
        tr = dt < pd.Timestamp("2023-11-01")
        out_m = dt >= pd.Timestamp("2023-12-01")
        resp_fail = {
            **resp["LVT"],
            "ili": np.where(out_m, 0.0, resp["LVT"]["ili"]),
            "ed_anom": np.where(out_m, 0.0, resp["LVT"]["ed_anom"]),
            "clinical_avail": np.where(out_m, False, ca),
        }
        fit_fail = fit_serfling_and_dlnm(
            dates, y, w, resp_fail["ili"], train_mask=tr & (~np.isnan(y)),
            resp_extra=resp_fail, compute_multistrata=False,
        )
        assert np.all(np.isfinite(fit_fail["pred_deaths"]))
        assert np.all(fit_fail["excess_flu"][out_m] == 0.0)
        assert np.all(fit_fail["mild_relief"][out_m] == 0.0)
    finally:
        conn.close()


def test_nwp_hindcast_validation_artifact():
    p = DATA_CACHE_DIR / "nwp_hindcast_validation.json"
    assert p.exists(), "nwp_hindcast_validation.json must be generated by scripts/08_validate_nwp_hindcasts.py"
    data = json.loads(p.read_text(encoding="utf-8"))
    for k in ("0", "1", "3", "5", "7"):
        assert k in data["by_lead_days"]
        assert data["by_lead_days"][k]["n_uls"] == 41
        assert data["by_lead_days"][k]["national_roc_auc_15pct"] > 0.80
    res = data["clinical_outage_resilience_2023_2026"]
    assert res["mean_rmse_failover_v44"] < res["mean_rmse_baseline"]
    assert "ex_post_reanalysis_ref" in data
    assert data["publication_latencies_days"]["sico_consolidated"] == 3
