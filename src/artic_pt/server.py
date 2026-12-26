"""FastAPI backend for ARTIC (National Crio-Meteorological Health Risk Platform - ARTIC Index)."""

import asyncio
import json
import math
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from artic_pt.config import (
    DATA_GEO_DIR,
    ARTIC_CRITICO,
    ARTIC_ELEVADO,
    ARTIC_MODERADO,
    PHENOMENON_LABELS,
    WEB_DIR,
    pt_sort_key,
)
from artic_pt.data.air_quality import sync_air_quality
from artic_pt.data.db import assign_winter_season, get_connection, get_db_summary, get_meta
from artic_pt.data.erviss_virology import sync_erviss_virology
from artic_pt.data.evm_sico import sync_evm_sico
from artic_pt.data.ipma_live import sync_ipma_live
from artic_pt.data.sns_api import sync_sns_national
from artic_pt.data.weather_nwp import sync_national_weather
from artic_pt.learning.self_improver import AUDIT_REPORT_PATH, run_champion_challenger_cycle
from artic_pt.models.national_dlnm import MODEL_STATE_PATH, level_to_label

_STATE_CACHE: Optional[Dict[str, Any]] = None
_SYNC_LOCK = asyncio.Lock()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _load_state(force_reload: bool = False) -> Dict[str, Any]:
    global _STATE_CACHE
    if _STATE_CACHE is not None and not force_reload:
        return _STATE_CACHE
    if not MODEL_STATE_PATH.exists():
        raise RuntimeError("Model state not found. Run scripts/02_sync_and_train_national.py first.")
    _STATE_CACHE = json.loads(MODEL_STATE_PATH.read_text(encoding="utf-8"))
    return _STATE_CACHE


def _safe_sync(fn, conn, label: str) -> Dict[str, Any]:
    try:
        return fn(conn)
    except Exception as exc:
        return {"status": "skipped", "source": label, "error": str(exc)}


def _run_full_sync_blocking() -> Dict[str, Any]:
    """Sync live public forecast inputs first (fault-tolerant), then optional validation/contextual feeds."""
    conn = get_connection()
    try:
        # Public inputs used at forecast calculation time (t_now -> D+14)
        r_w = _safe_sync(sync_national_weather, conn, "weather_nwp")
        r_ipma = _safe_sync(sync_ipma_live, conn, "ipma_live")
        r_aq = _safe_sync(sync_air_quality, conn, "cams_aq")
        r_sns = _safe_sync(sync_sns_national, conn, "sns_clinical")
        r_sico = _safe_sync(sync_evm_sico, conn, "sico_consolidated")
        # Optional validation / contextual surveillance feed (never required for forecast calculation)
        r_ev = _safe_sync(sync_erviss_virology, conn, "erviss_validation")
        r_cc = run_champion_challenger_cycle(
            conn=conn,
            cycle_label="artic_live_refresh",
            ridge_lambda=45.0,
            tune_lambda_cv=True,
            recency_half_life_yr=4.5,
            include_dow=True,
            tune_ar_cv=True,
            use_v3_calendar=True,
            use_smooth_splines=True,
            use_multihazard_v3=True,
            use_elderly_exposure=True,
            cv_mode="rolling_4winter",
            enable_eb_pooling=True,
            enable_hybrid_lgbm=True,
            use_ipma_bias=True,
        )
        return {"ipma": r_ipma, "sico": r_sico, "weather": r_w, "air_quality": r_aq, "erviss": r_ev, "sns": r_sns, "champion": r_cc}
    finally:
        conn.close()


async def _periodic_sync_loop() -> None:
    """Autonomous 6-hour background data sync & Champion-Challenger recalibration."""
    while True:
        await asyncio.sleep(6 * 3600)
        try:
            async with _SYNC_LOCK:
                await asyncio.to_thread(_run_full_sync_blocking)
                _load_state(force_reload=True)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_STATE_PATH.exists():
        _load_state(force_reload=True)
    bg_task = asyncio.create_task(_periodic_sync_loop())
    try:
        yield
    finally:
        bg_task.cancel()


app = FastAPI(
    title="ARTIC: Alerta de Risco Térmico e Impacto Climático",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if DATA_GEO_DIR.exists():
    app.mount("/geo", StaticFiles(directory=str(DATA_GEO_DIR)), name="geo")


def _build_comunicado_text(
    region_name: str, level_label: str, summary: Dict[str, Any], active_warnings: List[Dict[str, Any]]
) -> str:
    artic_now = summary.get("today_artic", 0.0)
    artic_65 = summary.get("today_artic_65p", artic_now)
    artic_cr = summary.get("today_artic_cr", artic_now)
    artic_frio = summary.get("today_artic_frio", 0.0)
    prob15 = summary.get("today_prob_exc15_pct", 0.0)
    artic_9d = summary.get("peak_artic_9d", 0.0)
    artic_65_9d = summary.get("peak_artic_65p_9d", artic_9d)
    artic_frio_9d = summary.get("peak_artic_frio_9d", artic_frio)
    artic_14d = summary.get("peak_artic_14d", 0.0)
    peak_dt = summary.get("peak_date_14d", "")
    tmin = summary.get("today_tmin_c", 0.0)
    tapp = summary.get("today_tapp_min_c", 0.0)
    phen = summary.get("today_phenom_label", "Sem Fenomeno Critico")
    warn_txt = (
        "; ".join(sorted({f"{w['awareness_type']} ({w['level'].upper()})" for w in active_warnings}, key=pt_sort_key))
        if active_warnings
        else "Sem avisos meteorologicos IPMA ativos de nivel Amarelo/Laranja/Vermelho"
    )
    if artic_9d >= ARTIC_CRITICO:
        rec = (
            "Ativar plano de contingencia de inverno, reforcar vigilancia em ERPI, unidades de internamento "
            "e populacoes vulneraveis (>= 65 anos e doenca cronica cardiorrespiratoria), e emitir alerta publico imediato."
        )
    elif artic_9d >= ARTIC_ELEVADO:
        rec = (
            "Emitir comunicado preventivo regional de saude publica para protecao contra o frio, "
            "recomendando aquecimento seguro de habitacoes, vestuario por camadas, hidratacao e acompanhamento de idosos isolados."
        )
    elif artic_9d >= ARTIC_MODERADO:
        rec = (
            "Reforcar monitorizacao diaria e preparacao preventiva para grupos vulneraveis; "
            "avaliar necessidade de nota informativa caso o risco evolua para nivel Elevado (ARTIC >= 60)."
        )
    else:
        rec = "Manter vigilancia epidemiologica e meteorologica de rotina; sem necessidade de comunicado extraordinario nesta data."

    return (
        f"COMUNICADO TECNICO DE VIGILANCIA CRIO-METEOROLOGICA - {region_name.upper()}\n"
        f"Estado de Risco (ARTIC): {level_label}\n"
        f"Indice ARTIC Global Hoje: {artic_now:.1f} / 100 | Pico 9d: {artic_9d:.1f} | Pico 14d: {artic_14d:.1f} (previsto em {peak_dt})\n"
        f"Estratos Especificos: Idosos 65+ {artic_65:.1f} (Pico 9d: {artic_65_9d:.1f}) | Cardiorresp./Natural {artic_cr:.1f} | Frio Puro 9d {artic_frio_9d:.1f} | Prob. Excesso >=15%: {prob15:.0f}%\n"
        f"Condicoes Meteorologicas: Tmin {tmin:.1f} C | Sensacao Termica {tapp:.1f} C | Fenomeno: {phen}\n"
        f"Avisos IPMA na Area: {warn_txt}\n\n"
        f"Recomendacao Operacional:\n{rec}\n\n"
        f"Nota Metodologica: Estimativa gerada pelo sistema nacional ARTIC (Indice ARTIC 0 - 100, Serfling + DLNM + Calibracao IPMA/SICO/SNS)."
    )


@app.get("/")
def serve_index():
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(str(idx))


@app.get("/api/national/overview")
def get_national_overview():
    state = _load_state()
    conn = get_connection()
    try:
        stations = [
            dict(r)
            for r in conn.execute(
                """
                SELECT station_id, name, lat, lon, municipality, uls, district,
                       latest_temp_c, min_temp_24h_c, max_temp_24h_c, humidity_pct,
                       wind_kmh, precip_24h_mm, observed_at
                FROM ipma_stations_live
                WHERE latest_temp_c IS NOT NULL OR min_temp_24h_c IS NOT NULL
                """
            ).fetchall()
        ]
        stations.sort(key=lambda s: pt_sort_key(s.get("name", "")))

        warnings = [
            dict(r)
            for r in conn.execute(
                """
                SELECT area_code, district, awareness_type, level, start_time, end_time, text
                FROM ipma_warnings_live
                WHERE level IN ('yellow', 'orange', 'red')
                """
            ).fetchall()
        ]
        warnings.sort(key=lambda w: (pt_sort_key(w.get("district", "")), pt_sort_key(w.get("awareness_type", ""))))

        runs = [
            dict(r)
            for r in conn.execute(
                """
                SELECT run_id, run_at, cycle_label, n_regions, mean_rmse_baseline,
                       mean_rmse_dlnm, mean_rmse_champion, skill_gain_vs_baseline_pct, n_promoted_hybrid
                FROM self_improvement_runs
                ORDER BY run_id DESC
                LIMIT 12
                """
            ).fetchall()
        ]
        db_sum = get_db_summary(conn)
        champ_meta = get_meta(conn, "latest_champion_summary", {})
    finally:
        conn.close()

    uls_compact = {}
    n_crit = 0
    n_elev = 0
    n_mod = 0
    n_baixo = 0
    max_artic_today = 0.0
    max_artic_14d = 0.0
    top_region = ""

    for uid in sorted(state["uls"].keys(), key=pt_sort_key):
        r = state["uls"][uid]
        s = r["summary"]
        lvl = s["peak_level_9d"]
        if lvl >= 3:
            n_crit += 1
        elif lvl == 2:
            n_elev += 1
        elif lvl == 1:
            n_mod += 1
        else:
            n_baixo += 1

        if s["today_artic"] >= max_artic_today:
            max_artic_today = s["today_artic"]
        if s["peak_artic_14d"] >= max_artic_14d:
            max_artic_14d = s["peak_artic_14d"]
            top_region = uid

        uls_compact[uid] = {
            "id": uid,
            "name": uid,
            "macro_region": r["meta"]["macro_region"],
            "districts": r["meta"]["districts"],
            "n_municipalities": r["meta"]["n_municipalities"],
            "pop": r["meta"]["pop"],
            "elderly_pct": r["meta"]["elderly_pct"],
            "elev_m": r["meta"]["elev_m"],
            "lat": r["meta"]["lat"],
            "lon": r["meta"]["lon"],
            "bbox": r["meta"]["bbox"],
            "champion_model": r["champion_model"],
            "bias_c": r["bias_c"],
            "summary": s,
            "artic_series": r["window_series"]["artic"],
            "tmin_series": r["window_series"]["tmin_c"],
            "phenom_series": r["window_series"]["phenom_code"],
        }

    dist_compact = {}
    for did in sorted(state["districts"].keys(), key=pt_sort_key):
        r = state["districts"][did]
        dist_compact[did] = {
            "id": did,
            "name": did,
            "macro_region": r["meta"]["macro_region"],
            "pop": r["meta"]["pop"],
            "elev_m": r["meta"]["elev_m"],
            "lat": r["meta"]["lat"],
            "lon": r["meta"]["lon"],
            "bbox": r["meta"]["bbox"],
            "summary": r["summary"],
            "artic_series": r["window_series"]["artic"],
            "tmin_series": r["window_series"]["tmin_c"],
            "phenom_series": r["window_series"]["phenom_code"],
        }

    mun_compact = {}
    today_win_idx = state["today_idx"] - state["win_start"]
    for mid in sorted(state["municipalities"].keys(), key=pt_sort_key):
        m = state["municipalities"][mid]
        artic_arr = m["artic"]
        t_idx = min(max(today_win_idx, 0), len(artic_arr) - 1)
        mun_compact[mid] = {
            "name": mid,
            "uls": m["meta"]["uls"],
            "district": m["meta"]["district"],
            "macro": m["meta"]["macro"],
            "pop": m["meta"]["pop"],
            "elderly_pct": m["meta"]["elderly_pct"],
            "elev_m": m["meta"]["elev_m"],
            "lat": m["meta"]["lat"],
            "lon": m["meta"]["lon"],
            "today_artic": artic_arr[t_idx],
            "today_tmin_c": m["tmin_c"][t_idx],
            "today_phenom_code": m["phenom_code"][t_idx],
            "artic_series": artic_arr,
            "tmin_series": m["tmin_c"],
            "phenom_series": m["phenom_code"],
        }

    return JSONResponse(
        _sanitize_json(
            {
                "generated_at": state["generated_at"],
                "today_date": state["today_date"],
                "provisional_cutoff_date": state.get("provisional_cutoff_date", ""),
                "data_cutoffs": state.get("data_cutoffs", {}),
                "today_win_idx": today_win_idx,
                "win_dates": state["win_dates"],
                "seasons": state["seasons"],
                "thresholds": {
                    "moderado": ARTIC_MODERADO,
                    "elevado": ARTIC_ELEVADO,
                    "critico": ARTIC_CRITICO,
                },
                "phenomenon_labels": PHENOMENON_LABELS,
                "national_kpis": {
                    "total_uls": len(uls_compact),
                    "total_districts": len(dist_compact),
                    "total_municipalities": len(mun_compact),
                    "uls_critico": n_crit,
                    "uls_elevado": n_elev,
                    "uls_moderado": n_mod,
                    "uls_baixo": n_baixo,
                    "max_artic_today": round(max_artic_today, 1),
                    "max_artic_14d": round(max_artic_14d, 1),
                    "top_risk_uls": top_region,
                    "active_ipma_warnings": len(warnings),
                    "live_ipma_stations": len(stations),
                },
                "uls": uls_compact,
                "districts": dist_compact,
                "municipalities": mun_compact,
                "ipma_stations": stations,
                "ipma_warnings": warnings,
                "self_improvement_runs": list(reversed(runs)),
                "champion_summary": champ_meta,
                "db_summary": db_sum,
            }
        )
    )


@app.get("/api/region/{level}/{region_id:path}")
def get_region_dossier(level: str, region_id: str):
    state = _load_state()
    lvl = level.lower().strip()

    if lvl == "municipality":
        m = state["municipalities"].get(region_id)
        if not m:
            raise HTTPException(status_code=404, detail=f"Municipality not found: {region_id}")
        parent_uls = m["meta"]["uls"]
        parent = state["uls"].get(parent_uls)
        if not parent:
            raise HTTPException(status_code=404, detail=f"Parent ULS not found: {parent_uls}")
        dossier = _assemble_region_dossier(state, "uls", parent_uls, parent)
        dossier["selected_municipality"] = m
        return JSONResponse(_sanitize_json(dossier))

    if lvl == "uls":
        reg = state["uls"].get(region_id)
        if not reg:
            raise HTTPException(status_code=404, detail=f"ULS not found: {region_id}")
        return JSONResponse(_sanitize_json(_assemble_region_dossier(state, "uls", region_id, reg)))

    if lvl == "district":
        reg = state["districts"].get(region_id)
        if not reg:
            raise HTTPException(status_code=404, detail=f"District not found: {region_id}")
        return JSONResponse(_sanitize_json(_assemble_region_dossier(state, "district", region_id, reg)))

    raise HTTPException(status_code=400, detail=f"Unsupported level: {level}")


def _assemble_region_dossier(state: Dict[str, Any], lvl: str, region_id: str, reg: Dict[str, Any]) -> Dict[str, Any]:
    today_win_idx = state["today_idx"] - state["win_start"]
    meta = reg["meta"]
    districts = meta.get("districts", [region_id] if lvl == "district" else [])

    # Constituent municipalities sorted strictly A-Z (Portuguese accent-aware)
    muns_out = []
    for mid, m in state["municipalities"].items():
        match = (lvl == "uls" and m["meta"]["uls"] == region_id) or (
            lvl == "district" and m["meta"]["district"] == region_id
        )
        if match:
            t_idx = min(max(today_win_idx, 0), len(m["artic"]) - 1)
            muns_out.append(
                {
                    "name": mid,
                    "uls": m["meta"]["uls"],
                    "district": m["meta"]["district"],
                    "pop": m["meta"]["pop"],
                    "elderly_pct": m["meta"]["elderly_pct"],
                    "elev_m": m["meta"]["elev_m"],
                    "today_artic": m["artic"][t_idx],
                    "today_tmin_c": m["tmin_c"][t_idx],
                    "today_phenom_code": m["phenom_code"][t_idx],
                    "today_phenom_label": PHENOMENON_LABELS.get(m["phenom_code"][t_idx], "Normal"),
                }
            )
    muns_out.sort(key=lambda x: pt_sort_key(x["name"]))

    conn = get_connection()
    try:
        if lvl == "uls":
            st_rows = conn.execute(
                """
                SELECT station_id, name, municipality, latest_temp_c, min_temp_24h_c,
                       max_temp_24h_c, humidity_pct, wind_kmh, precip_24h_mm, observed_at
                FROM ipma_stations_live
                WHERE uls = ?
                """,
                (region_id,),
            ).fetchall()
        else:
            st_rows = conn.execute(
                """
                SELECT station_id, name, municipality, latest_temp_c, min_temp_24h_c,
                       max_temp_24h_c, humidity_pct, wind_kmh, precip_24h_mm, observed_at
                FROM ipma_stations_live
                WHERE district = ?
                """,
                (region_id,),
            ).fetchall()
        stations = sorted([dict(r) for r in st_rows], key=lambda s: pt_sort_key(s.get("name", "")))

        if districts:
            ph = ",".join("?" for _ in districts)
            warn_rows = conn.execute(
                f"""
                SELECT area_code, district, awareness_type, level, start_time, end_time, text
                FROM ipma_warnings_live
                WHERE district IN ({ph}) AND level IN ('yellow', 'orange', 'red')
                """,
                tuple(districts),
            ).fetchall()
            warnings = sorted(
                [dict(r) for r in warn_rows],
                key=lambda w: (pt_sort_key(w.get("district", "")), pt_sort_key(w.get("awareness_type", ""))),
            )
        else:
            warnings = []

        latest_run = conn.execute(
            "SELECT run_id, cycle_label, details_json FROM self_improvement_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        region_eval = {}
        if latest_run and latest_run["details_json"]:
            try:
                det = json.loads(latest_run["details_json"])
                region_eval = det.get("per_uls", {}).get(region_id, {})
            except Exception:
                region_eval = {}
    finally:
        conn.close()

    lvl_lbl = level_to_label(reg["summary"]["peak_level_9d"])
    comunicado = _build_comunicado_text(region_id, lvl_lbl, reg["summary"], warnings)

    return {
        "level": lvl,
        "region_id": region_id,
        "today_date": state["today_date"],
        "today_win_idx": today_win_idx,
        "win_dates": state["win_dates"],
        "meta": meta,
        "champion_model": reg["champion_model"],
        "link_mode": reg.get("link_mode", "additive"),
        "tuned_lambda": reg.get("tuned_lambda", 45.0),
        "tuned_prior_weight": reg.get("tuned_prior_weight", 0.0),
        "tuned_ar_alpha": reg.get("tuned_ar_alpha", 0.0),
        "tuned_lgbm_weight": reg.get("tuned_lgbm_weight", 0.0),
        "provisional_cutoff_date": state.get("provisional_cutoff_date", ""),
        "bias_c": reg["bias_c"],
        "p25_cold": reg["p25_cold"],
        "p08_cold": reg["p08_cold"],
        "sigma_r": reg["sigma_r"],
        "summary": reg["summary"],
        "window_series": reg["window_series"],
        "municipalities": muns_out,
        "ipma_stations": stations,
        "ipma_warnings": warnings,
        "evaluation": region_eval,
        "comunicado_draft": comunicado,
    }


@app.get("/api/history/{level}/{region_id:path}")
def get_region_history(level: str, region_id: str, season: Optional[str] = Query(default=None)):
    state = _load_state()
    lvl = level.lower().strip()
    bucket = state["uls"] if lvl == "uls" else state["districts"]
    reg = bucket.get(region_id)
    if not reg:
        raise HTTPException(status_code=404, detail=f"Region not found: {level}/{region_id}")

    dates = state["dates"]
    fh = reg["full_history"]
    nat_mean = state.get("national_artic_mean", [0.0] * len(dates))

    target_season = season or (state["seasons"][-1] if state["seasons"] else "2026-2027")
    sel_idx = [i for i, d in enumerate(dates) if assign_winter_season(d) == target_season]
    if not sel_idx:
        sel_idx = list(range(max(0, len(dates) - 120), len(dates)))

    sel_dates = [dates[i] for i in sel_idx]

    return JSONResponse(
        _sanitize_json(
            {
                "level": lvl,
                "region_id": region_id,
                "season": target_season,
                "available_seasons": state["seasons"],
                "dates": sel_dates,
                "artic": [fh["artic"][i] for i in sel_idx],
                "artic_nacional_mean": [nat_mean[i] for i in sel_idx],
                "deaths_obs": [fh["deaths_obs"][i] for i in sel_idx],
                "baseline": [fh["baseline"][i] for i in sel_idx],
                "pred_deaths": [fh["pred_deaths"][i] for i in sel_idx],
                "tmin_c": [fh["tmin_c"][i] for i in sel_idx],
            }
        )
    )


@app.get("/api/audit/report")
def get_audit_report():
    conn = get_connection()
    try:
        db_sum = get_db_summary(conn)
        champ = get_meta(conn, "latest_champion_summary", {})
    finally:
        conn.close()
    report = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8")) if AUDIT_REPORT_PATH.exists() else {}
    return JSONResponse(
        _sanitize_json(
            {
                "champion_summary": champ,
                "db_summary": db_sum,
                "audit_report": report,
            }
        )
    )


@app.get("/api/global/live")
def get_global_live():
    p = DATA_GEO_DIR.parent / "cache" / "global_live_forecast_state.json"
    if not p.exists():
        return JSONResponse({"world": {}, "us_states": {}, "europe_nuts2": {}})
    return JSONResponse(_sanitize_json(json.loads(p.read_text(encoding="utf-8"))))


@app.get("/api/global/validation")
def get_global_validation():
    p = DATA_GEO_DIR.parent / "cache" / "global_multiscale_validation.json"
    if not p.exists():
        return JSONResponse({})
    return JSONResponse(_sanitize_json(json.loads(p.read_text(encoding="utf-8"))))


@app.get("/api/global/audit-ledger")
def get_global_audit_ledger():
    p = DATA_GEO_DIR.parent / "cache" / "methodological_audit_ledger.json"
    if not p.exists():
        return JSONResponse({})
    return JSONResponse(_sanitize_json(json.loads(p.read_text(encoding="utf-8"))))


@app.get("/api/geo/us-states")
def get_geo_us_states():
    p = DATA_GEO_DIR / "us_states.geojson"
    if not p.exists():
        raise HTTPException(status_code=404, detail="US states GeoJSON not cached yet")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))


@app.post("/api/sync")
async def trigger_live_sync():
    if _SYNC_LOCK.locked():
        return JSONResponse({"status": "busy", "message": "Sincronizacao ja em curso."})
    async with _SYNC_LOCK:
        res = await asyncio.to_thread(_run_full_sync_blocking)
        _load_state(force_reload=True)
        return JSONResponse({"status": "ok", "result": res})
