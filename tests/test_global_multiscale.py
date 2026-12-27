"""Unit tests for ARTIC continuously updated country-agnostic Log-NB2 Cross-Basis DLNM-BLUP engine."""

import json

import numpy as np
import pandas as pd

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.data_sources import dewpoint_to_qv2m_gkg
from artic_pt.global_model.engine import (
    _build_pathogen_lookups,
    _estimate_nb2_params,
    _fit_multivariate_blup_meta,
    _nb2_params_from_mean_sd,
    bioclimatic_zone,
    brier_skill_score,
    crps_gaussian,
    crps_nb2,
    crpss_score,
    nb2_intervals_and_pit,
)
from scipy.stats import nbinom


def test_crps_nb2_matches_exact_discrete_pmf_sum():
    y = np.array([12.0, 45.0, 180.0])
    mu = np.array([15.0, 40.0, 170.0])
    sig = np.array([5.5, 9.5, 22.0])
    approx = crps_nb2(y, mu, sig)
    n, p = _nb2_params_from_mean_sd(mu, sig)
    exact = []
    for yi, ni, pi in zip(y, n, p):
        k_max = int(nbinom.ppf(0.9999, ni, pi)) + 15
        ks = np.arange(0, k_max + 1)
        cdf = nbinom.cdf(ks, ni, pi)
        exact.append(float(np.sum((cdf - (ks >= yi).astype(float)) ** 2)))
    rel_err = np.abs(approx - np.array(exact)) / np.maximum(np.array(exact), 1e-6)
    assert float(np.max(rel_err)) < 0.015, f"crps_nb2 diverged from exact PMF sum: {rel_err}"


def test_nb2_intervals_asymmetric_and_pit_bounded():
    y = np.array([8.0, 22.0, 120.0])
    mu = np.array([10.0, 20.0, 115.0])
    sig = np.array([5.0, 7.0, 18.0])
    lo, hi, pit = nb2_intervals_and_pit(y, mu, sig, seed=7)
    assert np.all(lo >= 0.0)
    assert np.all(hi > mu)
    assert np.all((pit >= 0.0) & (pit <= 1.0))


def test_zero_leakage_pathogen_lookup_ignores_future_spike():
    tks = [f"2022-W{w:02d}" for w in range(1, 53)] + [f"2024-W{w:02d}" for w in range(1, 21)]
    nhsn_base = pd.DataFrame({"unit_id": "US-XX", "time_key": tks, "resp_adm": [10.0] * 52 + [10.0] * 20})
    nhsn_spike = nhsn_base.copy()
    nhsn_spike.loc[nhsn_spike["time_key"] >= "2024-W10", "resp_adm"] = 9999.0
    empty_f = pd.DataFrame(columns=["COUNTRY_CODE", "time_key", "pos_rate", "log_det"])
    empty_e = pd.DataFrame(columns=["iso3", "time_key", "pos_comp", "ili_rate", "ari_rate"])
    _, _, m0 = _build_pathogen_lookups(empty_f, empty_e, nhsn_base)
    _, _, m1 = _build_pathogen_lookups(empty_f, empty_e, nhsn_spike)
    assert abs(m0["US-XX"]["2024-W05"] - m1["US-XX"]["2024-W05"]) < 1e-9, "Future spike leaked into past normalization!"


def test_crps_and_crpss_proper_scoring():
    rng = np.random.default_rng(42)
    y = rng.normal(100.0, 12.0, size=500)
    c_good = crps_gaussian(y, np.full_like(y, 100.0), np.full_like(y, 12.0))
    c_bad = crps_gaussian(y, np.full_like(y, 118.0), np.full_like(y, 20.0))
    assert float(np.mean(c_good)) < float(np.mean(c_bad))
    skill = crpss_score(y, np.full_like(y, 100.0), np.full_like(y, 12.0), np.full_like(y, 118.0), np.full_like(y, 20.0))
    assert skill > 20.0


def test_brier_skill_score():
    y_bin = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    bs_good, bss_good = brier_skill_score(y_bin, np.array([0.1, 0.1, 0.2, 0.8, 0.9, 0.9]))
    bs_clim, bss_clim = brier_skill_score(y_bin, np.full(6, 0.5))
    assert bs_good < bs_clim
    assert bss_good > 0.7
    assert abs(bss_clim) < 1e-9


def test_bioclimatic_zone_hemisphere_classification():
    assert bioclimatic_zone(60.0, -4.0) == "Boreal / Nordic"
    assert bioclimatic_zone(50.0, 2.5) == "Temperate Continental"
    assert bioclimatic_zone(38.7, 11.5) == "Mediterranean / Warm Temperate"
    assert bioclimatic_zone(-33.5, 10.5) == "Mediterranean / Warm Temperate"
    assert bioclimatic_zone(5.0, 26.0) == "Tropical"


def test_dewpoint_to_qv2m_thermodynamics():
    qv_cold = float(dewpoint_to_qv2m_gkg(np.array([-5.0]), elev_m=100.0)[0])
    qv_mild = float(dewpoint_to_qv2m_gkg(np.array([15.0]), elev_m=100.0)[0])
    assert 2.0 < qv_cold < 3.5
    assert 9.5 < qv_mild < 12.0
    assert qv_mild > 3.0 * qv_cold


def test_nb2_quadratic_variance_no_clipping_large_pop():
    rng = np.random.default_rng(7)
    mu = np.full(400, 25000.0)
    y = rng.normal(mu, 0.05 * mu)
    phi, alpha = _estimate_nb2_params(y, mu, use_nb2=True)
    pred_sd = float(np.sqrt(phi * 25000.0 + alpha * (25000.0 ** 2)))
    assert pred_sd > 900.0, f"NB2 variance collapsed on large population: sd={pred_sd}"


def test_multivariate_blup_precision_shrinkage():
    uids = [f"R{i}" for i in range(12)]
    meta = np.column_stack([np.linspace(0.0, 12.0, 12), np.full(12, 12.0), np.full(12, 19.0)])
    betas = np.column_stack([0.05 + 0.002 * meta[:, 0], np.full(12, 0.03)])
    vars_mat = np.vstack([np.full((11, 2), 0.0002), np.array([[0.25, 0.25]])])
    out = _fit_multivariate_blup_meta(uids, meta, betas, vars_mat)
    assert "_meta_diagnostics" in out
    assert out["R11"]["blup_shrink_w"][0] > out["R0"]["blup_shrink_w"][0]
    assert out["R11"]["blup_shrink_w"][0] > 0.5


def test_continuous_freshness_urban_anchors_and_benchmarks_if_cached():
    val_p = DATA_CACHE_DIR / "global_multiscale_validation.json"
    if val_p.exists():
        gv = json.loads(val_p.read_text(encoding="utf-8"))
        assert gv["data_freshness"]["all_cohorts_weekly"] is True
        assert gv["data_freshness"]["world_mortality_csv_removed"] is True
        assert gv["data_freshness"]["oecd_eu_latest_week"] >= "2026-W20"
        t1w = gv["tier1_global_weekly"]["per_unit"]
        if "CAN" in t1w:
            assert t1w["CAN"]["lat"] < 52.0
        if "AUS" in t1w:
            assert t1w["AUS"]["lat"] < -28.0
        for ck in (
            "tier1_global_weekly",
            "tier2a_us_states",
            "tier2b_europe_nuts2",
            "tier3_europe_nuts3_districts",
        ):
            s = gv[ck]["summary"]
            bm = gv[ck]["competing_benchmarks"]
            assert s["mean_crpss_pct"] > 0.0, f"{ck} mean CRPSS must be positive"
            assert s["pooled_bss"] > 0.0, f"{ck} pooled BSS must be positive"
            assert s["mean_crpss_pct"] > bm["pure_temp_dlnm_blup_crpss_pct"], f"{ck} must beat Pure-Temp DLNM-BLUP"

    cdc_p = DATA_CACHE_DIR / "global" / "us_cdc_state_weekly.parquet"
    if cdc_p.exists():
        df_cdc = pd.read_parquet(cdc_p)
        assert int((df_cdc["year"] <= 2019).sum()) > 5000, "US CDC must include 2014 - 2019 pre-COVID history"
        assert int(df_cdc["is_provisional"].sum()) > 0
        assert df_cdc.loc[df_cdc["is_provisional"], "deaths"].isna().all()

    live_p = DATA_CACHE_DIR / "global_live_forecast_state.json"
    if live_p.exists():
        lv = json.loads(live_p.read_text(encoding="utf-8"))
        us_cards = lv.get("us_states", {})
        if "US-NY" in us_cards:
            sig = us_cards["US-NY"]["fc_sigma_total_pct"]
            assert len(sig) == 14
            assert sig[-1] >= sig[0]
