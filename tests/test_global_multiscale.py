"""Unit tests for ARTIC country-agnostic global, North American, and Pan-European district engine."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from artic_pt.config import DATA_CACHE_DIR
from artic_pt.global_model.engine import (
    _estimate_nb2_params,
    bioclimatic_zone,
    brier_skill_score,
    crps_gaussian,
    crpss_score,
)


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


def test_nb2_quadratic_variance_no_clipping_large_pop():
    rng = np.random.default_rng(7)
    mu = np.full(400, 25000.0)
    # 5% multiplicative overdispersion -> Var(Y) = 0.0025 * mu^2 >> 40 * mu
    y = rng.normal(mu, 0.05 * mu)
    phi, alpha = _estimate_nb2_params(y, mu, use_nb2=True)
    pred_sd = float(np.sqrt(phi * 25000.0 + alpha * (25000.0 ** 2)))
    assert pred_sd > 900.0, f"NB2 variance collapsed on large population: sd={pred_sd}"


def test_urban_anchors_and_provisional_right_censoring_if_cached():
    val_p = DATA_CACHE_DIR / "global_multiscale_validation.json"
    if val_p.exists():
        gv = json.loads(val_p.read_text(encoding="utf-8"))
        t1w = gv["tier1_global_weekly"]["per_unit"]
        t1m = gv["tier1_global_monthly"]["per_unit"]
        # Verify Russia, Canada, Australia, Japan, USA are placed in urban corridors (not tundra/desert/alpine peaks)
        if "RUS" in t1m:
            assert t1m["RUS"]["lon"] < 65.0, "RUS must anchor in urban Moscow/St. Petersburg corridor, not Siberian taiga"
        if "CAN" in t1w:
            assert t1w["CAN"]["lat"] < 52.0, "CAN must anchor in southern urban corridor, not Northern Alberta tundra"
        if "AUS" in t1w:
            assert t1w["AUS"]["lat"] < -28.0, "AUS must anchor in Sydney/Melbourne coastal corridor, not Outback desert"
        if "JPN" in t1m:
            assert t1m["JPN"]["zone"] != "Boreal / Nordic", "JPN must anchor in coastal Tokyo/Osaka, not Alpine peak"
        # Verify positive BSS across all 5 international cohorts
        for ck in (
            "tier1_global_weekly",
            "tier1_global_monthly",
            "tier2a_us_states",
            "tier2b_europe_nuts2",
            "tier3_europe_nuts3_districts",
        ):
            assert gv[ck]["summary"]["mean_crpss_pct"] > 0.0, f"{ck} mean CRPSS must be positive"
            assert gv[ck]["summary"]["pooled_bss"] > 0.0, f"{ck} pooled BSS must be positive"

    cdc_p = DATA_CACHE_DIR / "global" / "us_cdc_state_weekly.parquet"
    if cdc_p.exists():
        df_cdc = pd.read_parquet(cdc_p)
        # Verify trailing provisional CDC weeks are masked to NaN (zero right-censoring leakage)
        assert int(df_cdc["is_provisional"].sum()) > 0
        assert df_cdc.loc[df_cdc["is_provisional"], "deaths"].isna().all()

    live_p = DATA_CACHE_DIR / "global_live_forecast_state.json"
    if live_p.exists():
        lv = json.loads(live_p.read_text(encoding="utf-8"))
        us_cards = lv.get("us_states", {})
        if "US-NY" in us_cards:
            sig = us_cards["US-NY"]["fc_sigma_total_pct"]
            assert len(sig) == 14
            assert sig[-1] >= sig[0], "Compound NWP + NB2 uncertainty must not shrink from D+1 to D+14"
