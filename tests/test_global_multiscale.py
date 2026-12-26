"""Unit tests for ARTIC country-agnostic global & pan-European multi-scale engine and proper scoring rules."""

import numpy as np

from artic_pt.global_model.engine import (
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
