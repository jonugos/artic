"""Automated unit tests for ARTIC v1.0.0 canonical NB2 tensor-product DLNM, Cholesky REML mixmeta, and WIS/CRPS scoring."""

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from artic.engine import (
    LAG_BASIS_28D,
    _build_causal_pathogen_lookups,
    _nb2_params_from_mean_sd,
    cold_exposure_basis,
    crps_nb2,
    fit_reml_mvmeta_blup,
    nb2_intervals_and_pit,
    nb2_log_score_skill,
    wis_nb2_decomposition,
)


def test_tensor_cross_basis_centered_at_mmt_and_unit_lag_weights():
    f_mmt = cold_exposure_basis(np.array([18.5, 22.0, 25.0]), mmt_c=18.5)
    assert np.allclose(f_mmt, 0.0), "Exposure basis must be identically zero at and above MMT"
    f_cold = cold_exposure_basis(np.array([8.5]), mmt_c=18.5)
    assert np.allclose(f_cold[0], [1.0, 1.0]), "10 C below MMT must yield [1.0, 1.0]"
    assert LAG_BASIS_28D.shape == (29, 3)
    assert np.allclose(LAG_BASIS_28D.sum(axis=0), 1.0, atol=1e-6), "Each lag basis column must sum to 1"


def test_crps_nb2_matches_exact_discrete_pmf_sum():
    y = np.array([12.0, 45.0, 180.0])
    mu = np.array([15.0, 40.0, 165.0])
    sig = np.array([5.5, 9.0, 24.0])
    approx = crps_nb2(y, mu, sig)
    n, p = _nb2_params_from_mean_sd(mu, sig)
    exact = []
    for yi, ni, pi in zip(y, n, p):
        k_max = int(max(yi + 10 * np.sqrt(ni * (1 - pi) / (pi ** 2)), 400))
        ks = np.arange(0, k_max + 1)
        cdf = nbinom.cdf(ks, ni, pi)
        exact.append(float(np.sum((cdf - (ks >= yi).astype(float)) ** 2)))
    assert np.allclose(approx, exact, rtol=0.03, atol=0.15)


def test_wis_nb2_decomposition_exact_additive_identity():
    y = np.array([10.0, 50.0, 220.0])
    mu = np.array([14.0, 42.0, 200.0])
    sig = np.array([5.0, 10.0, 25.0])
    res = wis_nb2_decomposition(y, mu, sig)
    assert np.all(res["dispersion"] >= 0.0)
    assert np.all(res["underprediction"] >= 0.0)
    assert np.all(res["overprediction"] >= 0.0)
    assert np.allclose(res["wis"], res["dispersion"] + res["underprediction"] + res["overprediction"], atol=1e-9)


def test_nb2_intervals_asymmetric_and_pit_bounded():
    y = np.array([5.0, 18.0, 100.0])
    mu = np.array([8.0, 15.0, 95.0])
    sig = np.array([4.5, 6.0, 18.0])
    lo50, hi50, lo95, hi95, pit = nb2_intervals_and_pit(y, mu, sig, seed=7)
    assert np.all(lo95 >= 0.0)
    assert np.all(lo95 <= lo50) and np.all(lo50 <= hi50) and np.all(hi50 <= hi95)
    assert (hi95[0] - mu[0]) > (mu[0] - lo95[0]), "Low-count NB2 95% PI must be right-skewed"
    assert np.all((pit >= 0.0) & (pit <= 1.0))
    ls = nb2_log_score_skill(y, mu, sig, mu * 1.15, sig * 1.1)
    assert np.isfinite(ls)


def test_cholesky_reml_mvmeta_monotonic_shrinkage():
    rng = np.random.default_rng(42)
    R, p = 24, 3
    uids = [f"U{i:02d}" for i in range(R)]
    meta = rng.normal(0.0, 1.0, size=(R, 2))
    true_b = 0.08 + 0.02 * meta[:, :1] + rng.normal(0.0, 0.015, size=(R, p))
    # First half small-variance (large regions), second half large-variance (small districts)
    V_list = [np.eye(p) * (0.0002 if i < R // 2 else 0.015) for i in range(R)]
    obs_b = np.array([true_b[i] + rng.normal(0.0, np.sqrt(np.diag(V_list[i]))) for i in range(R)])
    res = fit_reml_mvmeta_blup(uids, meta, obs_b, V_list, max_iter=25)
    sh_large = np.mean([res[uids[i]]["shrink_frac"] for i in range(R // 2)])
    sh_small = np.mean([res[uids[i]]["shrink_frac"] for i in range(R // 2, R)])
    assert sh_small > sh_large + 0.25, f"Small-count units must shrink more than large units ({sh_small} vs {sh_large})"


def test_causal_pathogen_lookup_ignores_future_spike():
    tks = [f"2022-W{w:02d}" for w in range(1, 53)] + [f"2023-W{w:02d}" for w in range(1, 53)] + [f"2024-W{w:02d}" for w in range(1, 20)]
    vals_base = [10.0 + (i % 5) for i in range(len(tks))]
    vals_spike = vals_base.copy()
    vals_spike[-1] = 5000.0  # post-cutoff future spike
    df_a = pd.DataFrame({"unit_id": "US-NY", "time_key": tks, "resp_adm": vals_base})
    df_b = pd.DataFrame({"unit_id": "US-NY", "time_key": tks, "resp_adm": vals_spike})
    _, us_a = _build_causal_pathogen_lookups(df_a, pd.DataFrame(), pd.DataFrame())
    _, us_b = _build_causal_pathogen_lookups(df_b, pd.DataFrame(), pd.DataFrame())
    assert abs(us_a["US-NY"]["2023-W50"] - us_b["US-NY"]["2023-W50"]) < 1e-9
