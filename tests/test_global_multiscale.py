"""Automated unit tests for ARTIC v1.0.0 canonical NB2 tensor-product DLNM, Cholesky REML mixmeta, and WIS/CRPS scoring."""

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from artic.engine import (
    LAG_BASIS_28D,
    _build_causal_pathogen_lookups,
    _nb2_params_from_mean_sd,
    apply_weather_scenario,
    cluster_bootstrap_mean,
    cold_exposure_basis,
    crps_nb2,
    fit_reml_mvmeta_blup,
    naive_climatology_forecast,
    nb2_intervals_and_pit,
    nb2_log_score_skill,
    persistence_scenario,
    spatial_cluster_id,
    weekly_weather_scenario_deltas,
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


def _toy_daily(n_days: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")  # 2024-01-01 is a Monday
    t = 5.0 + 4.0 * np.sin(np.arange(n_days) / 9.0) + rng.normal(0, 1.5, n_days)
    q = 4.0 + 0.3 * rng.normal(size=n_days)
    return {"date": dates, "tavg": t.astype(np.float32), "qv2m": q.astype(np.float32)}


def test_weather_scenario_identity_gives_zero_delta_and_persistence_does_not():
    daily = _toy_daily()
    clim = {"mmt_c": 18.0, "cold_scale_c": 20.0, "q35_gkg": 4.2}
    weeks = [pd.Timestamp("2024-02-05"), pd.Timestamp("2024-03-04")]
    ident = weekly_weather_scenario_deltas(daily, clim, weeks, lambda ws, t, q, tp, qp: (t, q))
    assert len(ident) == 2 and all(np.allclose(v, 0.0) for v in ident.values())
    pers = weekly_weather_scenario_deltas(daily, clim, weeks, persistence_scenario)
    assert any(np.abs(v[:6]).sum() > 1e-6 for v in pers.values())
    df = pd.DataFrame({"date": weeks, **{c: [0.1, 0.1] for c in ("cb_00", "cb_01", "cb_02", "cb_10", "cb_11", "cb_12", "dry_qv", "shock21")}})
    df_s, vm = apply_weather_scenario(df, pers)
    assert vm.all() and (df_s[["cb_00", "cb_10"]].to_numpy() >= 0.0).all()


def test_colder_scenario_increases_cold_crossbasis():
    daily = _toy_daily()
    clim = {"mmt_c": 18.0, "cold_scale_c": 20.0, "q35_gkg": 4.2}
    d = weekly_weather_scenario_deltas(daily, clim, [pd.Timestamp("2024-02-05")], lambda ws, t, q, tp, qp: (t - 5.0, q))
    v = next(iter(d.values()))
    assert v[0] > 0 and v[1] > 0, "5 C colder target week must raise acute and sub-acute linear cold terms"


def test_cluster_bootstrap_is_wider_than_unit_bootstrap_under_clustering():
    rng = np.random.default_rng(1)
    cl = np.repeat([f"C{i}" for i in range(10)], 50)
    vals = np.repeat(rng.normal(5.0, 4.0, 10), 50) + rng.normal(0, 0.5, 500)
    cb = cluster_bootstrap_mean(vals, list(cl), 3000, 1)
    idx = rng.integers(0, 500, size=(3000, 500))
    ub = np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])
    assert (cb["ci95"][1] - cb["ci95"][0]) > 3.0 * (ub[1] - ub[0])
    assert cb["n_clusters"] == 10
    assert spatial_cluster_id("US-NY", "US") == "US-MA" and spatial_cluster_id("FR101", "FR") == "FR"


def test_naive_climatology_uses_only_past_years():
    dt = pd.DatetimeIndex(pd.date_range("2012-01-02", periods=52 * 8, freq="7D"))
    y = np.full(len(dt), 100.0)
    y[dt.year == 2019] = 10000.0  # future spike must not leak into 2018 forecasts
    te = np.asarray(dt.year == 2018)
    mu, sd, ok = naive_climatology_forecast(dt, y, te)
    assert ok[te].all() and np.allclose(mu[te], 100.0)
