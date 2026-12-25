import numpy as np
import pytest

import graphavalanche as ga
from graphavalanche.criticality import _simulate
from graphavalanche.synthetic import catalog_from_profiles


@pytest.fixture(scope="module")
def critical():
    return catalog_from_profiles(ga.galton_watson(1.0, 20_000, seed=0))


@pytest.mark.parametrize("m", [0.6, 0.8, 0.95, 1.0])
def test_branching_ratio_recovers_m(m):
    c = catalog_from_profiles(ga.galton_watson(m, 20_000, seed=1))
    b = ga.compute_branching_ratio(c)
    assert b["sigma"] == pytest.approx(m, abs=0.02)
    assert b["sigma_pooled"] == pytest.approx(m, abs=0.02)
    assert ga.compute_branching_ratio(c, include_termination=False)["sigma"] > 1.05


def test_dropped_components_count_as_extinctions():
    x = np.random.default_rng(0).random((40, 3000)) < 0.02
    adj = ga.adjacency_from_coordinates(np.arange(40)[:, None] * [1, 0, 0], 1.0)
    ratio = [ga.compute_branching_ratio(ga.detect_avalanches(x.astype(float), adj, "fixed", 0.5,
                                                             min_size=k))["sigma"] for k in (1, 2, 4)]
    np.testing.assert_allclose(ratio, ratio[0])


def test_an_avalanche_cut_by_the_end_has_no_extinction():
    x = np.zeros((2, 5))
    x[:, 3:] = 1
    c = ga.detect_avalanches(x, ga.adjacency_full(2), "fixed", 0.5)
    assert list(ga.compute_branching_ratio(c)["ratios"]) == [1.0]


@pytest.mark.parametrize("m, b", [(0.6, 0.9), (0.9, 0.5), (0.97, 0.2)])
def test_regression_estimator_does_not_depend_on_subsampling(m, b):
    x = _simulate(m, b, 1, 60_000, np.random.default_rng(0))[0]
    r = ga.compute_branching_ratio_mr(x, n_bootstrap=0)
    assert r["m_hat"] == pytest.approx(m, abs=0.02) and r["b"] == pytest.approx(b, abs=0.05)


def test_regression_interval_covers_and_corrects_the_bias():
    hits, raw, corrected = 0, [], []
    for x in _simulate(0.95, 0.5, 40, 400, np.random.default_rng(1)):
        r = ga.compute_branching_ratio_mr(x, n_bootstrap=150)
        hits += r["m_ci"][0] <= 0.95 <= r["m_ci"][1]
        raw.append(r["m_hat"])
        corrected.append(r["m_corrected"])
    assert hits >= 32
    assert abs(np.median(corrected) - 0.95) < abs(np.median(raw) - 0.95) + 0.005


def test_regression_estimator_on_white_noise_and_constants():
    r = ga.compute_branching_ratio_mr(np.random.default_rng(0).standard_normal((20, 2000)))
    assert np.isnan(r["m_hat"]) or r["b"] < 0.15
    assert np.isnan(ga.compute_branching_ratio_mr(np.ones((3, 200)))["m_hat"])
    with pytest.raises(ValueError, match="finite"):
        ga.compute_branching_ratio_mr(np.array([[1.0, np.nan] * 50]))


def test_critical_branching_process(critical):
    r = ga.analyze_criticality(critical, compare=False)
    assert r["tau"].exponent == pytest.approx(1.5, abs=0.05)
    assert r["alpha"].exponent == pytest.approx(2.0, abs=0.15)
    assert r["scaling"]["gamma"] == pytest.approx(2.0, abs=0.15)
    assert r["dcc"] < 0.35
    assert r["kappa"] == pytest.approx(1.0, abs=0.02)
    assert r["dcc"] == pytest.approx(ga.compute_dcc(critical))


def test_kappa_moves_the_right_way():
    rng = np.random.default_rng(0)
    k = np.arange(1, 501)
    critical = rng.choice(k, 5000, p=k ** -1.5 / np.sum(k ** -1.5))
    heavy = rng.choice(k, 5000, p=k ** -1.0 / np.sum(k ** -1.0))
    small = rng.geometric(0.3, 5000)
    assert ga.compute_kappa(critical) == pytest.approx(1, abs=0.02)
    assert ga.compute_kappa(heavy) > 1.1
    assert ga.compute_kappa(small, x_max=500) < 0.95


def test_exponent_relation():
    r = ga.compute_exponent_relation(1.5, 2.0, 1.9)
    assert r["predicted_gamma"] == 2 and r["dcc"] == pytest.approx(0.1) and r["is_consistent"]
    assert not ga.compute_exponent_relation(1.5, 2.0, 1.2)["is_consistent"]
    assert np.isnan(ga.compute_exponent_relation(1.0, 2.0, 1.5)["dcc"])
    assert np.isnan(ga.compute_exponent_relation(np.nan, 2.0, 1.5)["dcc"])


def test_scaling_exponent():
    d = np.repeat(np.arange(1, 30), 5)
    r = ga.fit_size_duration_scaling(3 * d ** 1.7, d)
    assert r["gamma"] == pytest.approx(1.7) and r["r_squared"] == pytest.approx(1)
    assert np.isnan(ga.fit_size_duration_scaling([1, 2], [1, 1])["gamma"])
    assert np.isnan(ga.fit_size_duration_scaling([], [])["gamma"])


def test_excitation_proxy_has_the_right_sign():
    growing = catalog_from_profiles([np.array([1, 2, 4, 8])] * 20)
    dying = catalog_from_profiles([np.array([8, 4, 2, 1])] * 20)
    assert ga.compute_functional_ei_ratio(growing)["ei_proxy"] > 0
    assert ga.compute_functional_ei_ratio(growing)["regime"] == "excitation-dominant"
    assert ga.compute_functional_ei_ratio(dying)["ei_proxy"] < 0


@pytest.mark.parametrize("gamma", [1.3, 1.6, 2.0])
def test_collapse_recovers_gamma(gamma):
    rng = np.random.default_rng(0)
    profiles = []
    for d in (4, 6, 8, 12, 16, 24, 32):
        t = (np.arange(d) + 0.5) / d
        profiles += [rng.poisson(40 * d ** (gamma - 1) * 4 * t * (1 - t)) + 1 for _ in range(40)]
    r = ga.optimize_gamma_collapse(catalog_from_profiles(profiles), n_bootstrap=50)
    assert r["gamma_optimal"] == pytest.approx(gamma, abs=0.03)
    assert r["gamma_ci"][0] < r["gamma_optimal"] < r["gamma_ci"][1]
    assert np.ptp(r["collapse_errors"]) > 0.05                              # it depends on gamma


def test_collapse_of_the_critical_process(critical):
    assert ga.optimize_gamma_collapse(critical)["gamma_optimal"] == pytest.approx(2, abs=0.1)


def test_collapse_needs_enough_durations():
    r = ga.optimize_gamma_collapse(catalog_from_profiles([np.array([1, 2, 1, 1])] * 30))
    assert np.isnan(r["gamma_optimal"]) and r["best_collapse"] is None


def test_summary_is_text(critical):
    text = ga.summarize(ga.analyze_criticality(critical, compare=False), critical)
    assert "tau (size)" in text and text.isascii()
