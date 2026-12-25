import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import graphavalanche as ga  # noqa: E402
from graphavalanche import viz  # noqa: E402
from graphavalanche.clinical import SCALARS, _adjust  # noqa: E402
from graphavalanche.detection import Avalanche  # noqa: E402
from graphavalanche.synthetic import catalog_from_profiles  # noqa: E402


@pytest.fixture(scope="module")
def subject():
    s = ga.example_subject(seed=1)
    s["adj"] = ga.adjacency_from_sc(s["sc"], density=0.03)
    s["catalog"] = ga.detect_avalanches(s["timeseries"], s["adj"])
    return s


# -- surrogates ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def signals():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal((5, 300)), axis=1)
    return x - np.array([[0], [3], [40], [500], [0]]) + 0.5 * x[[0]]         # some means negative


@pytest.mark.parametrize("n", [300, 299])
def test_phase_surrogates_keep_spectrum_and_mean(signals, n):
    x = signals[:, :n]
    for f in (ga.generate_phase_surrogates, ga.generate_multivariate_phase_surrogates):
        y = f(x, 3)
        assert y.shape == (3, 5, n)
        np.testing.assert_allclose(np.abs(np.fft.rfft(y[1])), np.abs(np.fft.rfft(x)), rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(y.mean(axis=2)[0], x.mean(axis=1))


def test_only_the_multivariate_surrogate_keeps_the_covariance(signals):
    c = np.cov(signals)
    np.testing.assert_allclose(np.cov(ga.generate_multivariate_phase_surrogates(signals, 1)[0]), c)
    assert not np.allclose(np.cov(ga.generate_phase_surrogates(signals, 1)[0]), c, rtol=0.05)


def test_iaaft_keeps_amplitudes_and_nearly_the_spectrum(signals):
    y = ga.generate_iaaft_surrogates(signals, 1)[0]
    np.testing.assert_array_equal(np.sort(y, axis=1), np.sort(signals, axis=1))
    a, b = np.abs(np.fft.rfft(y)), np.abs(np.fft.rfft(signals))
    assert np.all(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1) < 0.03)


def test_circular_shift(signals):
    y = ga.generate_circular_shift_surrogates(signals, 1)[0]
    for a, b in zip(y, signals):
        assert any(np.array_equal(np.roll(b, k), a) for k in range(len(b)))


def test_surrogate_test(subject):
    kinds = ["phase_shuffled", "circular_shift"]
    r = ga.surrogate_criticality_test(subject["timeseries"], subject["adj"], surrogate_types=kinds,
                                      n_surrogates=19)
    assert list(r) == ["empirical", *kinds]
    v = r["circular_shift"]["n_avalanches"]
    assert v["n_valid"] == 19 and v["p_value"] == pytest.approx(0.1) and v["z_score"] < -3
    again = ga.surrogate_criticality_test(subject["timeseries"], subject["adj"], surrogate_types=kinds,
                                          n_surrogates=19, n_jobs=2)
    np.testing.assert_array_equal(v["surrogate_values"],
                                  again["circular_shift"]["n_avalanches"]["surrogate_values"])
    with pytest.raises(ValueError, match="unknown surrogate"):
        ga.surrogate_criticality_test(subject["timeseries"], subject["adj"], surrogate_types=["x"])


# -- transition matrices ---------------------------------------------------------------------

def chain_catalog():
    """Node 0 then node 1, three times; once node 0 dies alone, once 0 is followed by 1 and 2."""
    c = catalog_from_profiles([np.array([1, 1])] * 3 + [np.array([1])] + [np.array([1, 2])], n_nodes=3)
    steps = {(1, 1): [[0], [1]], (1,): [[0]], (1, 2): [[0], [1, 2]]}
    for a in c.avalanches:
        a.active_nodes_per_step = [np.array(v) for v in steps[tuple(a.temporal_profile)]]
    assert isinstance(c.avalanches[0], Avalanche)
    return c


def test_transition_probabilities():
    c = chain_catalog()
    np.testing.assert_allclose(ga.compute_atm(c)["atm"], [[0, 0.8, 0.2], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(ga.compute_atm(c, "row")["atm"][0], [0, 0.8, 0.2])
    np.testing.assert_allclose(ga.compute_atm(c, "none")["atm"][0], [0, 4, 1])
    r = ga.compute_atm(c, "global")
    assert r["atm"].sum() == pytest.approx(1) and r["n_transitions"] == 5
    assert r["transition_entropy"] == pytest.approx(-(0.8 * np.log2(0.8) + 0.2 * np.log2(0.2)))


def test_atm_matches_a_loop(subject):
    c, n = subject["catalog"], subject["catalog"].n_nodes
    counts = np.zeros((n, n))
    for a in c.avalanches:
        for now, nxt in zip(a.active_nodes_per_step, a.active_nodes_per_step[1:]):
            counts[np.ix_(now, nxt)] += 1
    r = ga.compute_atm(c, "none")
    np.testing.assert_array_equal(r["atm"], counts)
    assert ga.compute_atm(c)["atm"].max() <= 1


def test_atm_correlation():
    rng = np.random.default_rng(0)
    sc = rng.random((40, 40)) * (rng.random((40, 40)) < 0.3)
    sc = np.triu(sc, 1) + np.triu(sc, 1).T
    r = ga.atm_sc_correlation(sc + 0.01 * rng.random((40, 40)), sc)
    assert r["r"] > 0.5 and r["p_value"] == pytest.approx(1 / 1001) and r["n_pairs"] == 780
    p = [ga.atm_sc_correlation(rng.random((30, 30)), sc[:30, :30], n_permutations=99, seed=s)["r"]
         for s in range(30)]
    assert abs(np.mean(p)) < 0.03                                 # sparse zeros add no correlation
    a = np.triu(sc, 1)                                            # information in one triangle only
    assert ga.atm_sc_correlation(a, sc)["r"] == pytest.approx(ga.atm_sc_correlation(a.T, sc)["r"])


# -- subjects and groups ---------------------------------------------------------------------

def test_profile_always_has_every_measure(subject):
    full = ga.subject_criticality_profile(subject["timeseries"], subject["adj"], "a")
    empty = ga.subject_criticality_profile(np.random.default_rng(0).standard_normal((5, 60)),
                                           ga.adjacency_full(5), "b", threshold_value=4)
    assert set(full) == set(empty) and set(SCALARS) <= set(full)
    assert empty["regime"] == "insufficient_data" and np.isnan(empty["tau"])
    assert np.isfinite([full[k] for k in ("tau", "alpha", "gamma_fit", "sigma_mr", "kappa")]).all()
    json.dumps({k: full[k] for k in SCALARS})                     # plain numbers


def test_group_comparison_signs_and_effect_size():
    rng = np.random.default_rng(0)
    a, b = rng.normal(2, 1, 9), rng.normal(0, 1, 12)
    r = ga.group_comparison([{"tau": v} for v in a], [{"tau": v} for v in b])
    t = r["tau"]
    pooled = np.sqrt((8 * a.var(ddof=1) + 11 * b.var(ddof=1)) / 19)
    assert t["cohens_d"] == pytest.approx((a.mean() - b.mean()) / pooled)
    wins = np.mean(a[:, None] > b) - np.mean(a[:, None] < b)
    assert t["rank_biserial_r"] == pytest.approx(wins) and wins > 0
    assert t["group1_std"] == pytest.approx(a.std(ddof=1))
    assert r["alpha"] == {"insufficient_data": True}


def test_adjusted_p_values():
    holm, fdr = _adjust(np.array([0.01, 0.04, 0.03, 0.005]))
    np.testing.assert_allclose(holm, [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(fdr, [0.02, 0.04, 0.04, 0.02])


def test_sensitivity(subject):
    r = ga.threshold_sensitivity_analysis(subject["timeseries"], subject["adj"], [1.0, 2.0, 6.0],
                                          ["above_threshold", "local_peak"])
    a = r["above_threshold"]
    assert a["n_avalanches"][0] == subject["catalog"].n_avalanches
    assert a["frac_active"][0] > a["frac_active"][1] and np.isnan(a["tau"][2])
    assert a["threshold_nearest_sigma_1"] in (1.0, 2.0)


# -- synthetic data --------------------------------------------------------------------------

def test_connectome():
    b = ga.modular_connectome(120, density=0.1, seed=3)
    sc = b["sc"]
    np.testing.assert_array_equal(sc, sc.T)
    assert np.count_nonzero(np.triu(sc)) == round(0.1 * 120 * 119 / 2) and len(set(b["modules"])) == 7
    same = b["modules"][:, None] == b["modules"]
    assert sc[same].mean() > 2 * sc[~same].mean()


def test_network_process_follows_m():
    sc = ga.modular_connectome(150, seed=0)["sc"]
    m = [ga.compute_branching_ratio_mr(ga.branching_network(sc, m=k, drive=5e-4, n_timepoints=20_000),
                                       n_bootstrap=0)["m_hat"] for k in (0.5, 0.8, 0.95)]
    np.testing.assert_allclose(m, [0.5, 0.79, 0.92], atol=0.04)


# -- figures ---------------------------------------------------------------------------------

def test_every_figure(subject, tmp_path):
    ts, adj, c = subject["timeseries"], subject["adj"], subject["catalog"]
    r = ga.analyze_criticality(c, ts)
    collapse = ga.optimize_gamma_collapse(c)
    profiles = []
    for i in range(8):
        s = ga.example_subject(m=0.95 if i % 2 else 0.6, n_nodes=100, n_timepoints=250, seed=i)
        p = ga.subject_criticality_profile(s["timeseries"], ga.adjacency_from_sc(s["sc"], density=0.04),
                                           f"s{i}", compute_doubly_truncated=False)
        profiles.append({**p, "group": "ab"[i % 2]})
    classic = ga.detect_avalanches_classic(ts, threshold_value=2.2)
    atm = ga.compute_atm(c)["atm"]
    surrogates = ga.surrogate_criticality_test(ts, adj, n_surrogates=5)
    before = dict(plt.rcParams)
    figures = {
        "plot_criticality_panel": (c, r, collapse),
        "plot_method_comparison": (c, classic, r, ga.analyze_criticality(classic)),
        "plot_sensitivity": (ga.threshold_sensitivity_analysis(ts, adj, [1, 1.5, 2]),),
        "plot_group_comparison": (ga.group_comparison(profiles[::2], profiles[1::2]),),
        "plot_criticality_spectrum": (profiles,), "plot_criticality_radar": (profiles[:3],),
        "plot_correlation_heatmap": (profiles,), "plot_avalanche_raster": (ts, c),
        "plot_atm_heatmap": (atm, subject["sc"], subject["modules"]),
        "plot_atm_network": (atm, subject["coords"]), "plot_surrogate_comparison": (surrogates,),
        "plot_xmin_sensitivity": (ga.sensitivity_xmin(c.sizes),),
        "plot_shape_collapse_landscape": (collapse,),
        "plot_distribution_comparison": (c.sizes, r["tau"]),
        "plot_exponent_relation": (r["tau"].exponent, r["alpha"].exponent, r["scaling"]["gamma"]),
        "plot_branching_timecourse": (c,), "plot_subject_dashboard": (profiles[1],),
    }
    assert set(figures) == {n for n in viz.__all__ if n.startswith("plot_")}
    for name, args in figures.items():
        fig = getattr(viz, name)(*args)
        fig.canvas.draw()
        assert all(not ax.get_title() for ax in fig.axes), name
        assert len(fig.caption) > 60
        plt.close(fig)
    assert dict(plt.rcParams) == before
    fig = viz.plot_xmin_sensitivity(ga.sensitivity_xmin(c.sizes), save_path=tmp_path / "x" / "f.png")
    assert (tmp_path / "x" / "f.txt").read_text().strip() == fig.caption
    plt.close(fig)


def test_empty_results_still_draw():
    c = ga.detect_avalanches(np.zeros((4, 60)) + np.eye(4, 60), ga.adjacency_full(4), "fixed", 5)
    fig = viz.plot_criticality_panel(c, ga.analyze_criticality(c))
    fig.canvas.draw()
    plt.close(fig)


def test_histogram_is_a_probability_per_integer():
    x = ga.sample_powerlaw(100_000, 2.0, 1, np.random.default_rng(0))
    centers, p = viz.logbin_histogram(x)
    assert centers[0] == 1 and p[0] == pytest.approx(6 / np.pi ** 2, abs=0.01)
