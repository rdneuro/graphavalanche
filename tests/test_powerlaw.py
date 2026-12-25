import numpy as np
import pytest
from scipy import special

import graphavalanche as ga
from graphavalanche.powerlaw import _ks, _log_norm_truncated


@pytest.mark.parametrize("alpha, x_min", [(1.5, 1), (2.0, 1), (2.7, 4)])
def test_sampler_is_exact(alpha, x_min):
    x = ga.sample_powerlaw(200_000, alpha, x_min, np.random.default_rng(0))
    k = np.arange(x_min, x_min + 6)
    expected = k ** -alpha / special.zeta(alpha, x_min)
    observed = (x[:, None] == k).mean(axis=0)
    np.testing.assert_allclose(observed, expected, atol=0.005)
    assert x.min() == x_min


@pytest.mark.parametrize("alpha, x_min", [(1.5, 1), (2.0, 1), (2.5, 3)])
def test_exponent_and_cutoff_are_recovered(alpha, x_min):
    fits = [ga.fit_powerlaw_discrete(ga.sample_powerlaw(2000, alpha, x_min, np.random.default_rng(s)),
                                     compare=False) for s in range(20)]
    exponents = np.array([f.exponent for f in fits])
    assert abs(exponents.mean() - alpha) < 0.03
    assert np.median([f.x_min for f in fits]) == x_min
    fixed = [ga.fit_powerlaw_discrete(ga.sample_powerlaw(2000, alpha, x_min, np.random.default_rng(s)),
                                      x_min=x_min, compare=False) for s in range(60)]
    spread = np.std([f.exponent for f in fixed])
    assert spread == pytest.approx(np.mean([f.stderr for f in fixed]), rel=0.3)


def test_cutoff_is_found_above_a_body():
    rng = np.random.default_rng(1)
    x = np.r_[rng.integers(1, 10, 1500), ga.sample_powerlaw(1500, 2.5, 10, rng)]
    f = ga.fit_powerlaw_discrete(x, compare=False)
    assert 8 <= f.x_min <= 13 and f.exponent == pytest.approx(2.5, abs=0.15)


def test_ks_with_ties_matches_a_direct_computation():
    x = np.sort(ga.sample_powerlaw(300, 2.0, 1, np.random.default_rng(0)))
    k = np.arange(1, x.max() + 1)
    cdf = np.cumsum(k ** -2.0) / special.zeta(2.0, 1)
    ecdf = np.searchsorted(x, k, side="right") / len(x)
    assert _ks(x, 2.0, 1) == pytest.approx(np.abs(cdf - ecdf).max(), abs=1e-9)


def test_goodness_of_fit_accepts_a_power_law_and_rejects_a_geometric():
    p = []
    for s in range(30):
        x = ga.sample_powerlaw(400, 2.0, 1, np.random.default_rng(s))
        p.append(ga.bootstrap_powerlaw_pvalue(x, ga.fit_powerlaw_discrete(x, compare=False), 60, seed=s))
    assert 0.35 < np.mean(p) < 0.65 and np.mean(np.array(p) < 0.1) < 0.3
    x = np.random.default_rng(0).geometric(0.15, 500)
    f = ga.fit_powerlaw_discrete(x, x_min=1, compare=False)
    assert ga.bootstrap_powerlaw_pvalue(x, f, 100) < 0.05
    assert f.p_value < 0.05


def test_comparisons():
    rng = np.random.default_rng(0)
    c = ga.fit_powerlaw_discrete(ga.sample_powerlaw(2000, 2.0, 1, rng), x_min=1).comparisons
    assert set(c) == {"truncated_pl", "lognormal", "exponential", "stretched_exp", "gamma"}
    assert c["exponential"]["preferred"] == "power_law"
    assert all(c[k]["preferred"] == "undecided" for k in ("truncated_pl", "lognormal", "stretched_exp"))
    c = ga.fit_powerlaw_discrete(rng.geometric(0.1, 1000), x_min=1).comparisons
    assert all(c[k]["preferred"] == k for k in c)
    # a geometric is a discretized exponential, and the richer families can only tie with it
    best = max(-v["R"] for v in c.values())
    assert best - -c["exponential"]["R"] < 3


def test_rivals_rarely_beat_a_true_power_law():
    wrong = 0
    for s in range(40):
        x = ga.sample_powerlaw(300, 2.2, 2, np.random.default_rng(s))
        c = ga.fit_powerlaw_discrete(x, x_min=2).comparisons
        wrong += any(v["preferred"] not in ("power_law", "undecided") for v in c.values())
    assert wrong <= 6


def test_agreement_with_the_powerlaw_package():
    powerlaw = pytest.importorskip("powerlaw")
    x = ga.sample_powerlaw(1000, 2.2, 2, np.random.default_rng(5))
    ours = ga.fit_powerlaw_discrete(x, x_min=2)
    theirs = powerlaw.Fit(x, discrete=True, xmin=2, estimate_discrete=False, verbose=False)
    assert ours.exponent == pytest.approx(theirs.power_law.alpha, abs=2e-3)
    assert ours.ks_statistic == pytest.approx(theirs.power_law.D, abs=1e-3)
    r, _ = theirs.distribution_compare("power_law", "exponential")
    assert ours.comparisons["exponential"]["R"] == pytest.approx(r, rel=1e-3)


@pytest.mark.parametrize("alpha", [0.8, 1.5, 2.2])
def test_doubly_truncated(alpha):
    k = np.arange(1, 201)
    p = k ** -alpha / np.sum(k ** -alpha)
    fits = [ga.fit_powerlaw_doubly_truncated(np.random.default_rng(s).choice(k, 800, p=p), seed=s,
                                             compare=False) for s in range(12)]
    assert np.mean([f.exponent for f in fits]) == pytest.approx(alpha, abs=0.06)
    assert all(f.p_value >= 0.2 and f.x_max <= 200 for f in fits)


def test_doubly_truncated_says_when_nothing_fits():
    x = np.repeat([1, 2, 3, 4, 5, 6, 7, 8], [5, 400, 5, 400, 5, 400, 5, 400])
    assert np.isnan(ga.fit_powerlaw_doubly_truncated(x).exponent)


def test_truncated_normalization_matches_a_direct_sum():
    for a, lam, x_min in ((1.5, 1e-3, 1), (2.5, 1e-5, 3), (0.5, 1e-2, 1)):
        k = np.arange(x_min, int(60 / lam), dtype=float)
        direct = np.log(np.sum(k ** -a * np.exp(-lam * k)))
        assert _log_norm_truncated(a, lam, x_min, np.inf) == pytest.approx(direct, abs=1e-6)


def test_too_little_or_wrong_data():
    assert np.isnan(ga.fit_powerlaw_discrete([1, 2, 3]).exponent)
    assert np.isnan(ga.fit_powerlaw_discrete([]).exponent)
    assert np.isnan(ga.fit_powerlaw_discrete([4] * 30).exponent)
    assert np.isnan(ga.fit_powerlaw_discrete(np.arange(1, 30), x_min=25).exponent)
    with pytest.raises(ValueError, match="integers"):
        ga.fit_powerlaw_discrete(np.linspace(1, 9, 30))


def test_sensitivity_agrees_with_the_fit():
    x = ga.sample_powerlaw(800, 1.8, 1, np.random.default_rng(2))
    s, f = ga.sensitivity_xmin(x), ga.fit_powerlaw_discrete(x, compare=False, max_candidates=10 ** 6)
    assert s["optimal_x_min"] == f.x_min
    assert s["ks_values"].min() == pytest.approx(f.ks_statistic)
    assert ga.sensitivity_xmin([1, 2])["optimal_x_min"] is None
