"""Discrete power-law fits of avalanche sizes and durations.

Exponents come from maximum likelihood on the integers above a cutoff ``x_min`` (Clauset,
Shalizi and Newman 2009), optionally below an upper cutoff ``x_max`` as well (Deluca and Corral
2013). Goodness of fit is judged by refitting synthetic datasets drawn from the fitted law, and
rival distributions are compared on the same support by likelihood ratio.

Reading the results: a LARGE goodness-of-fit p-value means the power law is not rejected, and a
comparison only counts when its p-value is SMALL. A plausible power law is not evidence of
criticality by itself; thresholded noise can produce one (Touboul and Destexhe 2010).

References
----------
Clauset, Shalizi and Newman (2009) SIAM Rev 51:661. Vuong (1989) Econometrica 57:307.
Deluca and Corral (2013) Acta Geophys 61:1351. Klaus, Yu and Plenz (2011) PLoS ONE 6:e19779.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Optional

import numpy as np
from scipy import optimize, special, stats

MIN_TAIL = 10
_GRID = np.linspace(1.002, 8.0, 7001)              # exponents of the unbounded law
_GRID_BOUNDED = np.linspace(0.0, 8.0, 4001)        # a bounded law may be flatter than 1
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(100)


@dataclass
class PowerLawFit:
    """A fitted power law ``P(x) ~ x ** -exponent`` for ``x_min <= x <= x_max``.

    ``p_value`` is filled by the goodness-of-fit test, ``comparisons`` by the likelihood-ratio
    tests, and ``x_min_fixed`` tells whether the lower cutoff was given or chosen from the data.
    """

    exponent: float
    x_min: int = 1
    x_max: float = np.inf
    n_tail: int = 0
    ks_statistic: float = np.nan
    p_value: float = np.nan
    loglikelihood: float = np.nan
    comparisons: dict = field(default_factory=dict)
    data_range: tuple = (0, 0)
    stderr: float = np.nan
    x_min_fixed: bool = False


def _clean(data) -> np.ndarray:
    x = np.asarray(data, dtype=float).ravel()
    if not np.isfinite(x).all():
        raise ValueError("data has NaN or infinite values")
    if np.any(x != np.round(x)):
        raise ValueError("data must be integers (avalanche sizes or durations); use a "
                         "continuous fit, for example the powerlaw package, for other data")
    return np.sort(x[x > 0]).astype(np.int64)


# -- likelihood ------------------------------------------------------------------------------

@lru_cache(maxsize=2048)
def _slope_table(x_min: int):
    """Mean of log(x) under the unbounded law, for every exponent of the grid."""
    h = 1e-4
    mean_log = -(np.log(special.zeta(_GRID + h, x_min)) - np.log(special.zeta(_GRID - h, x_min))) / (2 * h)
    return mean_log[::-1], _GRID[::-1]                              # increasing in mean_log


def _mle(tail: np.ndarray, x_min: int) -> float:
    """Exponent whose expected log(x) equals the observed one; NaN when there is none."""
    mean_log = np.log(tail).mean()
    table, alphas = _slope_table(int(x_min))
    if not table[0] < mean_log < table[-1]:
        return np.nan
    return float(np.interp(mean_log, table, alphas))


def _sf(x, alpha, x_min):
    """P(X >= x) of the unbounded law."""
    return special.zeta(alpha, np.asarray(x, float)) / special.zeta(alpha, x_min)


def _ks(tail: np.ndarray, alpha: float, x_min: int) -> float:
    """Largest gap between the empirical and the fitted distribution, over all integers."""
    u, counts = np.unique(tail, return_counts=True)
    emp = np.cumsum(counts) / len(tail)
    at = 1.0 - _sf(u + 1, alpha, x_min)                             # P(X <= u)
    before = 1.0 - _sf(u, alpha, x_min)                             # P(X <= u - 1)
    return float(max(np.abs(emp - at).max(), np.abs(np.r_[0.0, emp[:-1]] - before).max()))


def _loglik(tail, alpha, x_min):
    return -alpha * np.log(tail) - np.log(special.zeta(alpha, x_min))


def _stderr(alpha, x_min, n):
    """Asymptotic standard error, from the variance of log(x) under the fitted law."""
    h = 1e-3
    lz = np.log(special.zeta(np.array([alpha - h, alpha, alpha + h]), x_min))
    return float(1.0 / np.sqrt(n * (lz[0] - 2 * lz[1] + lz[2]) / h ** 2))


def _best_cutoff(x: np.ndarray, candidates) -> tuple:
    best = (np.inf, np.nan, None)
    for c in candidates:
        tail = x[np.searchsorted(x, c):]
        alpha = _mle(tail, c)
        if np.isfinite(alpha):
            ks = _ks(tail, alpha, c)
            if ks < best[0]:
                best = (ks, alpha, int(c))
    return best


def _candidates(x, x_min_range, max_candidates):
    if len(x) < MIN_TAIL:
        return np.array([], int)
    cand = np.unique(x[:len(x) - MIN_TAIL + 1])
    if x_min_range is not None:
        cand = cand[(cand >= x_min_range[0]) & (cand <= x_min_range[1])]
    if len(cand) > max_candidates:
        cand = cand[np.unique(np.linspace(0, len(cand) - 1, max_candidates).astype(int))]
    return cand


def fit_powerlaw_discrete(data: np.ndarray, x_min: Optional[int] = None,
                          x_min_range: Optional[tuple] = None, compare: bool = True,
                          max_candidates: int = 100) -> PowerLawFit:
    """Fit a power law to the upper tail of integer data.

    Parameters
    ----------
    data : positive integers; zeros and negative values are dropped.
    x_min : lower cutoff. Default: the observed value that minimizes the Kolmogorov-Smirnov
        distance, among those that leave at least 10 events above them.
    x_min_range : (low, high) limits for that search.
    compare : also run :func:`compare_distributions`.
    max_candidates : at most this many cutoffs are tried.

    Returns
    -------
    A :class:`PowerLawFit`; its exponent is NaN when there are fewer than 10 events or they do
    not decay.
    """
    x = _clean(data)
    data_range = (int(x[0]), int(x[-1])) if len(x) else (0, 0)
    if x_min is None:
        ks, alpha, cut = _best_cutoff(x, _candidates(x, x_min_range, max_candidates))
    else:
        cut = int(x_min)
        ks, alpha, found = _best_cutoff(x, [cut] if (x >= cut).sum() >= MIN_TAIL else [])
        cut = cut if found is None else found
    if cut is None or not np.isfinite(alpha):
        return PowerLawFit(np.nan, x_min=cut or 1, data_range=data_range,
                           x_min_fixed=x_min is not None)
    tail = x[np.searchsorted(x, cut):]
    fit = PowerLawFit(alpha, x_min=cut, n_tail=len(tail), ks_statistic=ks,
                      loglikelihood=float(_loglik(tail, alpha, cut).sum()), data_range=data_range,
                      stderr=_stderr(alpha, cut, len(tail)), x_min_fixed=x_min is not None)
    if compare:
        fit.comparisons = compare_distributions(x, fit)
    return fit


def sample_powerlaw(n: int, exponent: float, x_min: int = 1,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Draw ``n`` integers from the exact discrete power law above ``x_min``."""
    rng = np.random.default_rng() if rng is None else rng
    u = 1.0 - rng.random(int(n))                                    # survival, in (0, 1]
    lo = np.full(int(n), float(x_min))
    hi = 2.0 * lo
    grow = _sf(hi, exponent, x_min) >= u
    while grow.any():                                               # bracket, then bisect
        lo[grow] = hi[grow]
        hi[grow] *= 2.0
        grow = (_sf(hi, exponent, x_min) >= u) & (hi < 2.0 ** 52)
    while np.any(hi - lo > 1):
        mid = np.floor(0.5 * (lo + hi))
        up = _sf(mid, exponent, x_min) >= u
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return lo.astype(np.int64)


# -- goodness of fit -------------------------------------------------------------------------

def bootstrap_powerlaw_pvalue(data: np.ndarray, fit: PowerLawFit, n_bootstrap: int = 1000,
                              seed: int = 42) -> float:
    """Goodness-of-fit p-value (Clauset et al. 2009, section 4).

    Each synthetic dataset resamples the data below ``x_min``, draws the rest from the fitted
    law, and is refitted exactly like the data, the choice of ``x_min`` included. The p-value is
    the share that fits worse than the data; the law is usually kept when it is at least 0.1.
    Its error is about ``1 / (2 sqrt(n_bootstrap))``. The result is also stored in the fit.
    """
    if not np.isfinite(fit.exponent):
        return np.nan
    if np.isfinite(fit.x_max):
        raise ValueError("a doubly truncated fit already carries its Monte Carlo p-value")
    x = _clean(data)
    body = x[x < fit.x_min]
    rng = np.random.default_rng(seed)
    worse = valid = 0
    for _ in range(n_bootstrap):
        n_tail = rng.binomial(len(x), fit.n_tail / len(x))
        synth = np.sort(np.r_[rng.choice(body, len(x) - n_tail) if len(body) else body,
                              sample_powerlaw(n_tail, fit.exponent, fit.x_min, rng)])
        cand = [fit.x_min] if fit.x_min_fixed else _candidates(synth, None, 100)
        ks = _best_cutoff(synth, cand)[0]
        if np.isfinite(ks):
            valid += 1
            worse += ks >= fit.ks_statistic
    fit.p_value = (worse + 1) / (valid + 1) if valid else np.nan
    return fit.p_value


# -- doubly truncated law --------------------------------------------------------------------

def _bounded(counts: np.ndarray, support: np.ndarray, mean_log: np.ndarray):
    """Exponent and KS distance of each row of ``counts`` on a bounded support."""
    n = counts.sum(axis=1)
    obs = counts @ np.log(support) / n
    alpha = np.interp(obs, mean_log[::-1], _GRID_BOUNDED[::-1])
    pmf = np.exp(-alpha[:, None] * np.log(support))
    cdf = np.cumsum(pmf, axis=1) / pmf.sum(axis=1, keepdims=True)
    ks = np.abs(np.cumsum(counts, axis=1) / n[:, None] - cdf).max(axis=1)
    return alpha, ks


def fit_powerlaw_doubly_truncated(data: np.ndarray, p_threshold: float = 0.20,
                                  n_simulations: int = 200, max_candidates: int = 20,
                                  seed: int = 42, compare: bool = True) -> PowerLawFit:
    """Power law between two cutoffs (Deluca and Corral 2013).

    A recording has a largest possible avalanche, so the law can only hold up to some value.
    Pairs of cutoffs are tried from the widest range (in decades) to the narrowest. Each pair
    gets its own Monte Carlo goodness-of-fit p-value, from ``n_simulations`` datasets that are
    drawn from the fitted law and refitted. The first pair with ``p >= p_threshold`` is
    returned; if none qualifies, the exponent is NaN.
    """
    x = _clean(data)
    data_range = (int(x[0]), int(x[-1])) if len(x) else (0, 0)
    nothing = PowerLawFit(np.nan, data_range=data_range)
    if len(x) < 2 * MIN_TAIL or len(np.unique(x)) < 3:
        return nothing
    u, median = np.unique(x), np.median(x)
    thin = lambda v: v[np.unique(np.linspace(0, len(v) - 1, max_candidates).astype(int))]  # noqa: E731
    pairs = [(a, b) for a in thin(u[u <= median]) for b in thin(u[u >= median]) if b > a + 1]
    pairs.sort(key=lambda p: -np.log(p[1] / p[0]))
    rng = np.random.default_rng(seed)
    for a, b in pairs:
        tail = x[(x >= a) & (x <= b)]
        if len(tail) < MIN_TAIL:
            continue
        support = np.arange(a, b + 1, dtype=float)
        ls = np.log(support)
        w = np.exp(-np.outer(_GRID_BOUNDED[::8], ls))               # coarse table, refined below
        mean_coarse = (w @ ls) / w.sum(axis=1)
        mean_log = np.interp(_GRID_BOUNDED, _GRID_BOUNDED[::8], mean_coarse)
        counts = np.bincount(tail - a, minlength=len(support))[None, :].astype(float)
        alpha, ks = _bounded(counts, support, mean_log)
        alpha, ks = float(alpha[0]), float(ks[0])
        if not _GRID_BOUNDED[0] < alpha < _GRID_BOUNDED[-1]:
            continue
        pmf = support ** -alpha
        logz = float(np.log(pmf.sum()))
        sims = rng.multinomial(len(tail), pmf / pmf.sum(), size=n_simulations).astype(float)
        p = (np.sum(_bounded(sims, support, mean_log)[1] >= ks) + 1) / (n_simulations + 1)
        if p < p_threshold:
            continue
        var_log = (pmf @ ls ** 2) / pmf.sum() - ((pmf @ ls) / pmf.sum()) ** 2
        fit = PowerLawFit(alpha, x_min=int(a), x_max=float(b), n_tail=len(tail), ks_statistic=ks,
                          p_value=float(p), data_range=data_range,
                          loglikelihood=float(-alpha * np.log(tail).sum() - len(tail) * logz),
                          stderr=float(1.0 / np.sqrt(len(tail) * var_log)))
        if compare:
            fit.comparisons = compare_distributions(x, fit)
        return fit
    return nothing


# -- rival distributions ---------------------------------------------------------------------

def _logsf_diff(logsf, lo, hi):
    """log(SF(lo) - SF(hi)) without losing the small differences."""
    a, b = logsf(lo), logsf(hi)
    return a + np.log(-np.expm1(np.minimum(b - a, -1e-300)))


def _discretized(logsf, tail, x_min, x_max):
    """log P(k) of a continuous law rounded to the integers and restricted to the support."""
    total = _logsf_diff(logsf, x_min - 0.5, x_max + 0.5 if np.isfinite(x_max) else np.inf)
    return _logsf_diff(logsf, tail - 0.5, tail + 0.5) - total


def _gamma_logsf(z, k):
    """log of the regularized upper incomplete gamma function, with its tail expansion."""
    z = np.asarray(z, float)
    far = z > 500
    near = np.log(special.gammaincc(k, np.where(far, 1.0, z)))
    with np.errstate(divide="ignore", invalid="ignore"):
        tail = -z + (k - 1) * np.log(z) - special.gammaln(k)
    return np.where(np.isinf(z), -np.inf, np.where(far, tail, near))


def _maximize(loglik, counts, starts):
    def cost(p):
        with np.errstate(all="ignore"):
            v = -counts @ loglik(p)
        return v if np.isfinite(v) else 1e300

    runs = [optimize.minimize(cost, s, method="Nelder-Mead",
                              options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-7})
            for s in starts]
    best = min(runs, key=lambda r: r.fun)
    if best.fun >= 1e299:
        raise FloatingPointError("the likelihood could not be evaluated")
    return loglik(best.x), best.x


def _log_norm_truncated(a, lam, x_min, x_max):
    """log of sum k**-a exp(-lam k) over the support: exact head, integral for the rest."""
    top = x_max if np.isfinite(x_max) else np.inf
    head_end = min(top, x_min + 500)
    k = np.arange(x_min, head_end + 1, dtype=float)
    terms = -a * np.log(k) - lam * k
    ref = terms.max()
    total = np.exp(terms - ref).sum()
    if top > head_end:
        lo, hi = np.log(head_end + 0.5), np.log(min(top + 0.5, max(50.0 / lam, 2 * head_end)))
        u = 0.5 * (hi - lo) * _NODES + 0.5 * (hi + lo)
        total += 0.5 * (hi - lo) * np.sum(_WEIGHTS * np.exp((1 - a) * u - lam * np.exp(u) - ref))
    return ref + np.log(total)


def _rival_loglik(name, values, counts, x_min, x_max, alpha):
    """log P of each distinct value under the best fit of a rival distribution."""
    t = values.astype(float)
    lt = np.log(t)
    mean, mean_log = np.average(t, weights=counts), np.average(lt, weights=counts)
    if name == "truncated_pl":
        def ll(p):
            a, lam = p[0], np.exp(p[1])
            return -a * lt - lam * t - _log_norm_truncated(a, lam, x_min, x_max)
        return _maximize(ll, counts, [(alpha, np.log(0.1 / mean)),
                                      (max(alpha - 0.5, 0.2), -np.log(t.max())),
                                      (alpha, np.log(1e-9))])[0]
    if name == "lognormal":
        def ll(p):
            s = np.exp(p[1])
            return _discretized(lambda x: special.log_ndtr((p[0] - np.log(x)) / s), t, x_min, x_max)
        sd = np.sqrt(np.average((lt - mean_log) ** 2, weights=counts)) + 1e-3
        return _maximize(ll, counts, [(mean_log, np.log(sd)), (mean_log - 2, np.log(2 * sd))])[0]
    if name == "exponential":
        def ll(p):
            lam = np.exp(p[0])
            return _discretized(lambda x: -lam * np.asarray(x, float), t, x_min, x_max)
        return _maximize(ll, counts, [(-np.log(mean - x_min + 0.5),)])[0]
    if name == "stretched_exp":
        # survival relative to the cutoff: stable when the shape goes to zero, where the
        # stretched exponential turns into a power law
        cut = x_min - 0.5

        def ll(p):
            k, slope = np.exp(p[0]), np.exp(p[1])
            return _discretized(lambda x: -slope / k * np.expm1(k * np.log(x / cut)), t, x_min, x_max)
        return _maximize(ll, counts, [(0.0, np.log(cut / mean)), (-1.0, np.log(alpha)),
                                      (-5.0, np.log(max(alpha - 1, 0.1)))])[0]
    if name == "gamma":
        def ll(p):
            k, scale = np.exp(p[0]), np.exp(p[1])
            return _discretized(lambda x: _gamma_logsf(x / scale, k), t, x_min, x_max)
        return _maximize(ll, counts, [(0.0, np.log(mean)), (-1.0, np.log(mean) + 1.0)])[0]
    raise ValueError(f"unknown distribution {name!r}")


RIVALS = ("truncated_pl", "lognormal", "exponential", "stretched_exp", "gamma")


def compare_distributions(data: np.ndarray, fit: PowerLawFit, alternatives=RIVALS) -> Dict:
    """Likelihood-ratio tests of the fitted power law against rival distributions.

    Every rival is fitted by maximum likelihood on the same integers and the same support as
    the power law. For each one the result holds ``R`` (log-likelihood of the power law minus
    that of the rival), ``p`` and ``preferred`` ('power_law', the name of the rival, or
    'undecided' when ``p >= 0.05``).

    The truncated power law contains the power law, so it can never fit worse: there ``p`` is
    the likelihood-ratio test of a zero exponential cutoff. The others use Vuong's test, whose
    variance comes from the pointwise differences. The log-normal and the stretched exponential
    approach a power law at the edge of their parameters, where Vuong's variance vanishes and tiny
    differences look certain; against these two, ``R`` must also pass the nested test. ``R`` and ``p`` are
    NaN when a rival could not be fitted.
    """
    x = _clean(data)
    tail = x[(x >= fit.x_min) & (x <= fit.x_max)]
    out = {}
    if not np.isfinite(fit.exponent) or len(tail) < MIN_TAIL:
        return out
    values, counts = np.unique(tail, return_counts=True)
    counts = counts.astype(float)
    if np.isfinite(fit.x_max):
        k = np.arange(fit.x_min, fit.x_max + 1)
        ours = -fit.exponent * np.log(values) - np.log(np.sum(k ** -fit.exponent))
    else:
        ours = _loglik(values, fit.exponent, fit.x_min)
    for name in alternatives:
        try:
            theirs = _rival_loglik(name, values, counts, fit.x_min, fit.x_max, fit.exponent)
        except FloatingPointError:
            out[name] = {"R": np.nan, "p": np.nan, "preferred": "undecided"}
            continue
        d = ours - theirs
        ratio = float(counts @ d)
        if name == "truncated_pl":
            ratio = min(ratio, 0.0)
            p = float(0.5 * stats.chi2.sf(-2 * ratio, 1)) if ratio < 0 else 1.0
        else:
            n = counts.sum()
            sd = np.sqrt(counts @ (d - ratio / n) ** 2 / n)
            p = float(2 * stats.norm.sf(abs(ratio) / (np.sqrt(n) * sd))) if sd > 0 else 1.0
            if name in ("lognormal", "stretched_exp"):
                p = max(p, float(0.5 * stats.chi2.sf(2 * abs(ratio), 1)))
        better = "power_law" if ratio > 0 else name
        out[name] = {"R": ratio, "p": p, "preferred": better if p < 0.05 else "undecided"}
    return out


def sensitivity_xmin(data: np.ndarray, x_min_range: Optional[tuple] = None) -> Dict:
    """Exponent and KS distance for every admissible ``x_min``.

    Returns a dict with ``x_min_values``, ``exponents``, ``stderr``, ``ks_values``,
    ``n_tail_values`` and ``optimal_x_min`` (the smallest KS distance, or None).
    """
    x = _clean(data)
    rows = []
    for c in _candidates(x, x_min_range, 10 ** 9):
        tail = x[np.searchsorted(x, c):]
        alpha = _mle(tail, c)
        if np.isfinite(alpha):
            rows.append((c, alpha, _stderr(alpha, c, len(tail)), _ks(tail, alpha, c), len(tail)))
    table = np.array(rows, float).reshape(-1, 5)
    return {"x_min_values": table[:, 0].astype(int), "exponents": table[:, 1],
            "stderr": table[:, 2], "ks_values": table[:, 3],
            "n_tail_values": table[:, 4].astype(int),
            "optimal_x_min": int(table[table[:, 3].argmin(), 0]) if len(table) else None}
