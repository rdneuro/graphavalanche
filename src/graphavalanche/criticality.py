"""Branching ratio, scaling relations and distance to criticality.

Three quantities are easy to confuse and are kept apart here:

``sigma``
    ratio of active nodes between consecutive frames, inside the detected avalanches;
``m_hat``
    branching parameter from the autocorrelation of the summed activity, which does not depend
    on how many of the nodes were observed (Wilting and Priesemann 2018);
``dcc``
    gap between the scaling exponent predicted from the size and duration exponents and the one
    observed (Ma et al. 2019). ``kappa`` (Shew et al. 2009) is yet another index: it compares the
    whole size distribution with a reference power law and equals 1 when they agree.

Caveats that matter for fMRI. The hemodynamic response alone makes BOLD autocorrelated, so
``m_hat`` measured on BOLD is well above zero even for white-noise neural activity; compare it
between groups or against surrogates instead of reading it as a neural branching parameter. And
a process close to criticality looks subcritical in short recordings; the interval returned
here is corrected for that bias.

References
----------
Beggs and Plenz (2003) J Neurosci 23:11167. Wilting and Priesemann (2018) Nat Commun 9:2325.
Sethna, Dahmen and Myers (2001) Nature 410:242. Shew et al. (2009) J Neurosci 29:15595.
Ma et al. (2019) Neuron 104:655.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import stats
from scipy.signal import lfilter

from .detection import AvalancheCatalog
from .powerlaw import PowerLawFit, fit_powerlaw_discrete

MIN_AVALANCHES = 10


# -- conventional branching ratio ------------------------------------------------------------

def compute_branching_ratio(catalog: AvalancheCatalog, include_termination: bool = True) -> Dict:
    """Active nodes in the next frame divided by active nodes now, averaged over frames.

    The last frame of each avalanche is followed by silence and counts as a ratio of zero, and so
    do the small components left out of the catalog. Without them (``include_termination=False``)
    only the survivors are averaged, and even a clearly subcritical process gives a ratio above 1.
    An avalanche that reaches the end of the recording has an unknown next frame and does not
    contribute one.

    Returns
    -------
    dict with ``sigma`` (mean ratio), ``sigma_pooled`` (all the next-frame counts over all the
    current ones), ``sigma_std``, ``sigma_sem``, ``ratios`` and ``n_ratios``. ``sigma_pooled``
    has a smaller variance, and for finite avalanches it is always below 1: it equals one minus
    the mean initial size over the mean size.
    """
    profiles = [(a.temporal_profile, a.t_end) for a in catalog.avalanches]
    if include_termination:
        profiles += catalog.metadata.get("dropped_profiles", [])
    now, nxt = [], []
    for profile, t_end in profiles:
        profile = np.asarray(profile, float)
        if include_termination and t_end < catalog.n_timepoints - 1:
            profile = np.r_[profile, 0.0]
        now.append(profile[:-1])
        nxt.append(profile[1:])
    now = np.concatenate(now) if now else np.array([])
    nxt = np.concatenate(nxt) if nxt else np.array([])
    active = now > 0                                      # gaps exist when temporal_radius > 1
    ratios = nxt[active] / now[active]
    if len(ratios) == 0:
        nan = np.nan
        return {"sigma": nan, "sigma_pooled": nan, "sigma_std": nan, "sigma_sem": nan,
                "ratios": ratios, "n_ratios": 0}
    sd = float(ratios.std(ddof=1)) if len(ratios) > 1 else np.nan
    return {"sigma": float(ratios.mean()), "sigma_pooled": float(nxt.sum() / now.sum()),
            "sigma_std": sd, "sigma_sem": sd / np.sqrt(len(ratios)), "ratios": ratios,
            "n_ratios": len(ratios)}


# -- multistep regression estimator ----------------------------------------------------------

def _lagged_slopes(x: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Slope of the regression of x(t + k) on x(t), for each row of ``x`` and each lag."""
    out = np.empty((len(x), len(lags)))
    for i, k in enumerate(lags):
        a, b = x[:, :-k], x[:, k:]
        a = a - a.mean(axis=1, keepdims=True)
        out[:, i] = (a * (b - b.mean(axis=1, keepdims=True))).sum(1) / (a ** 2).sum(1)
    return out


def _fit_decay(slopes: np.ndarray, lags: np.ndarray, grid: np.ndarray) -> tuple:
    """Least-squares fit of ``b * m ** k`` to each row: b is linear, m is scanned and refined."""
    def solve(m):                                          # m: (rows, candidates)
        powers = m[..., None] ** lags
        num, den = np.einsum("rk,rck->rc", slopes, powers), (powers ** 2).sum(-1)
        b = np.maximum(num / den, 0.0)
        return b, (slopes[:, None, :] - b[..., None] * powers).__pow__(2).sum(-1)

    rows = np.arange(len(slopes))
    m = np.broadcast_to(grid, (len(slopes), len(grid)))
    width = grid[1] - grid[0]
    for _ in range(4):
        b, err = solve(m)
        best = err.argmin(1)
        center = m[rows, best]
        width = width / 5
        m = np.clip(center[:, None] + width * np.arange(-6, 7), 1e-6, 1.2)
    b, err = solve(m)
    best = err.argmin(1)
    return m[rows, best], b[rows, best], err[rows, best]


def _simulate(m, b, n_rep, t, rng):
    """AR(1) process with coefficient m plus white noise, so that the slopes are b * m ** k."""
    burn = int(min(5000, 10 / max(1e-3, 1 - m)))
    x = lfilter([np.sqrt(1 - m * m)], [1.0, -m], rng.standard_normal((n_rep, t + burn)))[:, burn:]
    b = min(b, 1.0)
    return np.sqrt(b) * x + np.sqrt(1 - b) * rng.standard_normal((n_rep, t))


def compute_branching_ratio_mr(timeseries: np.ndarray, max_lag: int = 30, min_lag: int = 1,
                               n_bootstrap: int = 500, seed: int = 42) -> Dict:
    """Branching parameter from the decay of the autocorrelation of the summed activity.

    The regression slopes of A(t + k) on A(t) follow ``b * m ** k``. Observing only part of the
    network changes ``b``, not ``m``. Both are fitted by least squares on the slopes themselves;
    taking logarithms would need the noisy slopes at long lags to be positive.

    Parameters
    ----------
    timeseries : (N, T) activity, summed over the nodes, or an already summed ``(T,)`` signal.
    max_lag : longest lag used, at most a quarter of the recording.
    min_lag : shortest lag used. Raise it to skip lags dominated by the hemodynamic response.
    n_bootstrap : simulated recordings behind the interval; 0 skips it.

    Returns
    -------
    dict with ``m_hat``; ``m_corrected`` and ``m_ci``, the estimate and its 95% interval corrected
    for the bias of short recordings by parametric bootstrap; ``timescale``, the decay time in
    frames; ``b``; ``r_squared`` of the fit; ``autocorr`` (the slopes) and ``lags``.
    """
    ts = np.asarray(timeseries, float)
    if ts.ndim not in (1, 2) or not np.isfinite(ts).all():
        raise ValueError("timeseries must be a finite (N, T) or (T,) array")
    a = ts.sum(axis=0) if ts.ndim == 2 else ts
    t = len(a)
    max_lag = min(max_lag, t // 4)
    lags = np.arange(min_lag, max_lag + 1)
    out = {"m_hat": np.nan, "m_corrected": np.nan, "m_ci": (np.nan, np.nan), "timescale": np.nan,
           "b": np.nan, "r_squared": np.nan, "autocorr": np.array([]), "lags": lags}
    if len(lags) < 3 or a.std() <= 1e-12 * (np.abs(a).max() + 1e-300):
        return out
    grid = np.linspace(0.02, 1.1, 109)
    slopes = _lagged_slopes(a[None], lags)
    out["autocorr"] = slopes[0]
    m, b, err = (float(v[0]) for v in _fit_decay(slopes, lags, grid))
    if b <= 0:
        return out                                          # no positive autocorrelation to fit
    ss = float(((slopes - slopes.mean()) ** 2).sum())
    out.update(m_hat=m, b=b, r_squared=1 - err / ss if ss > 0 else np.nan,
               timescale=float(-1 / np.log(m)) if m < 1 else np.inf)
    if n_bootstrap and m < 1:
        # Work on log(rate), rate = -log(m), where the sampling error is close to the same for
        # every rate. Find the true rate whose simulated estimates are centered on the observed
        # one, then invert the spread of the simulations around it.
        rng = np.random.default_rng(seed)
        observed = np.log(-np.log(m))
        true, b_true = observed, b
        for _ in range(4):
            sim = _simulate(np.exp(-np.exp(true)), b_true, n_bootstrap, t, rng)
            sim_m, sim_b, _ = _fit_decay(_lagged_slopes(sim, lags), lags, grid)
            est = np.log(-np.log(np.clip(sim_m, 1e-6, 1 - 1e-4)))
            true += float(np.clip(observed - np.median(est), -1.5, 1.5))
            b_true = float(np.clip(b_true + b - np.median(sim_b), 0.02, 1.0))
        lo, hi = np.percentile(est - np.median(est), [2.5, 97.5])
        out["m_corrected"] = float(np.exp(-np.exp(true)))
        out["m_ci"] = (float(np.exp(-np.exp(true - lo))), float(np.exp(-np.exp(true - hi))))
    return out


# -- scaling relations -----------------------------------------------------------------------

def fit_size_duration_scaling(sizes: np.ndarray, durations: np.ndarray, d_min: int = 1,
                              d_max: float = np.inf, min_count: int = 1) -> Dict:
    """Exponent gamma of ``<S>(D) ~ D ** gamma``, by regression of the mean size per duration.

    The relation is asymptotic: very short avalanches sit off the line, and including them pulls
    the slope towards 1. Use ``d_min`` (for example the cutoff of the duration fit) to leave them
    out, and ``min_count`` to skip durations seen only a few times.

    Returns a dict with ``gamma``, ``gamma_stderr``, ``intercept``, ``r_squared``,
    ``unique_durations``, ``mean_sizes`` and ``counts``.
    """
    sizes, durations = np.asarray(sizes, float), np.asarray(durations, float)
    if sizes.shape != durations.shape:
        raise ValueError("sizes and durations must have the same length")
    d, inverse, counts = np.unique(durations, return_inverse=True, return_counts=True)
    mean_s = np.bincount(inverse, weights=sizes) / counts if len(d) else np.array([])
    keep = (d >= max(d_min, 1)) & (d <= d_max) & (counts >= min_count) & (mean_s > 0)
    out = {"gamma": np.nan, "gamma_stderr": np.nan, "intercept": np.nan, "r_squared": np.nan,
           "unique_durations": d[keep].astype(int), "mean_sizes": mean_s[keep],
           "counts": counts[keep]}
    if keep.sum() >= 3:
        reg = stats.linregress(np.log(d[keep]), np.log(mean_s[keep]))
        out.update(gamma=float(reg.slope), gamma_stderr=float(reg.stderr),
                   intercept=float(reg.intercept), r_squared=float(reg.rvalue ** 2))
    return out


def compute_exponent_relation(tau: float, alpha: float, gamma_observed: float,
                              tolerance: float = 0.10) -> Dict:
    """Crackling-noise relation ``gamma = (alpha - 1) / (tau - 1)``.

    ``dcc`` is the absolute gap between the predicted and the observed gamma (Ma et al. 2019), and
    ``is_consistent`` tells whether the gap is within ``tolerance`` of the prediction. The
    relation is necessary, not sufficient: noncritical processes can satisfy it as well.
    """
    pred = (alpha - 1) / (tau - 1) if np.isfinite([tau, alpha]).all() and tau > 1 else np.nan
    gap = abs(pred - gamma_observed)
    rel = gap / abs(pred) if np.isfinite(gap) and pred != 0 else np.nan
    return {"predicted_gamma": float(pred), "observed_gamma": float(gamma_observed),
            "absolute_deviation": float(gap), "relative_deviation": float(rel),
            "is_consistent": bool(np.isfinite(rel) and rel <= tolerance), "dcc": float(gap)}


def compute_dcc(catalog: AvalancheCatalog) -> float:
    """Deviation from criticality coefficient (Ma et al. 2019): ``|gamma_pred - gamma_obs|``.

    Zero when the exponents of size and duration predict the observed scaling between them.
    """
    if catalog.n_avalanches < MIN_AVALANCHES:
        return np.nan
    size = fit_powerlaw_discrete(catalog.sizes, compare=False)
    duration = fit_powerlaw_discrete(catalog.durations, compare=False)
    scaling = fit_size_duration_scaling(catalog.sizes, catalog.durations, d_min=duration.x_min)
    return compute_exponent_relation(size.exponent, duration.exponent, scaling["gamma"])["dcc"]


def compute_kappa(sizes, exponent: float = 1.5, x_min: Optional[int] = None,
                  x_max: Optional[int] = None, n_points: int = 10) -> float:
    """Kappa index of Shew et al. (2009).

    One plus the mean gap, at ``n_points`` sizes evenly spread on a logarithmic scale, between
    the distribution function of a reference power law and the observed one. Kappa is 1 when they
    agree, below 1 with an excess of small avalanches (subcritical) and above 1 with an excess
    of large ones. ``sizes`` is an array or a catalog.
    """
    if isinstance(sizes, AvalancheCatalog):
        sizes = sizes.sizes
    s = np.sort(np.asarray(sizes, float))
    if len(s) < MIN_AVALANCHES:
        return np.nan
    lo, hi = int(x_min or s[0]), int(x_max or s[-1])
    if hi <= lo:
        return np.nan
    k = np.arange(lo, hi + 1, dtype=float)
    ref = np.cumsum(k ** -exponent)
    ref /= ref[-1]
    at = np.unique(np.round(np.geomspace(lo, hi, n_points)).astype(int))
    s = s[(s >= lo) & (s <= hi)]
    return float(1 + np.mean(ref[at - lo] - np.searchsorted(s, at, side="right") / len(s)))


def compute_functional_ei_ratio(catalog: AvalancheCatalog,
                                fit_size: Optional[PowerLawFit] = None) -> Dict:
    """Descriptive reading of the branching ratio as excess of excitation or inhibition.

    ``ei_proxy`` is ``sigma - 1``: positive when activity grows from frame to frame. It is not the
    fE/I measure of Bruining et al. (2020), which is defined on oscillation amplitudes.
    """
    sigma = compute_branching_ratio(catalog)["sigma"]
    if fit_size is None:
        fit_size = fit_powerlaw_discrete(catalog.sizes, compare=False)
    if np.isnan(sigma):
        regime = "undetermined"
    elif sigma > 1.05:
        regime = "excitation-dominant"
    elif sigma < 0.95:
        regime = "inhibition-dominant"
    else:
        regime = "balanced"
    return {"ei_proxy": float(sigma - 1), "regime": regime,
            "tau_deviation": float(fit_size.exponent - 1.5), "sigma_deviation": float(sigma - 1)}


def classify_regime(m: float) -> str:
    """Label for a branching parameter. The limits are conventions, not tests."""
    if not np.isfinite(m):
        return "undetermined"
    for limit, name in ((0.90, "subcritical"), (0.98, "slightly_subcritical"),
                        (1.02, "near_critical"), (1.10, "slightly_supercritical")):
        if m <= limit:
            return name
    return "supercritical"


# -- everything at once ----------------------------------------------------------------------

def analyze_criticality(catalog: AvalancheCatalog, timeseries: Optional[np.ndarray] = None,
                        compare: bool = True, verbose: bool = False) -> Dict:
    """All the measures of one catalog.

    Returns a dict with ``tau`` and ``alpha`` (:class:`~graphavalanche.powerlaw.PowerLawFit` of
    sizes and durations), ``scaling``, ``exponent_relation``, ``branching_conventional``, ``dcc``,
    ``kappa``, ``ei_ratio`` and, when ``timeseries`` is given, ``branching_mr``. With fewer than
    10 avalanches it returns ``{'error': 'insufficient_avalanches', 'n': ...}``.
    """
    if catalog.n_avalanches < MIN_AVALANCHES:
        return {"error": "insufficient_avalanches", "n": catalog.n_avalanches}
    size = fit_powerlaw_discrete(catalog.sizes, compare=compare)
    duration = fit_powerlaw_discrete(catalog.durations, compare=compare)
    scaling = fit_size_duration_scaling(
        catalog.sizes, catalog.durations,
        d_min=duration.x_min if np.isfinite(duration.exponent) else 1)
    relation = compute_exponent_relation(size.exponent, duration.exponent, scaling["gamma"])
    out = {"tau": size, "alpha": duration, "scaling": scaling, "exponent_relation": relation,
           "branching_conventional": compute_branching_ratio(catalog), "dcc": relation["dcc"],
           "kappa": compute_kappa(catalog), "ei_ratio": compute_functional_ei_ratio(catalog, size)}
    if timeseries is not None:
        out["branching_mr"] = compute_branching_ratio_mr(timeseries)
    if verbose:
        print(summarize(out, catalog))
    return out


def summarize(results: Dict, catalog: Optional[AvalancheCatalog] = None) -> str:
    """Plain-text summary of :func:`analyze_criticality`."""
    if "error" in results:
        return f"  only {results['n']} avalanches: not enough for an analysis"
    rows = [("avalanches", f"{catalog.n_avalanches}")] if catalog is not None else []
    for key, name in (("tau", "tau (size)"), ("alpha", "alpha (duration)")):
        f = results[key]
        rows.append((name, f"{f.exponent:.3f} +- {f.stderr:.3f}   x_min {f.x_min}, "
                           f"{f.n_tail} events, KS {f.ks_statistic:.3f}"))
        for rival, c in f.comparisons.items():
            rows.append((f"  vs {rival}", f"R {c['R']:+.1f}, p {c['p']:.3f}: {c['preferred']}"))
    rel, b = results["exponent_relation"], results["branching_conventional"]
    rows += [("gamma observed", f"{rel['observed_gamma']:.3f}"),
             ("gamma predicted", f"{rel['predicted_gamma']:.3f}   (dcc {rel['dcc']:.3f})"),
             ("sigma", f"{b['sigma']:.3f} +- {b['sigma_sem']:.3f}   pooled {b['sigma_pooled']:.3f}"),
             ("kappa", f"{results['kappa']:.3f}")]
    if "branching_mr" in results:
        mr = results["branching_mr"]
        rows.append(("m (regression)", f"{mr['m_corrected']:.3f}   95% interval "
                                       f"{mr['m_ci'][0]:.3f} to {mr['m_ci'][1]:.3f}"))
    return "\n".join(f"  {k:<22s}{v}" for k, v in rows)
