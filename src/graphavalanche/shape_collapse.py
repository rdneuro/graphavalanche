"""Collapse of the mean avalanche shapes onto one curve.

Close to criticality the mean profile of the avalanches of duration D follows
``s(t, D) = D ** (gamma - 1) * F(t / D)`` with the same F for every D. The exponent that brings
the rescaled profiles together is an estimate of gamma that uses neither the exponents of the
distributions nor the mean sizes.

The mismatch is the one of Marshall et al. (2016): variance between the rescaled profiles,
averaged over time, divided by the squared range of their mean. Dividing each profile by its own
area instead would cancel ``D ** (gamma - 1)`` and leave nothing to optimize.

References
----------
Friedman et al. (2012) Phys Rev Lett 108:208102. Marshall et al. (2016) Front Physiol 7:250.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy import optimize

from .detection import AvalancheCatalog


def _select_durations(catalog, min_avalanches, min_duration, max_durations=20) -> List[int]:
    d, counts = np.unique(catalog.durations, return_counts=True)
    d = d[(counts >= min_avalanches) & (d >= min_duration)]
    if len(d) > max_durations:
        d = d[np.unique(np.linspace(0, len(d) - 1, max_durations).astype(int))]
    return [int(v) for v in d]


def _mean_profiles(catalog, durations, x):
    """Mean profile of each duration at the relative times ``x``, frames placed at their centers."""
    by_duration = {}
    for a in catalog.avalanches:
        by_duration.setdefault(a.duration, []).append(a.temporal_profile)
    out = {}
    for d in durations:
        group = np.asarray(by_duration.get(d, []), float)
        if len(group):
            out[d] = (np.interp(x, (np.arange(d) + 0.5) / d, group.mean(axis=0)), group)
    return out


def _mismatch(rescaled: np.ndarray) -> float:
    if len(rescaled) < 2:
        return np.nan
    span = np.ptp(rescaled.mean(axis=0))
    return float(rescaled.var(axis=0).mean() / span ** 2) if span > 0 else np.nan


def _time_axis(durations, n):
    """Relative times covered by every profile, so that none has to be extrapolated."""
    edge = 0.5 / min(durations) if durations else 0.0
    return np.linspace(edge, 1 - edge, n)


def compute_shape_collapse(catalog: AvalancheCatalog, gamma: float,
                           duration_bins: Optional[List[int]] = None, n_time_bins: int = 50,
                           min_avalanches_per_duration: int = 5, min_duration: int = 4) -> Dict:
    """Mean profiles rescaled with a given gamma.

    Parameters
    ----------
    gamma : scaling exponent; the profiles are divided by ``duration ** (gamma - 1)``.
    duration_bins : durations to use. Default: those with enough avalanches.
    n_time_bins : points of the common time axis.
    min_avalanches_per_duration, min_duration : what counts as enough. Profiles of fewer than
        four frames have hardly any shape.

    Returns a dict with ``rescaled_time``, ``profiles`` (by duration), ``raw_profiles`` (the
    observed ones, ``(n, duration)``), ``collapse_quality`` (mismatch, lower is better) and
    ``gamma_used``.
    """
    durations = (_select_durations(catalog, min_avalanches_per_duration, min_duration)
                 if duration_bins is None else [int(d) for d in duration_bins])
    x = _time_axis(durations, n_time_bins)
    means = _mean_profiles(catalog, durations, x) if np.isfinite(gamma) else {}
    profiles = {d: m / d ** (gamma - 1) for d, (m, _) in means.items()}
    return {"rescaled_time": x, "profiles": profiles,
            "raw_profiles": {d: raw for d, (_, raw) in means.items()},
            "collapse_quality": _mismatch(np.array(list(profiles.values()))), "gamma_used": gamma}


def optimize_gamma_collapse(catalog: AvalancheCatalog, gamma_range: tuple = (0.5, 4.0),
                            n_points: int = 71, n_time_bins: int = 50,
                            min_avalanches_per_duration: int = 5, min_duration: int = 4,
                            n_bootstrap: int = 0, seed: int = 42) -> Dict:
    """Gamma that gives the best collapse.

    With ``n_bootstrap`` the avalanches of each duration are resampled to give ``gamma_ci``.
    ``gamma_optimal`` is NaN with fewer than four usable durations, or when the best value is
    at the border of ``gamma_range``, which means that no collapse was found.

    Returns a dict with ``gamma_optimal``, ``gamma_ci``, ``collapse_error_optimal``,
    ``gamma_values``, ``collapse_errors`` and ``best_collapse``.
    """
    grid = np.linspace(*gamma_range, n_points)
    durations = _select_durations(catalog, min_avalanches_per_duration, min_duration)
    out = {"gamma_optimal": np.nan, "gamma_ci": (np.nan, np.nan), "collapse_error_optimal": np.nan,
           "gamma_values": grid, "collapse_errors": np.full(n_points, np.nan), "best_collapse": None}
    if len(durations) < 4:
        return out
    x = _time_axis(durations, n_time_bins)
    means = _mean_profiles(catalog, durations, x)
    d = np.array(durations, float)[:, None]
    centers = {k: (np.arange(k) + 0.5) / k for k in durations}

    def search(profiles):
        errors = np.array([_mismatch(profiles / d ** (g - 1)) for g in grid])
        i = int(np.nanargmin(errors))
        if i in (0, n_points - 1):
            return np.nan, errors
        r = optimize.minimize_scalar(lambda g: _mismatch(profiles / d ** (g - 1)),
                                     bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                     options={"xatol": 1e-5})
        return float(r.x), errors

    gamma, out["collapse_errors"] = search(np.array([means[k][0] for k in durations]))
    if not np.isfinite(gamma):
        return out
    best = compute_shape_collapse(catalog, gamma, durations, n_time_bins)
    out.update(gamma_optimal=gamma, collapse_error_optimal=best["collapse_quality"],
               best_collapse=best)
    if n_bootstrap:
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(n_bootstrap):
            sample = [np.interp(x, centers[k], raw[rng.integers(len(raw), size=len(raw))].mean(0))
                      for k, (_, raw) in means.items()]
            boot.append(search(np.array(sample))[0])
        out["gamma_ci"] = tuple(float(v) for v in np.nanpercentile(boot, [2.5, 97.5]))
    return out
