"""Surrogate time series and the test of criticality measures against them.

=====================  ==========================================  =============================
surrogate              keeps                                       destroys
=====================  ==========================================  =============================
``phase_shuffled``     power spectrum of each node                 relations between nodes
``multivariate_phase`` power and cross spectra                     nonlinear structure
``iaaft``              spectrum and amplitudes of each node        relations between nodes
``circular_shift``     each time series, up to its starting point  timing between nodes
=====================  ==========================================  =============================

Only ``multivariate_phase`` keeps the functional connectivity. Rejecting the other three shows
that the nodes are coordinated, which is true of any functional connectivity and says nothing
about criticality.

References
----------
Prichard and Theiler (1994) Phys Rev Lett 73:951. Schreiber and Schmitz (1996) Phys Rev Lett
77:635. Touboul and Destexhe (2010) PLoS ONE 5:e8982.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Optional

import numpy as np

from .criticality import analyze_criticality
from .detection import MergedAvalanchesWarning, detect_avalanches

METRICS = ("tau", "alpha", "gamma", "sigma", "kappa", "dcc", "n_avalanches", "max_size")


def _rows(timeseries):
    ts = np.asarray(timeseries, float)
    if ts.ndim != 2 or not np.isfinite(ts).all():
        raise ValueError("timeseries must be a finite (nodes, time) array")
    return ts


def _rotate(spectrum, t, phases):
    """Rotate every frequency except the mean and, for even lengths, the Nyquist one."""
    phases[..., 0] = 0.0
    if t % 2 == 0:
        phases[..., -1] = 0.0
    return np.fft.irfft(spectrum * np.exp(1j * phases), n=t, axis=-1)


def _phase(ts, rng):
    s = np.fft.rfft(ts, axis=1)
    return _rotate(s, ts.shape[1], rng.uniform(0, 2 * np.pi, s.shape))


def _multivariate_phase(ts, rng):
    s = np.fft.rfft(ts, axis=1)
    return _rotate(s, ts.shape[1], rng.uniform(0, 2 * np.pi, (1, s.shape[1])))


def _circular(ts, rng):
    t = ts.shape[1]
    start = rng.integers(0, t, len(ts))[:, None]
    return np.take_along_axis(ts, (np.arange(t) + start) % t, axis=1)


def _iaaft(ts, rng, max_iterations=500, tolerance=1e-6):
    amplitude, ordered = np.abs(np.fft.rfft(ts, axis=1)), np.sort(ts, axis=1)
    x = rng.permuted(ts, axis=1)
    last = np.full(len(ts), np.inf)
    power = (amplitude ** 2).sum(axis=1) + 1e-300
    todo = np.arange(len(ts))
    for _ in range(max_iterations):
        s = np.fft.rfft(x[todo], axis=1)
        error = ((np.abs(s) - amplitude[todo]) ** 2).sum(axis=1) / power[todo]
        moving = last[todo] - error > tolerance * np.maximum(error, 1e-12)
        last[todo] = error
        todo, s = todo[moving], s[moving]
        if len(todo) == 0:
            break
        y = np.fft.irfft(amplitude[todo] * np.exp(1j * np.angle(s)), n=ts.shape[1], axis=1)
        ranks = y.argsort(axis=1).argsort(axis=1)
        x[todo] = np.take_along_axis(ordered[todo], ranks, axis=1)
    return x


GENERATORS = {"phase_shuffled": _phase, "multivariate_phase": _multivariate_phase,
              "iaaft": _iaaft, "circular_shift": _circular}


def _many(kind, timeseries, n, seed, **kwargs):
    ts = _rows(timeseries)
    return np.stack([GENERATORS[kind](ts, np.random.default_rng([seed, i]), **kwargs)
                     for i in range(n)])


def generate_phase_surrogates(timeseries, n_surrogates: int = 100, seed: int = 42) -> np.ndarray:
    """Independent random phases for each node. Returns ``(n_surrogates, N, T)``."""
    return _many("phase_shuffled", timeseries, n_surrogates, seed)


def generate_multivariate_phase_surrogates(timeseries, n_surrogates: int = 100,
                                           seed: int = 42) -> np.ndarray:
    """The same random phases for every node, so covariances at all lags are preserved."""
    return _many("multivariate_phase", timeseries, n_surrogates, seed)


def generate_iaaft_surrogates(timeseries, n_surrogates: int = 100, max_iterations: int = 500,
                              seed: int = 42) -> np.ndarray:
    """Iterative amplitude-adjusted surrogates: exact amplitudes, spectrum nearly exact.

    Each node iterates until its spectrum stops improving or ``max_iterations`` is reached.
    """
    return _many("iaaft", timeseries, n_surrogates, seed, max_iterations=max_iterations)


def generate_circular_shift_surrogates(timeseries, n_surrogates: int = 100,
                                       seed: int = 42) -> np.ndarray:
    """A random circular shift for each node."""
    return _many("circular_shift", timeseries, n_surrogates, seed)


def _measure(ts, adjacency, detect_func, analyze_func, detect_kwargs) -> Dict:
    with warnings.catch_warnings():                 # merging shows in max_size and n_avalanches
        warnings.simplefilter("ignore", MergedAvalanchesWarning)
        catalog = detect_func(ts, adjacency, **detect_kwargs)
    r = analyze_func(catalog)
    out = dict.fromkeys(METRICS, np.nan)
    out["n_avalanches"] = catalog.n_avalanches
    out["max_size"] = int(catalog.sizes.max()) if catalog.n_avalanches else 0
    if "error" not in r:
        out.update(tau=r["tau"].exponent, alpha=r["alpha"].exponent, gamma=r["scaling"]["gamma"],
                   sigma=r["branching_conventional"]["sigma"], kappa=r["kappa"], dcc=r["dcc"])
    return out


def _analyze_fast(catalog):
    return analyze_criticality(catalog, compare=False)


def _one(args):
    kind, ts, i, seed, adjacency, detect_func, analyze_func, kwargs = args
    x = GENERATORS[kind](ts, np.random.default_rng([seed, i]))
    return _measure(x, adjacency, detect_func, analyze_func, kwargs)


def surrogate_criticality_test(
    timeseries: np.ndarray, spatial_adjacency, detect_func: Callable = detect_avalanches,
    analyze_func: Callable = _analyze_fast, surrogate_types: Optional[List[str]] = None,
    n_surrogates: int = 500, seed: int = 42, n_jobs: int = 1, verbose: bool = False,
    **detect_kwargs,
) -> Dict:
    """Compare the measures of a recording with those of its surrogates.

    Parameters
    ----------
    timeseries, spatial_adjacency : as in :func:`~graphavalanche.detection.detect_avalanches`.
    detect_func, analyze_func : what is run on the data and on every surrogate.
    surrogate_types : any of :data:`GENERATORS`; default all four.
    n_surrogates : the smallest possible p-value is ``2 / (n_surrogates + 1)``.
    n_jobs : processes.
    **detect_kwargs : passed to ``detect_func``.

    Returns
    -------
    dict with ``empirical`` (the measures of the data) and one entry per surrogate type. Each
    holds, for every measure, ``empirical``, ``surrogate_values``, ``surrogate_mean``,
    ``surrogate_std``, ``z_score``, ``n_valid`` and the two-sided ``p_value``. A measure that
    could not be computed on a surrogate is left out of its distribution and counted by
    ``n_valid``.
    """
    kinds = list(GENERATORS) if surrogate_types is None else list(surrogate_types)
    unknown = [k for k in kinds if k not in GENERATORS]
    if unknown:
        raise ValueError(f"unknown surrogate types {unknown}; choose from {list(GENERATORS)}")
    ts = _rows(timeseries)
    kwargs = {**detect_kwargs, "verbose": False}
    empirical = _measure(ts, spatial_adjacency, detect_func, analyze_func, kwargs)
    results = {"empirical": empirical}
    pool = ProcessPoolExecutor(n_jobs) if n_jobs > 1 else None
    try:
        for kind in kinds:
            jobs = [(kind, ts, i, seed, spatial_adjacency, detect_func, analyze_func, kwargs)
                    for i in range(n_surrogates)]
            rows = []
            for i, row in enumerate(pool.map(_one, jobs, chunksize=4) if pool else map(_one, jobs)):
                rows.append(row)
                if verbose and (i + 1) % max(1, n_surrogates // 10) == 0:
                    print(f"  {kind}: {i + 1}/{n_surrogates}", flush=True)
            results[kind] = {k: _against(empirical[k], [r[k] for r in rows]) for k in METRICS}
            short = [k for k in METRICS if np.isfinite(empirical[k])
                     and results[kind][k]["n_valid"] < 0.8 * n_surrogates]
            if short:
                warnings.warn(f"{kind}: {', '.join(short)} could not be measured in more than a "
                              "fifth of the surrogates", stacklevel=2)
    finally:
        if pool:
            pool.shutdown()
    return results


def _against(value, null) -> Dict:
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    out = {"empirical": float(value), "surrogate_values": null, "n_valid": len(null),
           "surrogate_mean": np.nan, "surrogate_std": np.nan, "p_value": np.nan, "z_score": np.nan}
    if len(null) > 1:
        mean, sd = null.mean(), null.std(ddof=1)
        out.update(surrogate_mean=float(mean), surrogate_std=float(sd))
        if np.isfinite(value):
            tail = min(np.sum(null >= value), np.sum(null <= value)) + 1
            out.update(p_value=float(min(1.0, 2 * tail / (len(null) + 1))),
                       z_score=float((value - mean) / sd) if sd > 0 else np.nan)
    return out
