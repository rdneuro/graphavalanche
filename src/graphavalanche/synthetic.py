"""Synthetic data with a known answer.

Everything the examples and the tests need: a modular connectome, a branching process that runs
on it with a chosen branching parameter, and a simple BOLD transform. No real subject is
involved.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .detection import Avalanche, AvalancheCatalog


def modular_connectome(n_nodes: int = 200, n_modules: int = 7, density: float = 0.15,
                       seed: int = 0) -> Dict:
    """Connectome with spatially compact modules, stronger inside than between them.

    Nodes sit on two half-ellipsoids. The probability of an edge falls with distance and rises
    inside a module; the weights are log-normal, as in tractography. Returns ``sc``, ``coords``
    (mm) and ``modules``.
    """
    rng = np.random.default_rng(seed)
    k = np.arange(n_nodes) + 0.5                                   # even cover of a sphere
    phi, theta = np.arccos(1 - 2 * k / n_nodes), np.pi * (1 + 5 ** 0.5) * k
    coords = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    coords = coords * [62.0, 80.0, 52.0] + rng.normal(0, 1.5, (n_nodes, 3))
    coords[:, 0] += np.sign(coords[:, 0]) * 4
    folded = coords * [0, 1, 1] + np.abs(coords[:, [0]]) * [1, 0, 0]     # modules are bilateral
    centers = folded[[int(rng.integers(n_nodes))]]
    while len(centers) < n_modules:
        far = np.linalg.norm(folded[:, None] - centers, axis=-1).min(1).argmax()
        centers = np.r_[centers, folded[[far]]]
    modules = np.linalg.norm(folded[:, None] - centers, axis=-1).argmin(1)
    order = np.lexsort((coords[:, 1], coords[:, 0] > 0, modules))
    coords, modules = coords[order], modules[order]
    dist = np.linalg.norm(coords[:, None] - coords, axis=-1)
    i, j = np.triu_indices(n_nodes, 1)
    affinity = -dist[i, j] / 25 + 1.5 * (modules[i] == modules[j]) + rng.gumbel(0, 1, len(i))
    keep = np.argsort(-affinity)[:int(round(density * len(i)))]
    sc = np.zeros((n_nodes, n_nodes))
    sc[i[keep], j[keep]] = np.exp(rng.normal(-dist[i[keep], j[keep]] / 40, 0.8))
    return {"sc": sc + sc.T, "coords": coords, "modules": modules}


def branching_network(sc: np.ndarray, m: float = 0.98, drive: float = 0.002,
                      n_timepoints: int = 2000, seed: int = 0, burn_in: int = 500) -> np.ndarray:
    """Branching process on a connectome; boolean ``(nodes, time)``.

    Each active node activates its neighbors independently, with probabilities proportional to
    the weights and adding up to ``m``. Every node also turns on by itself with probability
    ``drive`` per frame. Two parents can hit the same child, so the effective branching parameter
    is slightly below ``m`` when many nodes are active.
    """
    rng = np.random.default_rng(seed)
    w = np.asarray(sc, float)
    p = np.minimum(m * w / np.maximum(w.sum(axis=1, keepdims=True), 1e-300), 1.0)
    log_stay = np.log1p(-np.minimum(p, 1 - 1e-12))
    x = np.zeros((len(w), n_timepoints + burn_in), dtype=bool)
    for t in range(1, x.shape[1]):
        silent = np.exp(x[:, t - 1] @ log_stay) * (1 - drive)
        x[:, t] = rng.random(len(w)) >= silent
    return x[:, burn_in:]


def bold_from_activity(activity: np.ndarray, steps_per_tr: int = 4, dt: float = 0.5,
                       noise: float = 0.5, seed: int = 0) -> np.ndarray:
    """Convolve with a double-gamma hemodynamic response, sample every TR, add noise.

    ``dt`` is the duration of one step of ``activity`` in seconds; ``noise`` is relative to the
    standard deviation of each node.
    """
    from scipy.signal import fftconvolve
    from scipy.stats import gamma

    rng = np.random.default_rng(seed)
    t = np.arange(0, 30, dt)
    hrf = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6
    y = fftconvolve(np.asarray(activity, float), hrf[None], axes=1)[:, :np.shape(activity)[1]]
    y = y[:, ::steps_per_tr]
    sd = y.std(axis=1, keepdims=True)
    y = (y - y.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1)
    return y + noise * rng.standard_normal(y.shape)


def example_subject(m: float = 0.98, n_nodes: int = 200, n_timepoints: int = 400,
                    seed: int = 0) -> Dict:
    """One synthetic subject: ``timeseries`` (nodes, time), ``sc``, ``coords``, ``modules``, ``m``."""
    brain = modular_connectome(n_nodes=n_nodes, seed=seed)
    activity = branching_network(brain["sc"], m=m, n_timepoints=4 * n_timepoints, seed=seed)
    return {**brain, "timeseries": bold_from_activity(activity, seed=seed), "m": m}


def catalog_from_profiles(profiles: List[np.ndarray], n_nodes: int = 1,
                          gap: int = 1) -> AvalancheCatalog:
    """Catalog from bare temporal profiles, placed one after the other with silent gaps."""
    avalanches, t = [], 0
    for p in profiles:
        p = np.asarray(p)
        avalanches.append(Avalanche(0, int(p.sum()), len(p), 0, int(p.max()), int(p.argmax()), t,
                                    t + len(p) - 1, np.array([], int), p))
        t += len(p) + gap
    avalanches.sort(key=lambda a: -a.size)
    for i, a in enumerate(avalanches):
        a.avalanche_id = i
    return AvalancheCatalog(
        avalanches, np.array([a.size for a in avalanches], int),
        np.array([a.duration for a in avalanches], int), np.zeros(len(avalanches), int),
        len(avalanches), np.nan, "synthetic", "above_threshold", n_nodes, t + 1, 1,
        {"dropped_profiles": []})


def galton_watson(m: float, n_avalanches: int = 5000, max_duration: int = 1000,
                  seed: int = 0) -> List[np.ndarray]:
    """Avalanches of the textbook branching process: one ancestor, Poisson(m) offspring.

    At ``m = 1`` sizes follow a power law with exponent 3/2, durations one with exponent 2, and
    the mean size grows as the square of the duration.
    """
    rng = np.random.default_rng(seed)
    z = np.ones(n_avalanches, dtype=np.int64)
    history = [z.copy()]
    for _ in range(max_duration - 1):
        z = rng.poisson(m * z)
        if not z.any():
            break
        history.append(z.copy())
    h = np.array(history)
    return [col[:int((col > 0).sum())] for col in h.T]
