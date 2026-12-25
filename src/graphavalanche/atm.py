"""Avalanche transition matrices (Sorrentino et al. 2021, eLife 10:e67400).

Entry (i, j) is the probability that node j is active in the next frame of an avalanche, given
that node i is active now.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import sparse, stats

from .detection import AvalancheCatalog


def compute_atm(catalog: AvalancheCatalog, normalize: str = "probability") -> Dict:
    """Transition matrix of a catalog.

    Parameters
    ----------
    normalize : 'probability' divides the transitions i -> j by the number of times i was active
        and could be followed (its activations in the last frame of the recording are left out);
        'row' makes each row add up to 1, the share of the transitions of i that go to j;
        'global' divides by all the transitions; 'none' returns counts.

    Returns a dict with ``atm``, ``n_transitions``, ``n_avalanches_used`` (those with at least two
    frames), ``activations`` (denominators, per node) and ``transition_entropy``, in bits, of the
    joint distribution of the pairs (i, j).
    """
    if normalize not in ("probability", "row", "global", "none"):
        raise ValueError(f"unknown normalization {normalize!r}")
    n = catalog.n_nodes
    now_n, now_s, next_n, next_s, step, used = [], [], [], [], 0, 0
    activations = np.zeros(n)
    for a in catalog.avalanches:
        used += a.duration >= 2
        for t, nodes in enumerate(a.active_nodes_per_step):
            if a.t_start + t < catalog.n_timepoints - 1:
                activations[nodes] += 1
            if t + 1 < a.duration:
                following = a.active_nodes_per_step[t + 1]
                now_n.append(nodes)
                now_s.append(np.full(len(nodes), step))
                next_n.append(following)
                next_s.append(np.full(len(following), step))
                step += 1
    if step:
        def incidence(nodes, steps):
            nodes, steps = np.concatenate(nodes), np.concatenate(steps)
            return sparse.csr_matrix((np.ones(len(nodes)), (nodes, steps)), shape=(n, step))
        counts = (incidence(now_n, now_s) @ incidence(next_n, next_s).T).toarray()
    else:
        counts = np.zeros((n, n))
    total = counts.sum()
    if normalize == "probability":
        atm = counts / np.maximum(activations, 1)[:, None]
    elif normalize == "row":
        atm = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    else:
        atm = counts / max(total, 1) if normalize == "global" else counts
    p = counts[counts > 0] / total if total else np.array([])
    return {"atm": atm, "n_transitions": int(total), "n_avalanches_used": int(used),
            "activations": activations.astype(int),
            "transition_entropy": float(-(p * np.log2(p)).sum()) if len(p) else np.nan}


def atm_sc_correlation(atm: np.ndarray, sc_matrix: np.ndarray, method: str = "spearman",
                       n_permutations: int = 1000, seed: int = 42) -> Dict:
    """Correlation between a transition matrix and structural connectivity.

    Both matrices are made symmetric and all the pairs of nodes are used, zeros included. The
    p-value comes from permuting the nodes of one matrix (Mantel test), because the pairs that
    share a node are not independent.

    If the avalanches were detected on a graph made from this same connectivity, part of the
    correlation is built in. To use it as evidence, detect them with
    :func:`~graphavalanche.detection.adjacency_full` instead.
    """
    a, s = np.asarray(atm, float), np.asarray(sc_matrix, float)
    if a.shape != s.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"the matrices must be square and equal in size; got {a.shape}, {s.shape}")
    if method not in ("spearman", "pearson"):
        raise ValueError(f"method must be 'spearman' or 'pearson'; got {method!r}")
    a, s = 0.5 * (a + a.T), 0.5 * (s + s.T)
    i, j = np.triu_indices(len(a), 1)
    x, y = a[i, j], s[i, j]
    if len(x) < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"r": np.nan, "p_value": np.nan, "method": method, "n_pairs": len(x)}
    if method == "spearman":
        x, y = stats.rankdata(x), stats.rankdata(y)
    x, y = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    r = float(x @ y / len(x))
    p = np.nan
    if n_permutations:
        full = np.zeros_like(a)
        full[i, j] = full[j, i] = x
        rng = np.random.default_rng(seed)
        null = np.empty(n_permutations)
        for k in range(n_permutations):
            o = rng.permutation(len(a))
            null[k] = full[o[i], o[j]] @ y / len(x)
        p = float((np.sum(np.abs(null) >= abs(r)) + 1) / (n_permutations + 1))
    return {"r": r, "p_value": p, "method": method, "n_pairs": len(x)}
