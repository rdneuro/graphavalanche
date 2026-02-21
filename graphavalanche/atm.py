"""
Avalanche Transition Matrices (ATMs).

ATMs encode the probability P(region j active at t+1 | region i active at t),
averaged across all avalanches. They reveal the propagation topology of
neuronal avalanches and correlate with structural connectivity.

ATMs reconfigure with cognitive state and disease, providing a rich
biomarker beyond scalar criticality metrics.

References:
    Sorrentino et al. (2021) eLife 10:e67400
    Sorrentino et al. (2023) iScience
"""

import numpy as np
from scipy import stats, sparse
from typing import Optional, Dict

from .detection import AvalancheCatalog


def compute_atm(
    catalog: AvalancheCatalog,
    normalize: str = "row",
) -> Dict:
    """
    Compute the Avalanche Transition Matrix from an avalanche catalog.

    For each avalanche, iterates through consecutive time steps and tallies
    transitions: if region i was active at time t and region j is active
    at time t+1, increment ATM[i, j].

    Parameters
    ----------
    catalog : AvalancheCatalog
        Must contain avalanches with active_nodes_per_step populated.
    normalize : str
        'row': row-normalize (transition probabilities per source region)
        'global': divide by total transitions
        'none': raw counts

    Returns
    -------
    dict with:
        'atm': (N, N) transition matrix
        'n_transitions': total number of observed transitions
        'n_avalanches_used': number of avalanches with duration ≥ 2
        'transition_entropy': Shannon entropy of the ATM
    """
    N = catalog.n_nodes
    atm = np.zeros((N, N), dtype=float)
    n_transitions = 0
    n_used = 0

    for av in catalog.avalanches:
        if av.duration < 2 or len(av.active_nodes_per_step) < 2:
            continue
        n_used += 1

        for t in range(len(av.active_nodes_per_step) - 1):
            nodes_t = av.active_nodes_per_step[t]
            nodes_t1 = av.active_nodes_per_step[t + 1]

            if len(nodes_t) == 0 or len(nodes_t1) == 0:
                continue

            for i in nodes_t:
                for j in nodes_t1:
                    atm[i, j] += 1
                    n_transitions += 1

    # Normalize
    if normalize == "row":
        row_sums = atm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        atm = atm / row_sums
    elif normalize == "global":
        if n_transitions > 0:
            atm = atm / n_transitions
    # else: raw counts

    # Transition entropy
    atm_flat = atm[atm > 0].flatten()
    if len(atm_flat) > 0 and normalize in ("row", "global"):
        entropy = float(-np.sum(atm_flat * np.log2(atm_flat + 1e-15)))
    else:
        entropy = np.nan

    return {
        "atm": atm,
        "n_transitions": n_transitions,
        "n_avalanches_used": n_used,
        "transition_entropy": entropy,
    }


def atm_sc_correlation(
    atm: np.ndarray,
    sc_matrix: np.ndarray,
    method: str = "spearman",
) -> Dict:
    """
    Correlate the ATM with structural connectivity.

    Sorrentino et al. (2021) found r = 0.37 (p < 0.0001) between
    ATM transition probabilities and SC weights, supporting the
    biological validity of graph-based avalanche detection with
    SC-defined adjacency.

    Parameters
    ----------
    atm : (N, N) avalanche transition matrix
    sc_matrix : (N, N) structural connectivity matrix
    method : 'spearman' or 'pearson'

    Returns
    -------
    dict with 'r', 'p_value', 'method', 'n_pairs'
    """
    # Use upper triangle (exclude diagonal)
    mask = np.triu(np.ones_like(atm, dtype=bool), k=1)
    atm_vec = atm[mask]
    sc_vec = sc_matrix[mask]

    # Remove zeros from both
    valid = (atm_vec > 0) | (sc_vec > 0)
    atm_vec = atm_vec[valid]
    sc_vec = sc_vec[valid]

    if len(atm_vec) < 5:
        return {"r": np.nan, "p_value": np.nan, "method": method, "n_pairs": 0}

    if method == "spearman":
        r, p = stats.spearmanr(atm_vec, sc_vec)
    else:
        r, p = stats.pearsonr(atm_vec, sc_vec)

    return {
        "r": float(r),
        "p_value": float(p),
        "method": method,
        "n_pairs": len(atm_vec),
    }
