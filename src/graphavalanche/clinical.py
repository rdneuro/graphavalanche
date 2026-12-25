"""Profiles of single subjects and comparison of two groups.

Every measure is computed per subject and the subjects are then compared. Pooling the avalanches
of a group would treat one subject's avalanches as independent observations.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy import stats

from .atm import compute_atm
from .criticality import (MIN_AVALANCHES, analyze_criticality, classify_regime,
                          compute_branching_ratio_mr, summarize)
from .detection import detect_avalanches
from .powerlaw import fit_powerlaw_doubly_truncated
from .shape_collapse import optimize_gamma_collapse

SCALARS = ("tau", "alpha", "tau_doubly_truncated", "alpha_doubly_truncated", "gamma_fit",
           "gamma_r_squared", "gamma_pred", "gamma_collapse", "collapse_quality", "dcc", "kappa",
           "sigma_conv", "sigma_conv_std", "sigma_pooled", "sigma_mr", "mr_r_squared",
           "mr_timescale", "ei_proxy", "atm_entropy")
COMPARED = ("n_avalanches", "sigma_conv", "sigma_mr", "tau", "alpha", "gamma_fit", "gamma_pred",
            "gamma_collapse", "dcc", "kappa", "atm_entropy")


def subject_criticality_profile(
    timeseries: np.ndarray, spatial_adjacency, subject_id: str = "",
    threshold_method: str = "zscore", threshold_value: float = 1.0,
    event_type: str = "above_threshold", temporal_radius: int = 1, compute_mr: bool = True,
    compute_collapse: bool = True, compute_doubly_truncated: bool = True, verbose: bool = False,
) -> Dict:
    """All the measures of one subject, in a flat dictionary.

    The numbers named in :data:`SCALARS` are always present, as NaN when they could not be
    computed; a subject with fewer than 10 avalanches has ``regime = 'insufficient_data'``.
    ``sigma_mr`` is the bias-corrected branching parameter from the summed signal, ``m_ci`` its
    interval, and ``regime`` a label for it (for ``sigma_conv`` when ``compute_mr`` is off). The
    ``catalog``, the ``atm`` and the fits (``tau_fit``, ``alpha_fit``) are included.
    """
    catalog = detect_avalanches(timeseries, spatial_adjacency, threshold_method, threshold_value,
                                event_type=event_type, temporal_radius=temporal_radius)
    p = {"subject_id": subject_id, "n_avalanches": catalog.n_avalanches, "catalog": catalog,
         **dict.fromkeys(SCALARS, np.nan), "m_ci": (np.nan, np.nan), "atm": None, "tau_fit": None,
         "alpha_fit": None, "exponent_relation_consistent": False,
         "ei_regime": "undetermined", "regime": "insufficient_data"}
    if compute_mr:
        mr = compute_branching_ratio_mr(timeseries)
        p.update(sigma_mr=mr["m_corrected"], m_ci=mr["m_ci"], mr_r_squared=mr["r_squared"],
                 mr_timescale=mr["timescale"])
    if catalog.n_avalanches < MIN_AVALANCHES:
        return p
    r = analyze_criticality(catalog, compare=False)
    b, relation = r["branching_conventional"], r["exponent_relation"]
    transitions = compute_atm(catalog)
    p.update(tau=r["tau"].exponent, alpha=r["alpha"].exponent, tau_fit=r["tau"],
             alpha_fit=r["alpha"], gamma_fit=r["scaling"]["gamma"],
             gamma_r_squared=r["scaling"]["r_squared"], gamma_pred=relation["predicted_gamma"],
             dcc=r["dcc"], exponent_relation_consistent=relation["is_consistent"],
             kappa=r["kappa"], sigma_conv=b["sigma"], sigma_conv_std=b["sigma_std"],
             sigma_pooled=b["sigma_pooled"], ei_proxy=r["ei_ratio"]["ei_proxy"],
             ei_regime=r["ei_ratio"]["regime"], atm=transitions["atm"],
             atm_entropy=transitions["transition_entropy"])
    if compute_doubly_truncated:
        p["tau_doubly_truncated"] = fit_powerlaw_doubly_truncated(
            catalog.sizes, compare=False).exponent
        p["alpha_doubly_truncated"] = fit_powerlaw_doubly_truncated(
            catalog.durations, compare=False).exponent
    if compute_collapse:
        collapse = optimize_gamma_collapse(catalog)
        p.update(gamma_collapse=collapse["gamma_optimal"],
                 collapse_quality=collapse["collapse_error_optimal"])
    p["regime"] = classify_regime(p["sigma_mr"] if compute_mr else p["sigma_conv"])
    if verbose:
        print(f"  subject {subject_id}: {p['regime']}\n{summarize(r, catalog)}")
    return p


def _adjust(p: np.ndarray):
    """Holm and Benjamini-Hochberg adjusted p-values."""
    order = np.argsort(p)
    ranked, m = p[order], len(p)
    holm, fdr = np.empty(m), np.empty(m)
    holm[order] = np.minimum(1, np.maximum.accumulate(ranked * (m - np.arange(m))))
    fdr[order] = np.minimum(1, np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1])
    return holm, fdr


def group_comparison(profiles_group1: List[Dict], profiles_group2: List[Dict],
                     group_names: tuple = ("Group 1", "Group 2"),
                     metrics_to_compare: Optional[List[str]] = None, verbose: bool = False) -> Dict:
    """Compare two groups of profiles, one measure at a time.

    For each measure: means and sample standard deviations, Mann-Whitney U and Welch t tests,
    Cohen's d and the rank-biserial correlation (both positive when group 1 is higher), and the
    Mann-Whitney p-value adjusted over all the measures, ``p_holm`` and ``p_fdr``. A measure with
    fewer than three valid subjects in a group is ``{'insufficient_data': True}``.
    """
    results = {}
    for name in metrics_to_compare or COMPARED:
        a, b = (np.array([p.get(name, np.nan) for p in g], float)
                for g in (profiles_group1, profiles_group2))
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 3 or len(b) < 3:
            results[name] = {"insufficient_data": True}
            continue
        va, vb = a.var(ddof=1), b.var(ddof=1)
        pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
        u, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
        t, p_t = stats.ttest_ind(a, b, equal_var=False) if pooled > 0 else (np.nan, np.nan)
        results[name] = {
            "group1_values": a, "group2_values": b,
            "group1_mean": float(a.mean()), "group1_std": float(np.sqrt(va)),
            "group2_mean": float(b.mean()), "group2_std": float(np.sqrt(vb)),
            "mann_whitney_U": float(u), "mann_whitney_p": float(p_u),
            "welch_t": float(t), "welch_p": float(t if np.isnan(t) else p_t),
            "cohens_d": float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan,
            "rank_biserial_r": float(2 * u / (len(a) * len(b)) - 1)}
    tested = [k for k, r in results.items() if "mann_whitney_p" in r]
    if tested:
        holm, fdr = _adjust(np.array([results[k]["mann_whitney_p"] for k in tested]))
        for k, h, q in zip(tested, holm, fdr):
            results[k].update(p_holm=float(h), p_fdr=float(q))
    if verbose:
        print(f"  {group_names[0]} (n = {len(profiles_group1)}) vs {group_names[1]} "
              f"(n = {len(profiles_group2)})")
        for k in tested:
            r = results[k]
            print(f"  {k:<16s}{r['group1_mean']:9.3f} +- {r['group1_std']:<8.3f}"
                  f"{r['group2_mean']:9.3f} +- {r['group2_std']:<8.3f} d {r['cohens_d']:+.2f}  "
                  f"p {r['mann_whitney_p']:.4f}  Holm {r['p_holm']:.4f}")
    return results
