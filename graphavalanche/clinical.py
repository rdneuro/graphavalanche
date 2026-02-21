"""
Clinical Criticality Analysis Pipeline.

Per-subject analysis outperforms group pooling (Xu et al. 2022).
This module computes per-subject criticality profiles, maps subjects
onto the subcritical-critical-supercritical spectrum, and provides
group-level statistical comparison.

Key clinical findings in the literature:
    - Epilepsy: supercritical (σ=1.65±0.24 during IEA, Arviv et al. 2016)
    - DOC: departure from criticality (Tagliazucchi et al. 2016)
    - AD: progressive supercritical shift (Javed et al. 2025)
    - COVID-19/neuroinflammation: NO EXISTING STUDY (research gap)

The branching ratio shows the largest effect size for clinical
discrimination. The MR estimator should be preferred for fMRI.

References:
    Xu, Feng & Yu (2022) Hum Brain Mapp 43:2534-2553
    Arviv et al. (2016) J Neurosci 36:12276-12292
    Tagliazucchi et al. (2016) J R Soc Interface 13:20151027
    Wilting & Priesemann (2018) Nat Commun 9:2325
"""

import numpy as np
from scipy import stats
from typing import Optional, Dict, List, Union
from scipy import sparse

from .detection import detect_avalanches, AvalancheCatalog
from .powerlaw import fit_powerlaw_discrete, fit_powerlaw_doubly_truncated
from .criticality import (
    compute_branching_ratio,
    compute_branching_ratio_mr,
    fit_size_duration_scaling,
    compute_exponent_relation,
    compute_dcc,
    compute_functional_ei_ratio,
)
from .shape_collapse import optimize_gamma_collapse
from .atm import compute_atm


def subject_criticality_profile(
    timeseries: np.ndarray,
    spatial_adjacency: Union[np.ndarray, sparse.csr_matrix],
    subject_id: str = "",
    threshold_method: str = "zscore",
    threshold_value: float = 1.0,
    event_type: str = "above_threshold",
    temporal_radius: int = 1,
    compute_mr: bool = True,
    compute_collapse: bool = True,
    compute_doubly_truncated: bool = True,
    verbose: bool = True,
) -> Dict:
    """
    Compute the full criticality profile for a single subject.

    This is the recommended entry point for clinical analysis. Produces
    all metrics needed to place the subject on the subcritical-supercritical
    spectrum.

    Parameters
    ----------
    timeseries : (N, T) array for this subject
    spatial_adjacency : (N, N) adjacency matrix
    subject_id : str
    threshold_method, threshold_value, event_type, temporal_radius : detection params
    compute_mr : bool — compute MR branching estimator
    compute_collapse : bool — optimize shape collapse
    compute_doubly_truncated : bool — fit doubly-truncated power law
    verbose : bool

    Returns
    -------
    profile : dict with all per-subject metrics:
        'subject_id', 'n_avalanches',
        'tau', 'alpha', 'gamma_fit', 'gamma_pred', 'gamma_collapse',
        'sigma_conv', 'sigma_mr', 'm_ci',
        'kappa', 'dcc',
        'exponent_relation_consistent',
        'collapse_quality',
        'ei_ratio',
        'regime',
        'catalog': the AvalancheCatalog
        'atm': the avalanche transition matrix
    """
    if verbose:
        print(f"\n  Subject: {subject_id}")
        print(f"  {'=' * 50}")

    # Detect avalanches
    catalog = detect_avalanches(
        timeseries, spatial_adjacency,
        threshold_method=threshold_method,
        threshold_value=threshold_value,
        event_type=event_type,
        temporal_radius=temporal_radius,
        verbose=verbose,
    )

    profile = {
        "subject_id": subject_id,
        "n_avalanches": catalog.n_avalanches,
        "catalog": catalog,
    }

    if catalog.n_avalanches < 10:
        if verbose:
            print("  ⚠ Insufficient avalanches for reliable analysis")
        profile["regime"] = "insufficient_data"
        return profile

    # Power-law fits
    fit_s = fit_powerlaw_discrete(catalog.sizes)
    fit_d = fit_powerlaw_discrete(catalog.durations)
    profile["tau"] = fit_s.exponent
    profile["alpha"] = fit_d.exponent
    profile["tau_fit"] = fit_s
    profile["alpha_fit"] = fit_d

    # Doubly-truncated
    if compute_doubly_truncated:
        fit_s_dt = fit_powerlaw_doubly_truncated(catalog.sizes)
        fit_d_dt = fit_powerlaw_doubly_truncated(catalog.durations)
        profile["tau_doubly_truncated"] = fit_s_dt.exponent
        profile["alpha_doubly_truncated"] = fit_d_dt.exponent

    # Size-duration scaling
    scaling = fit_size_duration_scaling(catalog.sizes, catalog.durations)
    profile["gamma_fit"] = scaling["gamma"]
    profile["gamma_r_squared"] = scaling["r_squared"]

    # Exponent relation
    exp_rel = compute_exponent_relation(fit_s.exponent, fit_d.exponent, scaling["gamma"])
    profile["gamma_pred"] = exp_rel["predicted_gamma"]
    profile["dcc"] = exp_rel["dcc"]
    profile["exponent_relation_consistent"] = exp_rel["is_consistent"]

    # Branching ratio (conventional)
    branching = compute_branching_ratio(catalog)
    profile["sigma_conv"] = branching["sigma"]
    profile["sigma_conv_std"] = branching["sigma_std"]

    # MR branching estimator
    if compute_mr:
        mr = compute_branching_ratio_mr(timeseries)
        profile["sigma_mr"] = mr["m_hat"]
        profile["m_ci"] = mr["m_ci"]
        profile["mr_r_squared"] = mr["r_squared"]
    else:
        profile["sigma_mr"] = np.nan
        profile["m_ci"] = (np.nan, np.nan)

    # DCC
    profile["kappa"] = compute_dcc(catalog)

    # Shape collapse
    if compute_collapse:
        collapse = optimize_gamma_collapse(catalog)
        profile["gamma_collapse"] = collapse["gamma_optimal"]
        profile["collapse_quality"] = collapse["collapse_error_optimal"]
    else:
        profile["gamma_collapse"] = np.nan
        profile["collapse_quality"] = np.nan

    # E/I ratio
    ei = compute_functional_ei_ratio(catalog, fit_s)
    profile["ei_proxy"] = ei["ei_proxy"]
    profile["ei_regime"] = ei["regime"]

    # ATM
    atm_result = compute_atm(catalog)
    profile["atm"] = atm_result["atm"]
    profile["atm_entropy"] = atm_result["transition_entropy"]

    # Classify regime (using MR if available, else conventional)
    sigma_primary = profile["sigma_mr"] if not np.isnan(profile.get("sigma_mr", np.nan)) else profile["sigma_conv"]
    profile["regime"] = _classify_clinical_regime(sigma_primary, profile["kappa"])

    if verbose:
        print(f"\n  Results:")
        print(f"    τ={profile['tau']:.3f}, α={profile['alpha']:.3f}")
        print(f"    γ_fit={profile['gamma_fit']:.3f}, "
              f"γ_pred={profile['gamma_pred']:.3f}, "
              f"γ_collapse={profile['gamma_collapse']:.3f}")
        print(f"    σ_conv={profile['sigma_conv']:.3f}, "
              f"σ_MR={profile['sigma_mr']:.3f}")
        print(f"    κ={profile['kappa']:.3f}")
        print(f"    Regime: {profile['regime']}")

    return profile


def _classify_clinical_regime(sigma: float, kappa: float) -> str:
    """Classify dynamical regime from criticality metrics."""
    if np.isnan(sigma):
        return "undetermined"
    if sigma < 0.90:
        return "subcritical"
    elif sigma < 0.98:
        return "slightly_subcritical"
    elif sigma <= 1.02:
        return "near_critical"
    elif sigma <= 1.10:
        return "slightly_supercritical"
    else:
        return "supercritical"


# =========================================================================
# Group-level comparison
# =========================================================================

def group_comparison(
    profiles_group1: List[Dict],
    profiles_group2: List[Dict],
    group_names: tuple = ("Group 1", "Group 2"),
    metrics_to_compare: Optional[List[str]] = None,
    verbose: bool = True,
) -> Dict:
    """
    Statistical comparison of criticality profiles between two groups.

    Uses Mann-Whitney U test (non-parametric) and Welch's t-test,
    with effect sizes (Cohen's d and rank-biserial correlation).

    Parameters
    ----------
    profiles_group1, profiles_group2 : lists of subject profiles
    group_names : tuple of str
    metrics_to_compare : list of metric keys. Default: standard set.
    verbose : bool

    Returns
    -------
    results : dict per metric with:
        'group1_values', 'group2_values',
        'mann_whitney_U', 'mann_whitney_p',
        'welch_t', 'welch_p',
        'cohens_d', 'rank_biserial_r',
        'group1_mean', 'group1_std',
        'group2_mean', 'group2_std'
    """
    if metrics_to_compare is None:
        metrics_to_compare = [
            "sigma_conv", "sigma_mr", "kappa", "tau", "alpha",
            "gamma_fit", "gamma_pred", "dcc", "n_avalanches",
            "collapse_quality", "ei_proxy", "atm_entropy",
        ]

    results = {}

    if verbose:
        print(f"\n  Group Comparison: {group_names[0]} (n={len(profiles_group1)}) "
              f"vs {group_names[1]} (n={len(profiles_group2)})")
        print(f"  {'=' * 65}")
        print(f"  {'Metric':18s} {'G1 mean±sd':16s} {'G2 mean±sd':16s} "
              f"{'Cohen d':8s} {'U-p':8s}")
        print(f"  {'-' * 65}")

    for metric in metrics_to_compare:
        vals1 = np.array([p.get(metric, np.nan) for p in profiles_group1], dtype=float)
        vals2 = np.array([p.get(metric, np.nan) for p in profiles_group2], dtype=float)

        # Remove NaN
        vals1 = vals1[~np.isnan(vals1)]
        vals2 = vals2[~np.isnan(vals2)]

        if len(vals1) < 3 or len(vals2) < 3:
            results[metric] = {"insufficient_data": True}
            continue

        # Mann-Whitney U
        try:
            U, mw_p = stats.mannwhitneyu(vals1, vals2, alternative="two-sided")
            # Rank-biserial correlation
            n1, n2 = len(vals1), len(vals2)
            rb_r = 1 - (2 * U) / (n1 * n2)
        except Exception:
            U, mw_p, rb_r = np.nan, np.nan, np.nan

        # Welch's t-test
        try:
            t_stat, t_p = stats.ttest_ind(vals1, vals2, equal_var=False)
        except Exception:
            t_stat, t_p = np.nan, np.nan

        # Cohen's d
        pooled_std = np.sqrt(
            ((len(vals1) - 1) * np.var(vals1) + (len(vals2) - 1) * np.var(vals2))
            / (len(vals1) + len(vals2) - 2)
        )
        cohens_d = (np.mean(vals1) - np.mean(vals2)) / pooled_std if pooled_std > 0 else np.nan

        results[metric] = {
            "group1_values": vals1,
            "group2_values": vals2,
            "group1_mean": float(np.mean(vals1)),
            "group1_std": float(np.std(vals1)),
            "group2_mean": float(np.mean(vals2)),
            "group2_std": float(np.std(vals2)),
            "mann_whitney_U": float(U) if not np.isnan(U) else np.nan,
            "mann_whitney_p": float(mw_p) if not np.isnan(mw_p) else np.nan,
            "welch_t": float(t_stat) if not np.isnan(t_stat) else np.nan,
            "welch_p": float(t_p) if not np.isnan(t_p) else np.nan,
            "cohens_d": float(cohens_d) if not np.isnan(cohens_d) else np.nan,
            "rank_biserial_r": float(rb_r) if not np.isnan(rb_r) else np.nan,
        }

        if verbose:
            m1 = f"{np.mean(vals1):.3f}±{np.std(vals1):.3f}"
            m2 = f"{np.mean(vals2):.3f}±{np.std(vals2):.3f}"
            d_str = f"{cohens_d:+.3f}" if not np.isnan(cohens_d) else "N/A"
            p_str = f"{mw_p:.4f}" if not np.isnan(mw_p) else "N/A"
            sig = ""
            if not np.isnan(mw_p):
                if mw_p < 0.001:
                    sig = "***"
                elif mw_p < 0.01:
                    sig = "**"
                elif mw_p < 0.05:
                    sig = "*"
            print(f"  {metric:18s} {m1:16s} {m2:16s} {d_str:8s} {p_str:8s}{sig}")

    return results
