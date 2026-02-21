"""
Criticality Metrics for Neuronal Avalanche Analysis.

Implements the full battery of criticality signatures:

1. Branching ratio — conventional and MR estimator (Wilting & Priesemann 2018)
2. Size-duration scaling: ⟨S⟩ ~ T^γ where γ = 1/σνz
3. Crackling noise exponent relation: γ = (α-1)/(τ-1) (Sethna et al. 2001)
4. DCC κ: deviation from criticality coefficient
5. Integrated analysis pipeline with criticality score

The MR estimator is strongly preferred for fMRI because the conventional
branching ratio systematically underestimates under spatial subsampling
(true m=0.99, sampling 100/10000 units → m̂=0.37).

References:
    Wilting & Priesemann (2018) Nat Commun 9:2325
    Friedman et al. (2012) Phys Rev Lett 108:208102
    Sethna, Dahmen & Myers (2001) Nature 410:242-250
    Ma et al. (2019) Neuron 104:655-664
    Spitzner et al. (2021) PLoS ONE 16:e0249447
"""

import numpy as np
from scipy import optimize, stats
from typing import Optional, Dict
import warnings

from .detection import AvalancheCatalog
from .powerlaw import PowerLawFit, fit_powerlaw_discrete


# =========================================================================
# Branching ratio — conventional
# =========================================================================

def compute_branching_ratio(catalog: AvalancheCatalog) -> Dict:
    """
    Conventional branching ratio σ = ⟨A(t+1)/A(t)⟩.

    At criticality, σ = 1. This estimate is biased downward under
    spatial subsampling — use compute_branching_ratio_mr for fMRI.

    Returns
    -------
    dict with keys:
        'sigma': mean branching ratio
        'sigma_std': standard deviation
        'sigma_sem': standard error of the mean
        'ratios': array of per-step ratios
        'n_ratios': number of valid ratios
    """
    ratios = []
    for av in catalog.avalanches:
        profile = av.temporal_profile.astype(float)
        for t in range(len(profile) - 1):
            if profile[t] > 0:
                ratios.append(profile[t + 1] / profile[t])

    ratios = np.array(ratios)

    if len(ratios) == 0:
        return {"sigma": np.nan, "sigma_std": np.nan, "sigma_sem": np.nan,
                "ratios": np.array([]), "n_ratios": 0}

    return {
        "sigma": float(np.mean(ratios)),
        "sigma_std": float(np.std(ratios)),
        "sigma_sem": float(np.std(ratios) / np.sqrt(len(ratios))),
        "ratios": ratios,
        "n_ratios": len(ratios),
    }


# =========================================================================
# Branching ratio — MR estimator (Wilting & Priesemann 2018)
# =========================================================================

def compute_branching_ratio_mr(
    timeseries: np.ndarray,
    max_lag: int = 30,
    min_lag: int = 1,
    method: str = "ols",
) -> Dict:
    """
    MR (Multistep Regression) estimator for branching parameter m.

    Exploits the autocorrelation structure: r_k = b · m^k, where b is
    an unknown subsampling factor. Fitting log(r_k) vs k yields log(m)
    independently of b, providing subsampling-robust estimation.

    This is the correct estimator for fMRI where spatial subsampling
    is inherent (parcellation samples ~100-400 of ~10^5 cortical columns).

    Parameters
    ----------
    timeseries : (N, T) activity matrix
        Can be raw BOLD or z-scored. The estimator uses the
        aggregate activity A(t) = Σ_i x_i(t).
    max_lag : int
        Maximum lag for autocorrelation regression.
    min_lag : int
        Minimum lag to include (avoids HRF-related autocorrelation artifacts).
    method : str
        'ols' for ordinary least squares, 'wls' for weighted least squares.

    Returns
    -------
    dict with keys:
        'm_hat': estimated branching parameter
        'm_ci': (lo, hi) 95% confidence interval
        'r_squared': R² of the log-autocorrelation regression
        'autocorr': array of autocorrelation values r_k
        'lags': array of lag values
        'intercept': log(b) — encodes subsampling factor
    """
    # Aggregate activity: sum across spatial dimension
    if timeseries.ndim == 2:
        A = timeseries.sum(axis=0).astype(float)
    else:
        A = timeseries.astype(float)

    T = len(A)
    A_mean = np.mean(A)
    A_centered = A - A_mean
    var_A = np.var(A)

    if var_A == 0:
        return {"m_hat": np.nan, "m_ci": (np.nan, np.nan), "r_squared": np.nan,
                "autocorr": np.array([]), "lags": np.array([]),
                "intercept": np.nan}

    # Compute autocorrelation at each lag
    lags = np.arange(min_lag, max_lag + 1)
    autocorr = np.zeros(len(lags))

    for i, k in enumerate(lags):
        if k >= T:
            autocorr[i] = np.nan
            continue
        autocorr[i] = np.mean(A_centered[:T - k] * A_centered[k:]) / var_A

    # Keep only positive autocorrelation values (log requires > 0)
    valid = autocorr > 0
    if np.sum(valid) < 3:
        return {"m_hat": np.nan, "m_ci": (np.nan, np.nan), "r_squared": np.nan,
                "autocorr": autocorr, "lags": lags, "intercept": np.nan}

    log_r = np.log(autocorr[valid])
    k_valid = lags[valid].astype(float)

    # Fit: log(r_k) = log(b) + k * log(m)
    if method == "wls":
        # Weight by number of pairs contributing to each r_k
        weights = T - k_valid
        weights = weights / weights.sum()
    else:
        weights = np.ones(len(k_valid)) / len(k_valid)

    # Weighted linear regression
    k_mean = np.average(k_valid, weights=weights)
    log_r_mean = np.average(log_r, weights=weights)
    cov_kr = np.average((k_valid - k_mean) * (log_r - log_r_mean), weights=weights)
    var_k = np.average((k_valid - k_mean) ** 2, weights=weights)

    if var_k == 0:
        return {"m_hat": np.nan, "m_ci": (np.nan, np.nan), "r_squared": np.nan,
                "autocorr": autocorr, "lags": lags, "intercept": np.nan}

    slope = cov_kr / var_k
    intercept = log_r_mean - slope * k_mean

    m_hat = np.exp(slope)

    # R² of the fit
    predicted = intercept + slope * k_valid
    ss_res = np.average((log_r - predicted) ** 2, weights=weights)
    ss_tot = np.average((log_r - log_r_mean) ** 2, weights=weights)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    # Confidence interval via bootstrap on the residuals
    residuals = log_r - predicted
    n_boot = 1000
    rng = np.random.default_rng(42)
    m_boots = []
    for _ in range(n_boot):
        boot_idx = rng.choice(len(k_valid), size=len(k_valid), replace=True)
        boot_log_r = predicted[boot_idx] + rng.choice(residuals, size=len(k_valid))
        boot_k = k_valid[boot_idx]
        try:
            bslope, _ = np.polyfit(boot_k, boot_log_r, 1)
            m_boots.append(np.exp(bslope))
        except Exception:
            continue

    if len(m_boots) > 10:
        m_ci = (float(np.percentile(m_boots, 2.5)), float(np.percentile(m_boots, 97.5)))
    else:
        m_ci = (np.nan, np.nan)

    return {
        "m_hat": float(m_hat),
        "m_ci": m_ci,
        "r_squared": float(r_squared),
        "autocorr": autocorr,
        "lags": lags,
        "intercept": float(intercept),
    }


# =========================================================================
# Size-duration scaling
# =========================================================================

def fit_size_duration_scaling(
    sizes: np.ndarray,
    durations: np.ndarray,
) -> Dict:
    """
    Fit ⟨S⟩(D) ~ D^γ where γ = 1/σνz.

    Groups avalanches by duration, computes mean size per duration,
    and fits log-linear regression.

    Returns
    -------
    dict with 'gamma', 'intercept', 'r_squared', 'unique_durations', 'mean_sizes'
    """
    if len(sizes) < 5 or len(durations) < 5:
        return {"gamma": np.nan, "intercept": np.nan, "r_squared": np.nan,
                "unique_durations": np.array([]), "mean_sizes": np.array([])}

    unique_d = np.unique(durations)
    mean_s = np.array([np.mean(sizes[durations == d]) for d in unique_d])

    # Remove zeros/negatives for log fitting
    valid = (unique_d > 0) & (mean_s > 0)
    if np.sum(valid) < 2:
        return {"gamma": np.nan, "intercept": np.nan, "r_squared": np.nan,
                "unique_durations": unique_d, "mean_sizes": mean_s}

    log_d = np.log(unique_d[valid].astype(float))
    log_s = np.log(mean_s[valid])

    slope, intercept, r_value, _, _ = stats.linregress(log_d, log_s)

    return {
        "gamma": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_value ** 2),
        "unique_durations": unique_d[valid],
        "mean_sizes": mean_s[valid],
    }


# =========================================================================
# Crackling noise exponent relation
# =========================================================================

def compute_exponent_relation(
    tau: float,
    alpha: float,
    gamma_observed: float,
    tolerance: float = 0.10,
) -> Dict:
    """
    Test the crackling noise relation γ = (α-1)/(τ-1).

    At criticality, the predicted γ from exponents should match the
    observed γ from size-duration regression. The DCC (Deviation from
    Criticality Coefficient) quantifies the discrepancy.

    Parameters
    ----------
    tau : float — size exponent
    alpha : float — duration exponent
    gamma_observed : float — from fit_size_duration_scaling
    tolerance : float — acceptable relative deviation (10% standard)

    Returns
    -------
    dict with:
        'predicted_gamma': from exponent relation
        'observed_gamma': from scaling fit
        'absolute_deviation': |γ_pred - γ_obs|
        'relative_deviation': |γ_pred - γ_obs| / γ_pred
        'is_consistent': bool
        'dcc': deviation from criticality coefficient
    """
    if np.isnan(tau) or np.isnan(alpha) or np.isnan(gamma_observed):
        return {"predicted_gamma": np.nan, "observed_gamma": gamma_observed,
                "absolute_deviation": np.nan, "relative_deviation": np.nan,
                "is_consistent": False, "dcc": np.nan}

    if (tau - 1) == 0:
        return {"predicted_gamma": np.nan, "observed_gamma": gamma_observed,
                "absolute_deviation": np.nan, "relative_deviation": np.nan,
                "is_consistent": False, "dcc": np.nan}

    gamma_pred = (alpha - 1) / (tau - 1)

    abs_dev = abs(gamma_pred - gamma_observed)
    rel_dev = abs_dev / abs(gamma_pred) if gamma_pred != 0 else np.inf
    is_consistent = rel_dev <= tolerance

    return {
        "predicted_gamma": float(gamma_pred),
        "observed_gamma": float(gamma_observed),
        "absolute_deviation": float(abs_dev),
        "relative_deviation": float(rel_dev),
        "is_consistent": bool(is_consistent),
        "dcc": float(abs_dev),
    }


# =========================================================================
# DCC (κ) — Deviation from Criticality Coefficient
# =========================================================================

def compute_dcc(catalog: AvalancheCatalog) -> float:
    """
    Deviation from Criticality Coefficient.

    κ = ⟨S²⟩ / (2⟨S⟩²) for a branching process.
    κ = 1 at criticality. κ > 1: supercritical. κ < 1: subcritical.

    Note: Srinivasan et al. (2024) found DCC "highly variable and unreliable"
    under subsampling. Use branching ratio as primary metric.
    """
    if catalog.n_avalanches == 0:
        return np.nan
    sizes = catalog.sizes.astype(float)
    mean_s = np.mean(sizes)
    mean_s2 = np.mean(sizes ** 2)
    if mean_s == 0:
        return np.nan
    return float(mean_s2 / (2 * mean_s ** 2))


# =========================================================================
# Functional E/I ratio (Bruining et al. 2020)
# =========================================================================

def compute_functional_ei_ratio(
    catalog: AvalancheCatalog,
    fit_size: Optional[PowerLawFit] = None,
) -> Dict:
    """
    Functional E/I ratio proxy based on avalanche statistics.

    Estimates the excitation/inhibition balance from deviations from
    critical exponents. Supercritical → E > I, subcritical → I > E.

    Uses: τ deviation from 3/2 and σ deviation from 1.

    Returns
    -------
    dict with 'ei_proxy', 'regime', 'tau_deviation', 'sigma_deviation'
    """
    branching = compute_branching_ratio(catalog)
    sigma = branching["sigma"]

    if fit_size is None:
        fit_size = fit_powerlaw_discrete(catalog.sizes)

    tau = fit_size.exponent

    tau_dev = tau - 1.5 if not np.isnan(tau) else np.nan
    sigma_dev = sigma - 1.0 if not np.isnan(sigma) else np.nan

    # Positive = excitation-dominant, negative = inhibition-dominant
    if not np.isnan(sigma_dev):
        ei_proxy = -sigma_dev  # σ > 1 → supercritical → E > I → positive
        if sigma > 1.05:
            regime = "excitation-dominant (supercritical)"
        elif sigma < 0.95:
            regime = "inhibition-dominant (subcritical)"
        else:
            regime = "balanced (near-critical)"
    else:
        ei_proxy = np.nan
        regime = "undetermined"

    return {
        "ei_proxy": float(ei_proxy) if not np.isnan(ei_proxy) else np.nan,
        "regime": regime,
        "tau_deviation": float(tau_dev) if not np.isnan(tau_dev) else np.nan,
        "sigma_deviation": float(sigma_dev) if not np.isnan(sigma_dev) else np.nan,
    }


# =========================================================================
# Full criticality analysis pipeline
# =========================================================================

def analyze_criticality(
    catalog: AvalancheCatalog,
    timeseries: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Dict:
    """
    Run the complete criticality analysis battery on an avalanche catalog.

    Parameters
    ----------
    catalog : AvalancheCatalog
    timeseries : (N, T) array, optional
        If provided, computes MR branching estimator.
    verbose : bool

    Returns
    -------
    results : dict with all criticality metrics.
    """
    results = {}

    if catalog.n_avalanches < 10:
        if verbose:
            print("  ⚠ Too few avalanches for reliable analysis")
        return {"error": "insufficient_avalanches", "n": catalog.n_avalanches}

    if verbose:
        print(f"\n  Criticality Analysis ({catalog.n_avalanches} avalanches)")
        print(f"  {'=' * 55}")

    # 1. Power-law fits
    if verbose:
        print("\n  [1] Power-law fitting (discrete MLE + Hurwitz zeta)...")

    fit_size = fit_powerlaw_discrete(catalog.sizes)
    fit_duration = fit_powerlaw_discrete(catalog.durations)

    results["tau"] = fit_size
    results["alpha"] = fit_duration

    if verbose:
        print(f"      τ (size)     = {fit_size.exponent:.3f} "
              f"(x_min={fit_size.x_min}, n_tail={fit_size.n_tail}, "
              f"KS={fit_size.ks_statistic:.3f})")
        print(f"      α (duration) = {fit_duration.exponent:.3f} "
              f"(x_min={fit_duration.x_min}, n_tail={fit_duration.n_tail}, "
              f"KS={fit_duration.ks_statistic:.3f})")
        # Distribution comparisons
        for name, comp in fit_size.comparisons.items():
            r, p = comp.get("R", 0), comp.get("p", 1)
            pref = "PL" if r > 0 else name
            sig = "*" if p < 0.05 else ""
            print(f"      vs {name:15s}: R={r:+.2f}, p={p:.3f} → {pref}{sig}")

    # 2. Size-duration scaling
    if verbose:
        print("\n  [2] Size-duration scaling ⟨S⟩ ~ D^γ...")

    scaling = fit_size_duration_scaling(catalog.sizes, catalog.durations)
    results["scaling"] = scaling

    if verbose:
        print(f"      γ = 1/σνz    = {scaling['gamma']:.3f} (R²={scaling['r_squared']:.3f})")

    # 3. Exponent relation
    if verbose:
        print("\n  [3] Crackling noise relation γ = (α-1)/(τ-1)...")

    exp_rel = compute_exponent_relation(
        fit_size.exponent, fit_duration.exponent, scaling["gamma"]
    )
    results["exponent_relation"] = exp_rel

    if verbose:
        print(f"      γ_predicted  = {exp_rel['predicted_gamma']:.3f}")
        print(f"      γ_observed   = {exp_rel['observed_gamma']:.3f}")
        print(f"      Deviation    = {exp_rel['relative_deviation'] * 100:.1f}%")
        status = "✓ CONSISTENT" if exp_rel["is_consistent"] else "✗ inconsistent"
        print(f"      Status: {status}")

    # 4. Branching ratio (conventional)
    if verbose:
        print("\n  [4] Branching ratio (conventional)...")

    branching = compute_branching_ratio(catalog)
    results["branching_conventional"] = branching

    if verbose:
        print(f"      σ = {branching['sigma']:.4f} ± {branching['sigma_std']:.4f}")
        regime = _classify_regime(branching["sigma"])
        print(f"      Regime: {regime}")

    # 5. MR branching estimator (if timeseries provided)
    if timeseries is not None:
        if verbose:
            print("\n  [5] MR branching estimator (subsampling-robust)...")
        mr = compute_branching_ratio_mr(timeseries)
        results["branching_mr"] = mr
        if verbose:
            print(f"      m̂ = {mr['m_hat']:.4f} "
                  f"(95% CI: [{mr['m_ci'][0]:.4f}, {mr['m_ci'][1]:.4f}])")
            print(f"      R² = {mr['r_squared']:.3f}")
            regime = _classify_regime(mr["m_hat"])
            print(f"      Regime: {regime}")
    else:
        if verbose:
            print("\n  [5] MR estimator: skipped (no timeseries provided)")

    # 6. DCC
    kappa = compute_dcc(catalog)
    results["kappa"] = kappa
    if verbose:
        print(f"\n  [6] DCC (κ) = {kappa:.4f}")

    # 7. Functional E/I ratio
    ei = compute_functional_ei_ratio(catalog, fit_size)
    results["ei_ratio"] = ei
    if verbose:
        print(f"\n  [7] Functional E/I: {ei['regime']}")

    # Summary
    if verbose:
        print(f"\n  {'=' * 55}")
        print(f"  Summary:")
        print(f"    τ={fit_size.exponent:.2f}, α={fit_duration.exponent:.2f}, "
              f"γ={scaling['gamma']:.2f}")
        sigma_val = branching["sigma"]
        print(f"    σ_conv={sigma_val:.3f}, κ={kappa:.3f}")
        if "branching_mr" in results:
            print(f"    m̂_MR={results['branching_mr']['m_hat']:.3f}")

    return results


def _classify_regime(sigma: float) -> str:
    """Classify dynamical regime from branching parameter."""
    if np.isnan(sigma):
        return "undetermined"
    if sigma < 0.90:
        return "subcritical"
    elif sigma < 0.98:
        return "slightly subcritical (expected for healthy brain)"
    elif sigma <= 1.02:
        return "near-critical"
    elif sigma <= 1.10:
        return "slightly supercritical"
    else:
        return "supercritical"
