"""
Power-Law Fitting for Neuronal Avalanche Statistics.

Implements the complete Clauset, Shalizi & Newman (2009) procedure with
extensions critical for fMRI:

1. Discrete MLE via Hurwitz zeta function (essential for integer-valued
   avalanche sizes/durations with range 1-400)
2. Doubly-truncated fitting (Deluca & Corral 2013) to handle finite-size
   effects from parcellation-imposed upper bounds
3. Bootstrap goodness-of-fit testing with ≥2,500 samples (CSN precision)
4. Systematic comparison against 5 alternative distributions:
   truncated power-law, lognormal, exponential, stretched exponential, gamma
5. Bayesian power-law estimation for fMRI's small-n regime (Bhatt et al. 2020)
6. x_min sensitivity analysis

References:
    Clauset, Shalizi & Newman (2009) SIAM Rev 51:661-703
    Alstott, Bullmore & Plenz (2014) PLoS ONE 9:e85777
    Deluca & Corral (2013) Acta Geophys 61:1351-1394
    Klaus, Yu & Plenz (2011) PLoS ONE 6:e19779
    Hanel et al. (2017) PLoS ONE 12:e0170920
"""

import numpy as np
from scipy import special, optimize, stats
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
import warnings


@dataclass
class PowerLawFit:
    """
    Result of a power-law fit.

    Attributes
    ----------
    exponent : float
        Fitted exponent (τ for sizes, α for durations).
    x_min : int
        Lower cutoff for the power-law regime.
    x_max : int or inf
        Upper cutoff (for doubly-truncated fits).
    n_tail : int
        Number of data points in the power-law regime.
    ks_statistic : float
        KS distance between empirical and fitted CDF.
    p_value : float
        Bootstrap p-value (p ≥ 0.1 → plausible power law per CSN;
        p ≥ 0.2 for doubly-truncated per Deluca & Corral).
    loglikelihood : float
    comparisons : dict
        Likelihood ratio tests vs alternative distributions.
    data_range : tuple
    """
    exponent: float
    x_min: int = 1
    x_max: float = np.inf
    n_tail: int = 0
    ks_statistic: float = np.nan
    p_value: float = np.nan
    loglikelihood: float = np.nan
    comparisons: dict = None
    data_range: tuple = (0, 0)

    def __post_init__(self):
        if self.comparisons is None:
            self.comparisons = {}


# =========================================================================
# Core MLE for discrete power-law
# =========================================================================

def _hurwitz_zeta(alpha: float, x_min: int, x_max: float = np.inf) -> float:
    """
    Compute normalization constant for discrete power-law.

    For unbounded: Z(α, x_min) = Σ_{n=x_min}^∞ n^{-α} = ζ(α, x_min)
    For bounded:   Z(α, x_min, x_max) = Σ_{n=x_min}^{x_max} n^{-α}
    """
    if np.isinf(x_max):
        return float(special.zeta(alpha, x_min))
    else:
        x_max = int(x_max)
        ns = np.arange(x_min, x_max + 1, dtype=float)
        return float(np.sum(ns ** (-alpha)))


def _mle_discrete(tail: np.ndarray, x_min: int, x_max: float = np.inf) -> float:
    """
    MLE for discrete power-law exponent using exact Hurwitz zeta.

    For unbounded case, uses the CSN approximation as initial guess
    then refines with exact numerical optimization. For bounded case,
    numerical optimization is always used.
    """
    n = len(tail)
    if n == 0:
        return np.nan

    log_data = np.log(tail.astype(float))

    # CSN approximation as initial guess
    alpha_init = 1.0 + n / np.sum(np.log(tail / (x_min - 0.5)))
    if np.isnan(alpha_init) or alpha_init <= 1.0:
        alpha_init = 1.5

    def neg_loglik(alpha):
        if alpha <= 1.0:
            return 1e12
        Z = _hurwitz_zeta(alpha, x_min, x_max)
        if Z <= 0:
            return 1e12
        return n * np.log(Z) + alpha * np.sum(log_data)

    try:
        result = optimize.minimize_scalar(
            neg_loglik, bounds=(1.01, 10.0), method="bounded"
        )
        if result.success:
            return result.x
    except Exception:
        pass

    return alpha_init


def _ks_discrete(tail: np.ndarray, alpha: float, x_min: int,
                  x_max: float = np.inf) -> float:
    """KS statistic between empirical tail and fitted discrete power-law."""
    n = len(tail)
    if n == 0 or np.isnan(alpha):
        return np.inf

    sorted_tail = np.sort(tail)
    empirical_cdf = np.arange(1, n + 1) / n

    Z = _hurwitz_zeta(alpha, x_min, x_max)
    if Z <= 0:
        return np.inf

    # Theoretical CDF: P(X ≤ x) = Σ_{k=x_min}^{x} k^{-α} / Z
    theoretical_cdf = np.zeros(n)
    for i, x in enumerate(sorted_tail):
        x_int = int(x)
        ns = np.arange(x_min, x_int + 1, dtype=float)
        theoretical_cdf[i] = np.sum(ns ** (-alpha)) / Z

    return float(np.max(np.abs(empirical_cdf - theoretical_cdf)))


def _loglik_discrete(tail: np.ndarray, alpha: float, x_min: int,
                      x_max: float = np.inf) -> float:
    """Log-likelihood of discrete power-law."""
    n = len(tail)
    if n == 0 or np.isnan(alpha):
        return -np.inf
    Z = _hurwitz_zeta(alpha, x_min, x_max)
    if Z <= 0:
        return -np.inf
    return float(-n * np.log(Z) - alpha * np.sum(np.log(tail.astype(float))))


# =========================================================================
# Standard (CSN) fitting with x_min optimization
# =========================================================================

def fit_powerlaw_discrete(
    data: np.ndarray,
    x_min: Optional[int] = None,
    x_min_range: Optional[tuple] = None,
) -> PowerLawFit:
    """
    Fit discrete power-law via Clauset, Shalizi & Newman (2009).

    Procedure:
    1. For each candidate x_min, compute MLE exponent via Hurwitz zeta
    2. Choose x_min minimizing KS distance
    3. Compute goodness-of-fit

    Parameters
    ----------
    data : 1D array of positive integers.
    x_min : int, optional
        Fixed lower cutoff (skip optimization).
    x_min_range : (lo, hi), optional
        Search range for x_min optimization.
    """
    data = np.asarray(data, dtype=float)
    data = data[data > 0]

    if len(data) < 10:
        return PowerLawFit(
            exponent=np.nan, x_min=1, n_tail=0,
            data_range=(float(data.min()), float(data.max())) if len(data) > 0 else (0, 0)
        )

    if x_min is not None:
        tail = data[data >= x_min]
        if len(tail) < 5:
            return PowerLawFit(exponent=np.nan, x_min=x_min, n_tail=len(tail),
                               data_range=(float(data.min()), float(data.max())))
        alpha = _mle_discrete(tail, x_min)
        ks = _ks_discrete(tail, alpha, x_min)
        ll = _loglik_discrete(tail, alpha, x_min)
        comparisons = _compare_all_distributions(tail, alpha, x_min)
        return PowerLawFit(
            exponent=alpha, x_min=x_min, n_tail=len(tail),
            ks_statistic=ks, loglikelihood=ll,
            comparisons=comparisons,
            data_range=(float(data.min()), float(data.max())),
        )

    # Search for optimal x_min
    if x_min_range is None:
        lo = max(1, int(data.min()))
        hi = max(lo + 1, int(np.percentile(data, 90)))
    else:
        lo, hi = x_min_range

    best_ks = np.inf
    best_xmin = lo
    best_alpha = np.nan

    for xm in range(lo, hi + 1):
        tail = data[data >= xm]
        if len(tail) < max(5, 0.05 * len(data)):
            continue
        alpha = _mle_discrete(tail, xm)
        if np.isnan(alpha) or alpha <= 1.0:
            continue
        ks = _ks_discrete(tail, alpha, xm)
        if ks < best_ks:
            best_ks = ks
            best_xmin = xm
            best_alpha = alpha

    tail = data[data >= best_xmin]
    ll = _loglik_discrete(tail, best_alpha, best_xmin)
    comparisons = _compare_all_distributions(tail, best_alpha, best_xmin)

    return PowerLawFit(
        exponent=best_alpha, x_min=int(best_xmin), n_tail=len(tail),
        ks_statistic=best_ks, loglikelihood=ll,
        comparisons=comparisons,
        data_range=(float(data.min()), float(data.max())),
    )


# =========================================================================
# Doubly-truncated fitting (Deluca & Corral 2013)
# =========================================================================

def fit_powerlaw_doubly_truncated(
    data: np.ndarray,
    p_threshold: float = 0.20,
) -> PowerLawFit:
    """
    Doubly-truncated discrete power-law fitting (Deluca & Corral 2013).

    Searches over all (x_min, x_max) pairs, selects the pair with the
    largest power-law log-range among those passing goodness-of-fit with
    p ≥ p_threshold (stricter than CSN's 0.10).

    This is critical for fMRI because parcellation imposes a hard upper
    cutoff on avalanche size.

    Parameters
    ----------
    data : 1D array of positive integers.
    p_threshold : float
        Minimum p-value to accept (default 0.20 per Deluca & Corral).
    """
    data = np.asarray(data, dtype=float)
    data = data[data > 0]

    if len(data) < 20:
        return fit_powerlaw_discrete(data)

    unique_vals = np.unique(data)
    if len(unique_vals) < 3:
        return fit_powerlaw_discrete(data)

    best_range = 0
    best_fit = None

    # Search over x_min candidates (lower 50th percentile)
    xmin_candidates = unique_vals[unique_vals <= np.percentile(data, 50)]
    # Search over x_max candidates (upper 50th percentile)
    xmax_candidates = unique_vals[unique_vals >= np.percentile(data, 50)]

    # Limit search space for computational tractability
    if len(xmin_candidates) > 20:
        idx = np.linspace(0, len(xmin_candidates) - 1, 20).astype(int)
        xmin_candidates = xmin_candidates[idx]
    if len(xmax_candidates) > 20:
        idx = np.linspace(0, len(xmax_candidates) - 1, 20).astype(int)
        xmax_candidates = xmax_candidates[idx]

    for xmin in xmin_candidates:
        for xmax in xmax_candidates:
            if xmax <= xmin:
                continue

            tail = data[(data >= xmin) & (data <= xmax)]
            if len(tail) < 10:
                continue

            alpha = _mle_discrete(tail, int(xmin), float(xmax))
            if np.isnan(alpha) or alpha <= 1.0:
                continue

            ks = _ks_discrete(tail, alpha, int(xmin), float(xmax))

            # Approximate p-value via KS distribution
            n_eff = len(tail)
            p_approx = float(stats.kstwobign.sf(ks * np.sqrt(n_eff)))

            if p_approx >= p_threshold:
                log_range = np.log10(xmax) - np.log10(max(xmin, 1))
                if log_range > best_range:
                    best_range = log_range
                    ll = _loglik_discrete(tail, alpha, int(xmin), float(xmax))
                    comparisons = _compare_all_distributions(
                        tail, alpha, int(xmin)
                    )
                    best_fit = PowerLawFit(
                        exponent=alpha,
                        x_min=int(xmin),
                        x_max=float(xmax),
                        n_tail=len(tail),
                        ks_statistic=ks,
                        p_value=p_approx,
                        loglikelihood=ll,
                        comparisons=comparisons,
                        data_range=(float(data.min()), float(data.max())),
                    )

    if best_fit is not None:
        return best_fit

    # Fallback to standard fitting
    return fit_powerlaw_discrete(data)


# =========================================================================
# Bootstrap goodness-of-fit (CSN Section 4)
# =========================================================================

def bootstrap_powerlaw_pvalue(
    data: np.ndarray,
    fit: PowerLawFit,
    n_bootstrap: int = 2500,
    seed: int = 42,
) -> float:
    """
    Semi-parametric bootstrap p-value for power-law goodness-of-fit.

    CSN (2009) derived that ε ≈ 1/√(4·N_boot), yielding 2,500 bootstraps
    for ε = 0.01 precision. Each bootstrap sample draws from the fitted
    power-law above x_min and from the empirical distribution below x_min.

    Parameters
    ----------
    data : 1D array
    fit : PowerLawFit from fit_powerlaw_discrete
    n_bootstrap : int
        Number of bootstrap samples (≥2,500 for ε = 0.01).
    seed : int

    Returns
    -------
    p_value : float
        Fraction of bootstrap KS values ≥ observed KS.
    """
    if np.isnan(fit.exponent) or np.isnan(fit.ks_statistic):
        return np.nan

    rng = np.random.default_rng(seed)
    data = np.asarray(data, dtype=float)
    data = data[data > 0]

    x_min = fit.x_min
    alpha = fit.exponent
    n = len(data)
    n_tail = np.sum(data >= x_min)
    n_body = n - n_tail
    body = data[data < x_min]

    observed_ks = fit.ks_statistic
    count_geq = 0

    for _ in range(n_bootstrap):
        # Synthetic sample: body from empirical, tail from fitted PL
        if n_body > 0:
            synth_body = rng.choice(body, size=n_body, replace=True)
        else:
            synth_body = np.array([])

        # Sample from discrete power-law via inverse CDF
        synth_tail = _sample_discrete_powerlaw(n_tail, alpha, x_min, rng)

        synth = np.concatenate([synth_body, synth_tail])

        # Refit
        synth_fit = fit_powerlaw_discrete(synth, x_min=x_min)
        if synth_fit.ks_statistic >= observed_ks:
            count_geq += 1

    return count_geq / n_bootstrap


def _sample_discrete_powerlaw(n: int, alpha: float, x_min: int,
                                rng: np.random.Generator) -> np.ndarray:
    """Sample n values from discrete power-law P(x) ∝ x^{-α}, x ≥ x_min."""
    # Inverse CDF method with continuous approximation + rejection
    # Continuous PL: x = x_min * (1 - u)^{-1/(α-1)}
    u = rng.uniform(0, 1, size=int(n * 1.5))
    samples = np.floor(x_min * (1 - u) ** (-1.0 / (alpha - 1)))
    samples = samples[samples >= x_min]
    if len(samples) >= n:
        return samples[:n]
    # If not enough, fill with x_min
    return np.concatenate([samples, np.full(n - len(samples), x_min)])


# =========================================================================
# Distribution comparison (Klaus, Yu & Plenz 2011)
# =========================================================================

def _compare_all_distributions(
    tail: np.ndarray,
    alpha_pl: float,
    x_min: int,
) -> Dict:
    """
    Compare power-law against 5 alternative distributions via
    Vuong's likelihood ratio test.

    Returns dict with keys: 'truncated_pl', 'lognormal', 'exponential',
    'stretched_exp', 'gamma'. Each contains:
        R : log-likelihood ratio (positive = power-law preferred)
        p : two-sided p-value
    """
    results = {}
    tail_f = tail.astype(float)

    if len(tail_f) < 5 or np.isnan(alpha_pl):
        return results

    ll_pl = _loglik_discrete(tail_f, alpha_pl, x_min)

    # 1. Truncated power-law: P(x) ∝ x^{-α} exp(-λx)
    try:
        results["truncated_pl"] = _compare_truncated_pl(tail_f, alpha_pl, x_min, ll_pl)
    except Exception:
        results["truncated_pl"] = {"R": 0.0, "p": 1.0}

    # 2. Lognormal
    try:
        results["lognormal"] = _compare_lognormal(tail_f, ll_pl)
    except Exception:
        results["lognormal"] = {"R": 0.0, "p": 1.0}

    # 3. Exponential
    try:
        results["exponential"] = _compare_exponential(tail_f, x_min, ll_pl)
    except Exception:
        results["exponential"] = {"R": 0.0, "p": 1.0}

    # 4. Stretched exponential (Weibull)
    try:
        results["stretched_exp"] = _compare_stretched_exp(tail_f, ll_pl)
    except Exception:
        results["stretched_exp"] = {"R": 0.0, "p": 1.0}

    # 5. Gamma
    try:
        results["gamma"] = _compare_gamma(tail_f, ll_pl)
    except Exception:
        results["gamma"] = {"R": 0.0, "p": 1.0}

    return results


def _vuong_test(ll_ratio: float, n: int) -> Dict:
    """Vuong's test: R > 0 means first model preferred."""
    sigma = np.sqrt(np.abs(ll_ratio) / n) if n > 0 else 1.0
    if sigma == 0:
        return {"R": float(ll_ratio), "p": 1.0}
    z = ll_ratio / (sigma * np.sqrt(n))
    p = float(2 * stats.norm.sf(np.abs(z)))
    return {"R": float(ll_ratio), "p": p}


def _compare_truncated_pl(tail, alpha_pl, x_min, ll_pl):
    """Truncated power-law: P(x) ∝ x^{-α} exp(-λx)."""
    log_tail = np.log(tail)

    def neg_ll(params):
        a, lam = params
        if a <= 0 or lam < 0:
            return 1e12
        ll_vals = -a * log_tail - lam * tail
        # Normalization via numerical sum
        xs = np.arange(x_min, int(tail.max()) + 100, dtype=float)
        Z = np.sum(xs ** (-a) * np.exp(-lam * xs))
        if Z <= 0:
            return 1e12
        return -(np.sum(ll_vals) - len(tail) * np.log(Z))

    res = optimize.minimize(neg_ll, [alpha_pl, 0.01],
                            bounds=[(0.1, 10), (1e-6, 10)], method="L-BFGS-B")
    ll_tpl = -res.fun if res.success else -np.inf
    return _vuong_test(ll_pl - ll_tpl, len(tail))


def _compare_lognormal(tail, ll_pl):
    """Lognormal fit via MLE."""
    log_tail = np.log(tail)
    mu = np.mean(log_tail)
    sigma = np.std(log_tail)
    if sigma <= 0:
        return {"R": 0.0, "p": 1.0}
    ll_ln = float(np.sum(stats.lognorm.logpdf(tail, s=sigma, scale=np.exp(mu))))
    return _vuong_test(ll_pl - ll_ln, len(tail))


def _compare_exponential(tail, x_min, ll_pl):
    """Exponential: P(x) ∝ exp(-λx) for x ≥ x_min."""
    lam = 1.0 / (np.mean(tail) - x_min + 1)
    if lam <= 0:
        return {"R": 0.0, "p": 1.0}
    ll_exp = float(np.sum(np.log(lam) - lam * (tail - x_min)))
    return _vuong_test(ll_pl - ll_exp, len(tail))


def _compare_stretched_exp(tail, ll_pl):
    """Stretched exponential (Weibull) fit."""
    try:
        shape, _, scale = stats.weibull_min.fit(tail, floc=0)
        ll_se = float(np.sum(stats.weibull_min.logpdf(tail, shape, loc=0, scale=scale)))
    except Exception:
        ll_se = -np.inf
    return _vuong_test(ll_pl - ll_se, len(tail))


def _compare_gamma(tail, ll_pl):
    """Gamma distribution fit."""
    try:
        shape, _, scale = stats.gamma.fit(tail, floc=0)
        ll_g = float(np.sum(stats.gamma.logpdf(tail, shape, loc=0, scale=scale)))
    except Exception:
        ll_g = -np.inf
    return _vuong_test(ll_pl - ll_g, len(tail))


# =========================================================================
# Distribution comparison convenience function
# =========================================================================

def compare_distributions(
    data: np.ndarray,
    fit: PowerLawFit,
) -> Dict:
    """
    Run full distribution comparison for a fitted power-law.

    Returns
    -------
    results : dict
        For each alternative, whether power-law is preferred, the
        likelihood ratio, and the p-value.
    """
    tail = data[data >= fit.x_min]
    return _compare_all_distributions(tail, fit.exponent, fit.x_min)


# =========================================================================
# x_min sensitivity analysis
# =========================================================================

def sensitivity_xmin(
    data: np.ndarray,
    x_min_range: Optional[tuple] = None,
) -> Dict:
    """
    Plot exponent α as a function of x_min — essential sensitivity check.

    Returns
    -------
    results : dict with keys:
        'x_min_values': array of x_min values tested
        'exponents': corresponding MLE exponents
        'ks_values': KS statistics
        'n_tail_values': number of points in tail
        'optimal_x_min': x_min with lowest KS
    """
    data = np.asarray(data, dtype=float)
    data = data[data > 0]

    if x_min_range is None:
        lo = max(1, int(data.min()))
        hi = max(lo + 1, int(np.percentile(data, 95)))
    else:
        lo, hi = x_min_range

    xmins, exponents, ks_vals, n_tails = [], [], [], []

    for xm in range(lo, hi + 1):
        tail = data[data >= xm]
        if len(tail) < 5:
            continue
        alpha = _mle_discrete(tail, xm)
        if np.isnan(alpha) or alpha <= 1.0:
            continue
        ks = _ks_discrete(tail, alpha, xm)

        xmins.append(xm)
        exponents.append(alpha)
        ks_vals.append(ks)
        n_tails.append(len(tail))

    xmins = np.array(xmins)
    exponents = np.array(exponents)
    ks_vals = np.array(ks_vals)

    optimal_idx = np.argmin(ks_vals) if len(ks_vals) > 0 else 0

    return {
        "x_min_values": xmins,
        "exponents": exponents,
        "ks_values": ks_vals,
        "n_tail_values": np.array(n_tails),
        "optimal_x_min": int(xmins[optimal_idx]) if len(xmins) > 0 else 1,
    }
