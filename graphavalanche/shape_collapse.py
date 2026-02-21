"""
Avalanche Shape Collapse Analysis.

At criticality, mean avalanche temporal profiles of duration T collapse
onto a universal scaling function when rescaled:

    s(t, T) / T^{γ-1} = F(t/T)

The collapse quality provides the most stringent test of criticality.
Three independent estimates of γ should agree:
    γ_pred  = (α-1)/(τ-1)  — from exponent relation
    γ_fit   = slope of log⟨S⟩ vs log T  — from size-duration scaling
    γ_collapse = argmin collapse error — from shape optimization

For the mean-field universality class, F(x) is an inverted parabola.
Fontenele et al. (2019) found experimental γ ≈ 1.28, suggesting non-mean-field.

References:
    Friedman et al. (2012) Phys Rev Lett 108:208102
    Marshall et al. (2016) Front Physiol 7:250
    Fontenele et al. (2019) Phys Rev Lett 122:208101
"""

import numpy as np
from scipy import optimize
from typing import Optional, Dict, List

from .detection import AvalancheCatalog


def compute_shape_collapse(
    catalog: AvalancheCatalog,
    gamma: float,
    duration_bins: Optional[List[int]] = None,
    n_time_bins: int = 50,
    min_avalanches_per_duration: int = 3,
) -> Dict:
    """
    Compute shape collapse for a given γ value.

    Parameters
    ----------
    catalog : AvalancheCatalog
    gamma : float
        Size-duration scaling exponent (1/σνz).
    duration_bins : list of int, optional
        Which durations to include. Auto-selected if None.
    n_time_bins : int
        Number of bins for rescaled time axis [0, 1].
    min_avalanches_per_duration : int
        Minimum count per duration bin.

    Returns
    -------
    dict with:
        'rescaled_time': (n_time_bins,) normalized time axis
        'profiles': {duration: rescaled_mean_profile}
        'raw_profiles': {duration: list of individual profiles}
        'collapse_quality': float (lower = better collapse)
        'gamma_used': float
    """
    if np.isnan(gamma) or catalog.n_avalanches == 0:
        return {
            "rescaled_time": np.linspace(0, 1, n_time_bins),
            "profiles": {},
            "raw_profiles": {},
            "collapse_quality": np.nan,
            "gamma_used": gamma,
        }

    # Select durations with enough avalanches
    unique_d, counts = np.unique(catalog.durations, return_counts=True)

    if duration_bins is None:
        valid = counts >= min_avalanches_per_duration
        valid_d = unique_d[valid]
        # Keep durations ≥ 2 (single-step avalanches have no shape)
        valid_d = valid_d[valid_d >= 2]
        if len(valid_d) > 10:
            idx = np.linspace(0, len(valid_d) - 1, 10).astype(int)
            valid_d = valid_d[idx]
        duration_bins = valid_d.tolist()

    rescaled_time = np.linspace(0, 1, n_time_bins)
    profiles = {}
    raw_profiles = {}

    for D in duration_bins:
        D = int(D)
        avs_at_D = [a for a in catalog.avalanches if a.duration == D]
        if len(avs_at_D) < min_avalanches_per_duration:
            continue

        # Collect and interpolate temporal profiles
        interp_profiles = []
        for av in avs_at_D:
            tp = av.temporal_profile.astype(float)
            t_orig = np.linspace(0, 1, len(tp))
            interp = np.interp(rescaled_time, t_orig, tp)
            interp_profiles.append(interp)

        raw_profiles[D] = interp_profiles
        mean_profile = np.mean(interp_profiles, axis=0)

        # Rescale: s(t,T) / T^{γ-1}
        rescaled = mean_profile / (D ** (gamma - 1))
        profiles[D] = rescaled

    # Collapse quality
    collapse_quality = _compute_collapse_error(profiles, rescaled_time)

    return {
        "rescaled_time": rescaled_time,
        "profiles": profiles,
        "raw_profiles": raw_profiles,
        "collapse_quality": collapse_quality,
        "gamma_used": gamma,
    }


def _compute_collapse_error(profiles: Dict, rescaled_time: np.ndarray) -> float:
    """
    Compute collapse quality as mean normalized variance across durations.

    Lower = better collapse. Uses area-normalized profiles to handle
    differences in absolute scale.
    """
    if len(profiles) < 2:
        return np.nan

    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

    all_p = np.array(list(profiles.values()))
    # Normalize each profile to unit area
    areas = _trapz(all_p, rescaled_time, axis=1)
    areas[areas == 0] = 1
    normed = all_p / areas[:, np.newaxis]

    # Mean variance across time points
    return float(np.mean(np.var(normed, axis=0)))


def optimize_gamma_collapse(
    catalog: AvalancheCatalog,
    gamma_range: tuple = (0.5, 4.0),
    n_points: int = 50,
    n_time_bins: int = 50,
    min_avalanches_per_duration: int = 3,
) -> Dict:
    """
    Find the γ that produces optimal shape collapse.

    Sweeps over γ values and finds the minimum collapse error.
    This provides γ_collapse — the third independent γ estimate.

    Parameters
    ----------
    catalog : AvalancheCatalog
    gamma_range : (lo, hi) range to search.
    n_points : int
        Number of γ values for initial grid search.
    n_time_bins : int
    min_avalanches_per_duration : int

    Returns
    -------
    dict with:
        'gamma_optimal': best γ for shape collapse
        'collapse_error_optimal': corresponding error
        'gamma_values': array of tested γ values
        'collapse_errors': array of collapse errors
        'best_collapse': full collapse result at optimal γ
    """
    gamma_values = np.linspace(gamma_range[0], gamma_range[1], n_points)
    errors = np.full(n_points, np.nan)

    # Pre-select valid durations once
    unique_d, counts = np.unique(catalog.durations, return_counts=True)
    valid_d = unique_d[(counts >= min_avalanches_per_duration) & (unique_d >= 2)]
    if len(valid_d) > 10:
        idx = np.linspace(0, len(valid_d) - 1, 10).astype(int)
        valid_d = valid_d[idx]

    if len(valid_d) < 2:
        return {
            "gamma_optimal": np.nan,
            "collapse_error_optimal": np.nan,
            "gamma_values": gamma_values,
            "collapse_errors": errors,
            "best_collapse": None,
        }

    for i, g in enumerate(gamma_values):
        result = compute_shape_collapse(
            catalog, g, duration_bins=valid_d.tolist(),
            n_time_bins=n_time_bins,
            min_avalanches_per_duration=min_avalanches_per_duration,
        )
        errors[i] = result["collapse_quality"]

    # Find minimum
    valid_errors = ~np.isnan(errors)
    if not np.any(valid_errors):
        return {
            "gamma_optimal": np.nan,
            "collapse_error_optimal": np.nan,
            "gamma_values": gamma_values,
            "collapse_errors": errors,
            "best_collapse": None,
        }

    best_idx = np.nanargmin(errors)
    gamma_opt = gamma_values[best_idx]

    # Refine with scipy.optimize
    try:
        def obj(g):
            r = compute_shape_collapse(
                catalog, float(g), duration_bins=valid_d.tolist(),
                n_time_bins=n_time_bins,
                min_avalanches_per_duration=min_avalanches_per_duration,
            )
            return r["collapse_quality"] if not np.isnan(r["collapse_quality"]) else 1e6

        refined = optimize.minimize_scalar(
            obj, bounds=(max(gamma_opt - 0.3, 0.1), gamma_opt + 0.3),
            method="bounded"
        )
        if refined.success:
            gamma_opt = refined.x
    except Exception:
        pass

    best_collapse = compute_shape_collapse(
        catalog, gamma_opt, duration_bins=valid_d.tolist(),
        n_time_bins=n_time_bins,
        min_avalanches_per_duration=min_avalanches_per_duration,
    )

    return {
        "gamma_optimal": float(gamma_opt),
        "collapse_error_optimal": float(best_collapse["collapse_quality"]),
        "gamma_values": gamma_values,
        "collapse_errors": errors,
        "best_collapse": best_collapse,
    }
