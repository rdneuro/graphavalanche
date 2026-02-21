"""
Surrogate Data Generation for Criticality Validation.

Four surrogate types, each targeting a distinct null hypothesis:

1. Phase-shuffled (Prichard & Theiler 1994):
   Independent random phases per ROI. Preserves power spectrum, destroys
   cross-correlations. H₀: avalanches from linear autocorrelation.

2. Multivariate phase surrogates (Prichard & Theiler 1994):
   Shared random phase across ROIs. Preserves cross-spectra.
   H₀: nonlinear structure beyond linear multivariate dynamics.

3. IAAFT (Schreiber & Schmitz 1996, 2000):
   Iterative Amplitude-Adjusted Fourier Transform. Preserves power
   spectrum AND amplitude distribution.
   H₀: data from linear Gaussian process with static nonlinearity.

4. Circular time-shift (per ROI):
   Random circular shift per channel. Preserves within-ROI temporal
   structure, disrupts inter-regional synchrony.
   H₀: no temporal coordination between regions.

Critical note: Touboul & Destexhe (2010) showed thresholding stochastic
processes can produce apparent power-laws without criticality. Surrogates
that preserve the power spectrum but destroy spatial structure should
eliminate critical signatures if they are genuine.

Minimum surrogates: ≥1,000 for α=0.05, ≥5,000 for α=0.01.
Nichols & Holmes (2002) recommended 10,000 for fMRI.

References:
    Prichard & Theiler (1994) Phys Rev Lett 73:951-954
    Schreiber & Schmitz (1996) Phys Rev Lett 77:635-638
    Schreiber & Schmitz (2000) Physica D 142:346-382
    Touboul & Destexhe (2010) PLoS ONE 5:e8982
    Nichols & Holmes (2002) Hum Brain Mapp 15:1-25
"""

import numpy as np
from typing import Optional, Dict, List, Callable
import warnings


# =========================================================================
# 1. Phase-shuffled surrogates (independent phases per ROI)
# =========================================================================

def generate_phase_surrogates(
    timeseries: np.ndarray,
    n_surrogates: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate phase-shuffled surrogate time series.

    Each ROI gets independently randomized Fourier phases while
    preserving the power spectrum. Destroys all cross-correlations
    and temporal phase relationships.

    Parameters
    ----------
    timeseries : (N, T) array
    n_surrogates : int
    seed : int

    Returns
    -------
    surrogates : (n_surrogates, N, T) array
    """
    rng = np.random.default_rng(seed)
    N, T = timeseries.shape
    surrogates = np.zeros((n_surrogates, N, T))

    for s in range(n_surrogates):
        for i in range(N):
            fft_vals = np.fft.rfft(timeseries[i])
            amplitudes = np.abs(fft_vals)
            random_phases = rng.uniform(0, 2 * np.pi, size=len(fft_vals))
            # Preserve DC component and Nyquist (if T is even)
            random_phases[0] = 0
            if T % 2 == 0:
                random_phases[-1] = 0
            fft_surrogate = amplitudes * np.exp(1j * random_phases)
            surrogates[s, i] = np.fft.irfft(fft_surrogate, n=T)

    return surrogates


# =========================================================================
# 2. Multivariate phase surrogates (shared phases)
# =========================================================================

def generate_multivariate_phase_surrogates(
    timeseries: np.ndarray,
    n_surrogates: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate multivariate phase surrogates (shared phases across ROIs).

    Uses the SAME random phase rotation for all ROIs, preserving the
    cross-spectral structure. Tests specifically for nonlinear structure
    beyond linear multivariate dynamics.

    Parameters
    ----------
    timeseries : (N, T) array
    n_surrogates : int
    seed : int

    Returns
    -------
    surrogates : (n_surrogates, N, T) array
    """
    rng = np.random.default_rng(seed)
    N, T = timeseries.shape
    surrogates = np.zeros((n_surrogates, N, T))

    for s in range(n_surrogates):
        # One set of random phases shared across all ROIs
        n_freq = T // 2 + 1
        shared_phases = rng.uniform(0, 2 * np.pi, size=n_freq)
        shared_phases[0] = 0
        if T % 2 == 0:
            shared_phases[-1] = 0

        for i in range(N):
            fft_vals = np.fft.rfft(timeseries[i])
            amplitudes = np.abs(fft_vals)
            original_phases = np.angle(fft_vals)
            new_phases = original_phases + shared_phases
            fft_surrogate = amplitudes * np.exp(1j * new_phases)
            surrogates[s, i] = np.fft.irfft(fft_surrogate, n=T)

    return surrogates


# =========================================================================
# 3. IAAFT surrogates (Schreiber & Schmitz 1996/2000)
# =========================================================================

def generate_iaaft_surrogates(
    timeseries: np.ndarray,
    n_surrogates: int = 1000,
    max_iterations: int = 500,
    convergence_threshold: float = 1e-4,
    seed: int = 42,
) -> np.ndarray:
    """
    Iterative Amplitude-Adjusted Fourier Transform surrogates.

    Preserves both the power spectrum AND amplitude distribution of
    each ROI. Tests H₀: data arose from a linear Gaussian process
    observed through a static nonlinearity.

    The algorithm iterates between:
    (a) Spectral adjustment: impose correct power spectrum
    (b) Amplitude adjustment: impose correct amplitude distribution

    until convergence (spectral difference < threshold).

    Parameters
    ----------
    timeseries : (N, T) array
    n_surrogates : int
    max_iterations : int
        Maximum iterations per surrogate (100-1000).
    convergence_threshold : float
        Spectral difference threshold (10⁻³ to 10⁻⁵).
    seed : int

    Returns
    -------
    surrogates : (n_surrogates, N, T) array
    """
    rng = np.random.default_rng(seed)
    N, T = timeseries.shape
    surrogates = np.zeros((n_surrogates, N, T))

    for s in range(n_surrogates):
        for i in range(N):
            surrogates[s, i] = _iaaft_single(
                timeseries[i], max_iterations, convergence_threshold, rng
            )

    return surrogates


def _iaaft_single(
    signal: np.ndarray,
    max_iterations: int,
    threshold: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """IAAFT for a single time series."""
    T = len(signal)
    sorted_signal = np.sort(signal)
    original_fft = np.fft.rfft(signal)
    original_amplitudes = np.abs(original_fft)

    # Initialize with random shuffle
    current = rng.permutation(signal).copy()

    for iteration in range(max_iterations):
        # Step 1: Spectral adjustment — impose correct power spectrum
        current_fft = np.fft.rfft(current)
        current_phases = np.angle(current_fft)
        adjusted_fft = original_amplitudes * np.exp(1j * current_phases)
        spectral_adjusted = np.fft.irfft(adjusted_fft, n=T)

        # Step 2: Amplitude adjustment — impose correct distribution
        rank = np.argsort(np.argsort(spectral_adjusted))
        amplitude_adjusted = sorted_signal[rank]

        # Check convergence
        diff = np.mean(np.abs(np.fft.rfft(amplitude_adjusted) - original_fft) ** 2)
        diff /= np.mean(original_amplitudes ** 2) + 1e-12

        current = amplitude_adjusted

        if diff < threshold:
            break

    return current


# =========================================================================
# 4. Circular time-shift surrogates
# =========================================================================

def generate_circular_shift_surrogates(
    timeseries: np.ndarray,
    n_surrogates: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """
    Circular time-shift surrogates (random shift per ROI).

    Each ROI is circularly shifted by a random offset, preserving all
    within-ROI temporal properties while disrupting inter-regional
    temporal synchrony.

    Tests H₀: no temporal coordination between regions.

    Parameters
    ----------
    timeseries : (N, T) array
    n_surrogates : int
    seed : int

    Returns
    -------
    surrogates : (n_surrogates, N, T) array
    """
    rng = np.random.default_rng(seed)
    N, T = timeseries.shape
    surrogates = np.zeros((n_surrogates, N, T))

    for s in range(n_surrogates):
        shifts = rng.integers(1, T, size=N)
        for i in range(N):
            surrogates[s, i] = np.roll(timeseries[i], shifts[i])

    return surrogates


# =========================================================================
# Integrated surrogate criticality test
# =========================================================================

def surrogate_criticality_test(
    timeseries: np.ndarray,
    spatial_adjacency,
    detect_func: Callable,
    analyze_func: Callable,
    surrogate_types: List[str] = None,
    n_surrogates: int = 1000,
    seed: int = 42,
    verbose: bool = True,
    **detect_kwargs,
) -> Dict:
    """
    Full surrogate-based criticality validation.

    For each surrogate type, generates surrogate data, detects avalanches,
    computes criticality metrics, and compares with empirical values.

    Parameters
    ----------
    timeseries : (N, T) array
    spatial_adjacency : adjacency matrix
    detect_func : callable
        Function to detect avalanches (e.g., detect_avalanches).
    analyze_func : callable
        Function to analyze criticality (e.g., analyze_criticality).
    surrogate_types : list of str
        Which surrogates to test. Default: all four.
    n_surrogates : int
    seed : int
    verbose : bool
    **detect_kwargs : passed to detect_func

    Returns
    -------
    results : dict
        For each surrogate type:
            'empirical': metric dict from real data
            'surrogate_distribution': array of metric values
            'p_value': fraction of surrogates with metric ≥ empirical
            'z_score': standardized difference
    """
    if surrogate_types is None:
        surrogate_types = ["phase_shuffled", "multivariate_phase",
                           "iaaft", "circular_shift"]

    generators = {
        "phase_shuffled": generate_phase_surrogates,
        "multivariate_phase": generate_multivariate_phase_surrogates,
        "iaaft": generate_iaaft_surrogates,
        "circular_shift": generate_circular_shift_surrogates,
    }

    # Empirical metrics
    if verbose:
        print("  Computing empirical criticality metrics...")
    detect_kwargs_quiet = {**detect_kwargs, "verbose": False}
    catalog_emp = detect_func(timeseries, spatial_adjacency, **detect_kwargs_quiet)
    metrics_emp = analyze_func(catalog_emp, verbose=False)

    results = {"empirical": metrics_emp}

    for stype in surrogate_types:
        if stype not in generators:
            warnings.warn(f"Unknown surrogate type: {stype}")
            continue

        if verbose:
            print(f"\n  Testing against {stype} surrogates ({n_surrogates})...")

        gen_func = generators[stype]
        surr_data = gen_func(timeseries, n_surrogates=n_surrogates, seed=seed)

        surr_metrics = {
            "tau": [], "alpha": [], "gamma": [],
            "sigma": [], "kappa": [], "n_avalanches": [],
        }

        for s in range(n_surrogates):
            try:
                cat_s = detect_func(surr_data[s], spatial_adjacency, **detect_kwargs_quiet)
                met_s = analyze_func(cat_s, verbose=False)

                if "error" in met_s:
                    continue

                surr_metrics["tau"].append(met_s["tau"].exponent)
                surr_metrics["alpha"].append(met_s["alpha"].exponent)
                surr_metrics["gamma"].append(met_s["scaling"]["gamma"])
                surr_metrics["sigma"].append(met_s["branching_conventional"]["sigma"])
                surr_metrics["kappa"].append(met_s["kappa"])
                surr_metrics["n_avalanches"].append(cat_s.n_avalanches)
            except Exception:
                continue

        # Convert to arrays and compute p-values
        surr_results = {}
        for metric_name in ["tau", "alpha", "gamma", "sigma", "kappa"]:
            surr_arr = np.array(surr_metrics[metric_name])
            surr_arr = surr_arr[~np.isnan(surr_arr)]

            # Get empirical value
            if "error" in metrics_emp:
                emp_val = np.nan
            elif metric_name == "tau":
                emp_val = metrics_emp["tau"].exponent
            elif metric_name == "alpha":
                emp_val = metrics_emp["alpha"].exponent
            elif metric_name == "gamma":
                emp_val = metrics_emp["scaling"]["gamma"]
            elif metric_name == "sigma":
                emp_val = metrics_emp["branching_conventional"]["sigma"]
            elif metric_name == "kappa":
                emp_val = metrics_emp["kappa"]

            if len(surr_arr) > 0 and not np.isnan(emp_val):
                p_val = np.mean(surr_arr >= emp_val)
                z_score = (emp_val - np.mean(surr_arr)) / (np.std(surr_arr) + 1e-10)
            else:
                p_val = np.nan
                z_score = np.nan

            surr_results[metric_name] = {
                "empirical": float(emp_val) if not np.isnan(emp_val) else np.nan,
                "surrogate_mean": float(np.mean(surr_arr)) if len(surr_arr) > 0 else np.nan,
                "surrogate_std": float(np.std(surr_arr)) if len(surr_arr) > 0 else np.nan,
                "p_value": float(p_val),
                "z_score": float(z_score),
                "n_valid": len(surr_arr),
            }

        surr_results["n_avalanches_surrogate"] = surr_metrics["n_avalanches"]

        results[stype] = surr_results

        if verbose:
            for mn, mr in surr_results.items():
                if isinstance(mr, dict) and "p_value" in mr:
                    sig = "***" if mr["p_value"] < 0.001 else "**" if mr["p_value"] < 0.01 else "*" if mr["p_value"] < 0.05 else ""
                    print(f"    {mn:8s}: emp={mr['empirical']:.3f}, "
                          f"surr={mr['surrogate_mean']:.3f}±{mr['surrogate_std']:.3f}, "
                          f"z={mr['z_score']:+.2f}, p={mr['p_value']:.4f}{sig}")

    return results
