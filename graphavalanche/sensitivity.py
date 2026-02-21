"""
Threshold Sensitivity Analysis.

Sensitivity analysis is non-negotiable (Tagliazucchi et al. 2012).
This module sweeps over threshold values and optionally event types,
computing all criticality metrics at each threshold to reveal the
full parameter landscape.

Best practice: select the threshold that yields σ ≈ 1 as the
principled data-driven criterion.

References:
    Tagliazucchi et al. (2012) Front Physiol 3:15
    Zhigalov et al. (2015) J Neurosci — 3 regimes at different thresholds
    Xu, Feng & Yu (2022) Hum Brain Mapp 43:2534-2553
"""

import numpy as np
from typing import Optional, Dict, List, Union
from scipy import sparse

from .detection import detect_avalanches, AvalancheCatalog
from .powerlaw import fit_powerlaw_discrete
from .criticality import (
    compute_branching_ratio,
    fit_size_duration_scaling,
    compute_dcc,
)


def threshold_sensitivity_analysis(
    timeseries: np.ndarray,
    spatial_adjacency: Union[np.ndarray, sparse.csr_matrix],
    thresholds: Optional[np.ndarray] = None,
    event_types: Optional[List[str]] = None,
    temporal_radius: int = 1,
    verbose: bool = True,
) -> Dict:
    """
    Sweep over thresholds and event types, computing criticality metrics.

    Parameters
    ----------
    timeseries : (N, T) array
    spatial_adjacency : (N, N) adjacency matrix
    thresholds : array of threshold values
        Default: np.arange(0.5, 4.1, 0.25) for z-score thresholds.
    event_types : list of str
        Default: ['above_threshold', 'threshold_crossing', 'local_peak']
    temporal_radius : int
    verbose : bool

    Returns
    -------
    results : dict with keys per event_type, each containing:
        'thresholds': array
        'n_avalanches': array
        'tau': array of size exponents
        'alpha': array of duration exponents
        'gamma': array of size-duration scaling exponents
        'sigma': array of branching ratios
        'kappa': array of DCC values
        'ks_size': array of KS statistics for size fits
        'ks_duration': array of KS statistics for duration fits
        'frac_active': array of fraction of active events
        'optimal_threshold': threshold where σ is closest to 1
    """
    if thresholds is None:
        thresholds = np.arange(0.5, 4.1, 0.25)

    if event_types is None:
        event_types = ["above_threshold"]

    results = {}

    for etype in event_types:
        if verbose:
            print(f"\n  Sensitivity analysis: {etype}")
            print(f"  {'=' * 50}")

        n_thresh = len(thresholds)
        metrics = {
            "thresholds": thresholds,
            "n_avalanches": np.zeros(n_thresh, dtype=int),
            "tau": np.full(n_thresh, np.nan),
            "alpha": np.full(n_thresh, np.nan),
            "gamma": np.full(n_thresh, np.nan),
            "sigma": np.full(n_thresh, np.nan),
            "kappa": np.full(n_thresh, np.nan),
            "ks_size": np.full(n_thresh, np.nan),
            "ks_duration": np.full(n_thresh, np.nan),
            "frac_active": np.full(n_thresh, np.nan),
        }

        for i, thresh in enumerate(thresholds):
            try:
                catalog = detect_avalanches(
                    timeseries, spatial_adjacency,
                    threshold_method="zscore",
                    threshold_value=float(thresh),
                    event_type=etype,
                    temporal_radius=temporal_radius,
                    verbose=False,
                )

                metrics["n_avalanches"][i] = catalog.n_avalanches

                # Fraction active
                N, T = timeseries.shape
                ts_z = (timeseries - timeseries.mean(axis=1, keepdims=True)) / (
                    timeseries.std(axis=1, keepdims=True) + 1e-10
                )
                frac = np.mean(ts_z > thresh)
                metrics["frac_active"][i] = frac

                if catalog.n_avalanches < 10:
                    continue

                # Power-law fits
                fit_s = fit_powerlaw_discrete(catalog.sizes)
                fit_d = fit_powerlaw_discrete(catalog.durations)
                metrics["tau"][i] = fit_s.exponent
                metrics["alpha"][i] = fit_d.exponent
                metrics["ks_size"][i] = fit_s.ks_statistic
                metrics["ks_duration"][i] = fit_d.ks_statistic

                # Scaling
                scaling = fit_size_duration_scaling(catalog.sizes, catalog.durations)
                metrics["gamma"][i] = scaling["gamma"]

                # Branching ratio
                branching = compute_branching_ratio(catalog)
                metrics["sigma"][i] = branching["sigma"]

                # DCC
                metrics["kappa"][i] = compute_dcc(catalog)

            except Exception as e:
                if verbose:
                    print(f"    Threshold {thresh:.2f}: error — {e}")
                continue

            if verbose:
                print(f"    z={thresh:.2f}: n={catalog.n_avalanches:4d}, "
                      f"τ={metrics['tau'][i]:.2f}, σ={metrics['sigma'][i]:.3f}, "
                      f"active={frac * 100:.1f}%")

        # Find optimal threshold (σ closest to 1)
        valid_sigma = ~np.isnan(metrics["sigma"])
        if np.any(valid_sigma):
            sigma_dist = np.abs(metrics["sigma"][valid_sigma] - 1.0)
            opt_idx = np.where(valid_sigma)[0][np.argmin(sigma_dist)]
            metrics["optimal_threshold"] = float(thresholds[opt_idx])
        else:
            metrics["optimal_threshold"] = np.nan

        if verbose:
            print(f"\n  Optimal threshold (σ≈1): z = {metrics['optimal_threshold']:.2f}")

        results[etype] = metrics

    return results
