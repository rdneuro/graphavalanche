"""How the measures change with the threshold and the definition of event.

Nothing about avalanches in fMRI should be reported from a single threshold. The threshold where
sigma is closest to 1 is returned because it is often asked for, but a sigma of 1 obtained by
choosing the threshold that gives 1 is not evidence of anything.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np

from .criticality import analyze_criticality
from .detection import MergedAvalanchesWarning, detect_avalanches


def threshold_sensitivity_analysis(
    timeseries: np.ndarray, spatial_adjacency, thresholds: Optional[np.ndarray] = None,
    event_types: Optional[List[str]] = None, temporal_radius: int = 1, verbose: bool = False,
    **detect_kwargs,
) -> Dict:
    """Run the detection and the analysis over a range of z-score thresholds.

    Parameters
    ----------
    thresholds : default 0.5 to 3 in steps of 0.25.
    event_types : default ``['above_threshold']``.
    **detect_kwargs : passed to :func:`~graphavalanche.detection.detect_avalanches`.

    Returns
    -------
    One entry per event type, each a dict of arrays along ``thresholds``: ``n_avalanches``,
    ``frac_active``, ``largest_share`` (events that belong to the largest avalanche), ``tau``,
    ``alpha``, ``gamma``, ``sigma``, ``kappa``, ``dcc``, ``ks_size`` and ``ks_duration``, plus the
    single value ``threshold_nearest_sigma_1``.
    """
    thresholds = np.arange(0.5, 3.01, 0.25) if thresholds is None else np.asarray(thresholds, float)
    names = ("tau", "alpha", "gamma", "sigma", "kappa", "dcc", "ks_size", "ks_duration",
             "frac_active", "largest_share")
    results = {}
    for event_type in event_types or ["above_threshold"]:
        out = {k: np.full(len(thresholds), np.nan) for k in names}
        out["thresholds"] = thresholds
        out["n_avalanches"] = np.zeros(len(thresholds), int)
        for i, z in enumerate(thresholds):
            with warnings.catch_warnings():                     # reported as largest_share
                warnings.simplefilter("ignore", MergedAvalanchesWarning)
                catalog = detect_avalanches(timeseries, spatial_adjacency, "zscore", float(z),
                                            event_type=event_type,
                                            temporal_radius=temporal_radius, **detect_kwargs)
            out["n_avalanches"][i] = catalog.n_avalanches
            out["frac_active"][i] = catalog.metadata["fraction_active"]
            if catalog.n_avalanches:
                out["largest_share"][i] = catalog.sizes.max() / catalog.metadata["n_events"]
            r = analyze_criticality(catalog, compare=False)
            if "error" not in r:
                values = (r["tau"].exponent, r["alpha"].exponent, r["scaling"]["gamma"],
                          r["branching_conventional"]["sigma"], r["kappa"], r["dcc"],
                          r["tau"].ks_statistic, r["alpha"].ks_statistic)
                for k, v in zip(names, values):
                    out[k][i] = v
            if verbose:
                print(f"  {event_type}  z > {z:.2f}  avalanches {catalog.n_avalanches:5d}  "
                      f"tau {out['tau'][i]:.2f}  sigma {out['sigma'][i]:.2f}  "
                      f"active {out['frac_active'][i]:.1%}", flush=True)
        ok = np.isfinite(out["sigma"])
        out["threshold_nearest_sigma_1"] = (
            float(thresholds[ok][np.abs(out["sigma"][ok] - 1).argmin()]) if ok.any() else np.nan)
        results[event_type] = out
    return results
