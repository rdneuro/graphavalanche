"""Compare two groups of subjects.

The synthetic groups differ in one thing only, the branching parameter of the process behind
the signal: 0.95 in the first, 0.70 in the second. See which measures notice, and in which
direction.
"""
# %% One profile per subject
from pathlib import Path

import graphavalanche as ga
from graphavalanche import viz

OUT = Path(__file__).resolve().parent / "output"
NAMES = ("m = 0.95", "m = 0.70")


def profiles(m, name, n=12):
    out = []
    for i in range(n):
        s = ga.example_subject(m=m, seed=100 + i)
        p = ga.subject_criticality_profile(s["timeseries"], ga.adjacency_from_sc(s["sc"], density=0.03),
                                           subject_id=f"{name} #{i + 1}")
        out.append({**p, "group": name})
    return out


first, second = profiles(0.95, NAMES[0]), profiles(0.70, NAMES[1])

# %% Comparison, corrected for the number of measures
comparison = ga.group_comparison(first, second, NAMES, verbose=True)
viz.plot_group_comparison(comparison, NAMES, ["sigma_mr", "sigma_conv", "kappa", "tau"],
                          save_path=OUT / "03_groups.png")
viz.plot_criticality_spectrum(first + second, save_path=OUT / "03_spectrum.png")
viz.plot_correlation_heatmap(first + second, save_path=OUT / "03_correlations.png")
