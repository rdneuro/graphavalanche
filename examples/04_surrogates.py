"""Compare a recording with surrogates that keep part of its structure.

Uses 200 surrogates of each type and two processes; raise both for a real analysis.
"""
# %% Data
from pathlib import Path

import graphavalanche as ga
from graphavalanche import viz

OUT = Path(__file__).resolve().parent / "output"

# %% Test
if __name__ == "__main__":                                 # needed by n_jobs > 1 on Windows and macOS
    subject = ga.example_subject(m=0.98, seed=1)
    graph = ga.adjacency_from_sc(subject["sc"], density=0.03)
    results = ga.surrogate_criticality_test(subject["timeseries"], graph, n_surrogates=200, n_jobs=2,
                                            verbose=True)
    for kind in ("phase_shuffled", "multivariate_phase", "iaaft", "circular_shift"):
        for name in ("n_avalanches", "tau", "sigma"):
            r = results[kind][name]
            print(f"{kind:20s}{name:14s}data {r['empirical']:8.2f}   surrogates "
                  f"{r['surrogate_mean']:8.2f}   z {r['z_score']:+6.1f}   p {r['p_value']:.3f}")
    viz.plot_surrogate_comparison(results, save_path=OUT / "04_surrogates.png")
