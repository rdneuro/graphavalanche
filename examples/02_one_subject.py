"""Every criticality measure of one recording, with the checks that should go with it."""
# %% Data
from pathlib import Path

import numpy as np

import graphavalanche as ga
from graphavalanche import viz

OUT = Path(__file__).resolve().parent / "output"
subject = ga.example_subject(m=0.98, n_timepoints=1200, seed=1)
timeseries = subject["timeseries"]
graph = ga.adjacency_from_sc(subject["sc"], density=0.03)

# %% Avalanches and their measures
catalog = ga.detect_avalanches(timeseries, graph)
results = ga.analyze_criticality(catalog, timeseries)
collapse = ga.optimize_gamma_collapse(catalog, n_bootstrap=200)
print(ga.summarize(results, catalog))
print(f"  gamma from the collapse: {collapse['gamma_optimal']:.2f} {np.round(collapse['gamma_ci'], 2)}")
viz.plot_criticality_panel(catalog, results, collapse, save_path=OUT / "02_panel.png")
viz.plot_shape_collapse_landscape(collapse, save_path=OUT / "02_collapse.png")

# %% Is the power law plausible? A large p-value means that it is not rejected
p = ga.bootstrap_powerlaw_pvalue(catalog.sizes, results["tau"], n_bootstrap=500)
print(f"goodness of fit of the sizes: p = {p:.3f}")
truncated = ga.fit_powerlaw_doubly_truncated(catalog.sizes)
print(f"between {truncated.x_min} and {truncated.x_max:.0f}: exponent {truncated.exponent:.2f}, "
      f"p = {truncated.p_value:.2f}")
viz.plot_distribution_comparison(catalog.sizes, results["tau"], save_path=OUT / "02_rivals.png")
viz.plot_xmin_sensitivity(ga.sensitivity_xmin(catalog.sizes), save_path=OUT / "02_xmin.png")

# %% How much depends on the threshold?
sweep = ga.threshold_sensitivity_analysis(timeseries, graph, verbose=True)
viz.plot_sensitivity(sweep, save_path=OUT / "02_threshold.png")

# %% Where do avalanches go? Transition matrix against structural connectivity
# The spatial graph above comes from the same connectivity, so part of a correlation measured on
# those avalanches would be built in. The classic avalanches do not use it.
free = ga.detect_avalanches_classic(timeseries, threshold_value=2.0)
atm = ga.compute_atm(free)["atm"]
print("transitions against SC:", ga.atm_sc_correlation(atm, subject["sc"]))
viz.plot_atm_heatmap(atm, subject["sc"], subject["modules"], save_path=OUT / "02_atm.png")
