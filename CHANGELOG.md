# Changelog

## 0.2.0

The numerical core was rewritten and checked against problems with known answers. **Results obtained
with 0.1.0 should be recomputed**; most of its criticality measures were wrong.

### Fixed

- **Power-law fits.** The KS distance mishandled ties, which are the rule in integer data, so the cutoff
  was always pushed far into the tail (between 19 and 41 on data with a true cutoff of 1).
- **Goodness of fit.** Synthetic data came from a rounded continuous law, not from the fitted discrete
  one, and the cutoff was not searched again in each dataset. The doubly truncated fit used a p-value
  that is not valid when the exponent is estimated; it now simulates.
- **Comparison with other distributions.** Densities of continuous laws, not restricted to the tail, were
  compared with a discrete probability, and the variance of Vuong's test was wrong.
- **Shape collapse.** The error did not depend on gamma, so the "optimal" gamma was rounding noise.
- **Branching ratio.** Extinctions were left out; a process with m = 0.8 gave 1.2.
- **Regression estimator.** The interval covered the truth in 16% to 42% of the cases, instead of 95%.
- **`compute_dcc`** returned the ratio of two moments of the sizes. It is now the deviation from
  criticality coefficient; `compute_kappa` gives the kappa index.
- **`ei_proxy`** and the **rank-biserial correlation** had the opposite sign; Cohen's d and the standard
  deviations used the wrong denominator.
- **Transition matrices.** Rows were shares of transitions, not probabilities, and the correlation with
  structural connectivity used half of the matrix and dropped the pairs with zeros in both.
- **Surrogates.** Phase surrogates flipped the sign of a negative mean, IAAFT never converged, and the
  p-values were one-sided and could be zero.
- **Local peaks** of the absolute signal and plateaus were miscounted.
- **Figures.** The branching timecourse plotted avalanches in order of size as if it were time.
- The six example scripts did not run.

### Changed

- `adjacency_from_sc` has `density`, and `detect_avalanches` warns when most events merge into one
  avalanche. The detection is vectorized.
- `compute_atm` returns probabilities by default (`normalize="probability"`).
- A subject profile has every measure, NaN when it could not be computed. `group_comparison` adds Holm
  and FDR adjusted p-values.
- Sensitivity results have `threshold_nearest_sigma_1` instead of `optimal_threshold`.
- Functions are silent unless `verbose=True`. Figures leave the global matplotlib settings alone and
  save a caption next to the image. `plot_shape_collapse_landscape` and
  `plot_distribution_comparison` take the output of the analysis functions directly.

### Removed

- The recordings of six subjects that came with the examples, from the files and from the history. The
  examples use synthetic subjects.
- The optional dependencies, which were not used.

## 0.1.0

First version.
