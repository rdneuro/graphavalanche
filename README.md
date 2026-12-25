# graphavalanche

Neuronal avalanches in resting-state fMRI, defined as **connected components of a spatiotemporal
graph**, with the measures that are used to ask how close a brain is to criticality.

The classic definition only looks at time: an avalanche is a run of frames with some activity,
between two silent frames. In a whole-brain recording some region is almost always active, so
everything merges. Here two events belong to the same avalanche only if they are close in time
**and** their regions are connected, for example by white matter.

![Raster of a synthetic recording with each avalanche in a color](docs/raster.png)

## Install

```bash
pip install git+https://github.com/rdneuro/graphavalanche
```

Python 3.9 or later. It needs NumPy, SciPy and Matplotlib, and nothing else.

## Use

```python
import graphavalanche as ga

subject = ga.example_subject()                       # synthetic; or your own arrays
timeseries, sc = subject["timeseries"], subject["sc"]   # (nodes, time) and (nodes, nodes)

graph = ga.adjacency_from_sc(sc, density=0.03)       # strongest 3% of the connections
catalog = ga.detect_avalanches(timeseries, graph)
results = ga.analyze_criticality(catalog, timeseries)
print(ga.summarize(results, catalog))
```

For several subjects, `subject_criticality_profile` returns all the measures of one subject and
`group_comparison` compares two groups. The [examples](examples) cover both, with surrogates,
threshold sweeps and figures.

## Choose the density before anything else

Tractography connects a large share of all the pairs of regions. If the whole matrix is used, nearly
every region is a neighbor of every other one and the result is the classic one again. On one
synthetic subject (200 regions, `z > 1`):

| Connections kept | Avalanches | Events in the largest one |
|---:|---:|---:|
| 60% | 3 | 53% |
| 15% | 24 | 30% |
| 5% | 104 | 14% |
| 2% | 524 | 11% |

`detect_avalanches` warns when more than half of the events end up together. Report the density and
the threshold, and show that the conclusions survive changing them.

## What it measures

| | Function | Method |
|---|---|---|
| Size and duration exponents | `fit_powerlaw_discrete`, `fit_powerlaw_doubly_truncated` | discrete maximum likelihood, cutoff by KS distance; one or two cutoffs |
| Is a power law plausible? | `bootstrap_powerlaw_pvalue`, `compare_distributions` | refitted synthetic data; likelihood ratios against five rivals |
| Branching ratio | `compute_branching_ratio` | next frame over current frame, extinctions included |
| Branching parameter | `compute_branching_ratio_mr` | multistep regression, not affected by subsampling; bias-corrected interval |
| Scaling exponent | `fit_size_duration_scaling`, `optimize_gamma_collapse` | mean size per duration; collapse of the mean shapes |
| Distance to criticality | `compute_dcc`, `compute_kappa` | Ma et al. 2019; Shew et al. 2009 |
| Propagation | `compute_atm`, `atm_sc_correlation` | transition matrices, with a Mantel test against structure |
| Controls | `surrogate_criticality_test`, `threshold_sensitivity_analysis` | four kinds of surrogates; thresholds and event definitions |

![Panel with the measures of one recording](docs/panel.png)

## Checked against known answers

`python validation/known_answers.py` prints these numbers, and the tests repeat smaller versions.

A textbook branching process with branching parameter *m*, 20,000 avalanches:

| True *m* | Branching ratio | Size exponent | Duration exponent | Gamma from the collapse |
|---:|---:|---:|---:|---:|
| 0.80 | 0.799 | | | |
| 0.90 | 0.899 | | | |
| 1.00 (theory: 1.5, 2, 2) | 1.000 | 1.49 | 1.90 | 2.03 |

- **Power laws.** On 1,000 events with exponent 2.0 the fit finds 2.006 ± 0.035, and the goodness-of-fit
  test rejects 10% of true power laws at the 0.1 level, as it should. Exponents, KS distances and
  likelihood ratios agree with the `powerlaw` package.
- **Branching parameter in 400 frames.** The raw estimate of 0.95 is 0.932 and the corrected one 0.946.
  The 95% interval covers the truth in 83% to 96% of the recordings, so read it as slightly
  optimistic.

## Limits worth knowing before writing a paper

- **BOLD is not neural activity.** White-noise activity seen through a hemodynamic response already
  gives a branching parameter of about 0.4. Compare it between groups or conditions; do not read it
  as the branching parameter of the cortex.
- **The other measures can point the wrong way.** In two synthetic groups that differ only in *m*
  (0.95 and 0.70), the regression estimate ranks them correctly through BOLD, while the branching
  ratio inside the avalanches and kappa rank them the other way round
  (`examples/03_two_groups.py`).
- **A power law is not criticality.** Thresholded noise can produce one. Three of the four surrogates
  destroy the functional connectivity; beating them shows that regions are coordinated, nothing more.
- **Do not choose the threshold that gives a branching ratio of 1** and then report that the ratio is 1.

## Data

The examples use synthetic subjects: a modular connectome, a branching process that runs on it, and a
hemodynamic response. No recording of a real person is distributed here. `extras/` has the centroids
of the Schaefer parcellations in MNI space, from the
[CBIG repository](https://github.com/ThomasYeoLab/CBIG) (Schaefer et al. 2018, MIT license), for
graphs based on distance.

## References

Beggs and Plenz (2003) *J Neurosci* 23:11167. Clauset, Shalizi and Newman (2009) *SIAM Rev* 51:661.
Deluca and Corral (2013) *Acta Geophys* 61:1351. Friedman et al. (2012) *Phys Rev Lett* 108:208102.
Ma et al. (2019) *Neuron* 104:655. Marshall et al. (2016) *Front Physiol* 7:250.
Shew et al. (2009) *J Neurosci* 29:15595. Shriki et al. (2013) *J Neurosci* 33:7079.
Sorrentino et al. (2021) *eLife* 10:e67400. Tagliazucchi et al. (2012) *Front Physiol* 3:15.
Wilting and Priesemann (2018) *Nat Commun* 9:2325. Xu, Feng and Yu (2022) *Hum Brain Mapp* 43:2534.

## License

MIT, see [LICENSE](LICENSE).
