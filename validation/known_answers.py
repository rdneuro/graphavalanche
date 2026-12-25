"""Known-answer checks behind the numbers in the README. Takes a few minutes.

Run with:  python validation/known_answers.py
"""
# %% Imports
import warnings

import numpy as np

import graphavalanche as ga
from graphavalanche.criticality import _simulate
from graphavalanche.synthetic import catalog_from_profiles

warnings.simplefilter("ignore", ga.MergedAvalanchesWarning)

# %% Textbook branching process: branching ratio, exponents and collapse
print("Branching process (20,000 avalanches)")
print("  true m   sigma   survivors only   tau    alpha   gamma   collapse   kappa")
for m in (0.8, 0.9, 0.95, 1.0):
    c = catalog_from_profiles(ga.galton_watson(m, 20_000, seed=1))
    r = ga.analyze_criticality(c, compare=False)
    survivors = ga.compute_branching_ratio(c, include_termination=False)["sigma"]
    g = ga.optimize_gamma_collapse(c)["gamma_optimal"]
    print(f"  {m:.2f}     {r['branching_conventional']['sigma']:.3f}   {survivors:.3f}            "
          f"{r['tau'].exponent:.2f}   {r['alpha'].exponent:.2f}    {r['scaling']['gamma']:.2f}    "
          f"{g:.2f}       {r['kappa']:.3f}")

# %% Power-law fits: exponent, cutoff, and how often a true power law is rejected
print("\nPower-law fit (100 samples of 1,000 events)")
for alpha, x_min in ((1.5, 1), (2.0, 1), (2.5, 3)):
    fits = []
    for s in range(100):
        x = ga.sample_powerlaw(1000, alpha, x_min, np.random.default_rng(s))
        fits.append(ga.fit_powerlaw_discrete(x, compare=False))
    e = np.array([f.exponent for f in fits])
    print(f"  exponent {alpha}, cutoff {x_min}: found {e.mean():.3f} +- {e.std():.3f}, "
          f"cutoff right in {np.mean([f.x_min == x_min for f in fits]):.0%}")
p = []
for s in range(100):
    x = ga.sample_powerlaw(500, 2.0, 1, np.random.default_rng(s))
    p.append(ga.bootstrap_powerlaw_pvalue(x, ga.fit_powerlaw_discrete(x, compare=False), 100, seed=s))
print(f"  goodness of fit: p < 0.1 in {np.mean(np.array(p) < 0.1):.0%} of true power laws")

# %% Regression estimator: bias and coverage in a recording of 400 frames
print("\nBranching parameter from 400 frames (200 recordings, half of the variance is noise)")
rng = np.random.default_rng(0)
for m in (0.5, 0.8, 0.9, 0.95, 0.98):
    rows = [ga.compute_branching_ratio_mr(x, n_bootstrap=200) for x in _simulate(m, 0.5, 200, 400, rng)]
    raw = np.nanmedian([r["m_hat"] for r in rows])
    fixed = np.nanmedian([r["m_corrected"] for r in rows])
    ok = np.mean([r["m_ci"][0] <= m <= r["m_ci"][1] for r in rows])
    print(f"  m = {m:.2f}: raw {raw:.3f}, corrected {fixed:.3f}, 95% interval covers in {ok:.0%}")

# %% What the hemodynamic response does by itself
noise = np.random.default_rng(0).random((200, 4 * 5000)) < 0.05
bold = ga.bold_from_activity(noise, noise=0.0)
print(f"\nWhite-noise neural activity seen as BOLD (TR 2 s): m = "
      f"{ga.compute_branching_ratio_mr(bold, n_bootstrap=0)['m_hat']:.2f}")

# %% Density of the spatial graph: one giant avalanche or many
print("\nSynthetic subject, z > 1: avalanches and share of the events in the largest one")
s = ga.example_subject(seed=1)
dense = ga.modular_connectome(density=0.6, seed=1)["sc"]
for density in (0.6, 0.3, 0.15, 0.10, 0.05, 0.03, 0.02):
    c = ga.detect_avalanches(s["timeseries"], ga.adjacency_from_sc(dense, density=density))
    largest = c.sizes[0] / c.metadata["n_events"]
    print(f"  density {density:4.0%}: {c.n_avalanches:4d} avalanches, largest {largest:.0%}")

# %% Subjects with a known branching parameter, seen through BOLD
print("\nTen subjects each, through BOLD: what separates m = 0.95 from m = 0.70")
groups = []
for m in (0.95, 0.70):
    profiles = []
    for i in range(10):
        q = ga.example_subject(m=m, seed=100 + i)
        profiles.append(ga.subject_criticality_profile(
            q["timeseries"], ga.adjacency_from_sc(q["sc"], density=0.03), compute_doubly_truncated=False,
            compute_collapse=False))
    groups.append(profiles)
r = ga.group_comparison(*groups, metrics_to_compare=["sigma_mr", "sigma_conv", "kappa", "tau", "dcc"])
for k, v in r.items():
    print(f"  {k:<11s} {v['group1_mean']:.3f} vs {v['group2_mean']:.3f}   d = {v['cohens_d']:+.1f}")
