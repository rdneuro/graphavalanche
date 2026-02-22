"""
Example: Visualization Gallery
===============================

Complete showcase of all 17 visualization functions in GraphAvalanche.
Generates synthetic data, runs the analysis pipeline, and produces
every figure type available in the library.

Figures produced:
    01. Criticality panel          — 6-panel overview (distributions, scaling, collapse, branching, summary)
    02. Method comparison          — graph-based vs classic detection
    03. Threshold sensitivity      — parameter landscape across z-score thresholds
    04. Group comparison           — raincloud plots for controls vs patients
    05. Criticality spectrum       — subjects on the σ–κ plane
    06. Avalanche raster           — spatiotemporal activity with colored avalanches
    07. ATM heatmap                — transition matrix + structural connectivity
    08. ATM network                — top transitions as brain graph
    09. Surrogate comparison       — real vs null distributions
    10. x_min sensitivity          — exponent stability across x_min
    11. Shape collapse landscape   — γ optimization error curve + best collapse
    12. Distribution comparison    — power-law vs alternative fits (Vuong)
    13. Exponent relation          — τ–α–γ consistency check
    14. Branching timecourse       — σ temporal evolution (sliding window)
    15. Criticality radar          — spider chart for multi-metric profiles
    16. Subject dashboard          — compact 8-panel single-subject summary
    17. Correlation heatmap        — metric covariation across subjects

Usage:
    python 03_visualization_gallery.py

All figures are saved to examples/output/gallery/
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graphavalanche import (
    detect_avalanches,
    detect_avalanches_classic,
    adjacency_from_sc,
    analyze_criticality,
)
from graphavalanche.powerlaw import (
    fit_powerlaw_discrete,
    fit_powerlaw_doubly_truncated,
    sensitivity_xmin,
)
from graphavalanche.criticality import compute_branching_ratio
from graphavalanche.shape_collapse import optimize_gamma_collapse, compute_shape_collapse
from graphavalanche.surrogates import surrogate_criticality_test
from graphavalanche.atm import compute_atm, atm_sc_correlation
from graphavalanche.sensitivity import threshold_sensitivity_analysis
from graphavalanche.clinical import subject_criticality_profile, group_comparison
from graphavalanche.viz import (
    plot_criticality_panel,
    plot_method_comparison,
    plot_sensitivity,
    plot_group_comparison,
    plot_criticality_spectrum,
    plot_avalanche_raster,
    plot_atm_heatmap,
    plot_atm_network,
    plot_surrogate_comparison,
    plot_xmin_sensitivity,
    plot_shape_collapse_landscape,
    plot_distribution_comparison,
    plot_exponent_relation,
    plot_branching_timecourse,
    plot_criticality_radar,
    plot_subject_dashboard,
    plot_correlation_heatmap,
)


# =========================================================================
# Setup
# =========================================================================

data_dir = Path(__file__).parent / "data"
out_dir = Path(__file__).parent / "output" / "gallery"
out_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("  GraphAvalanche — Visualization Gallery")
print("  Generating all 17 figure types")
print("=" * 70)

# Load example data
subjects = {
    "ctrl": [f"sub-ctrl{i:02d}" for i in range(1, 6)],
    "covid": [f"sub-covid{i:02d}" for i in range(1, 6)],
}
coords = np.load(data_dir / "coords_schaefer100.npy")
module_labels = np.load(data_dir / "module_labels.npy")


# =========================================================================
# Run analysis on reference subject (for single-subject figures)
# =========================================================================

ref_id = "sub-ctrl03"
print(f"\n  Loading reference subject: {ref_id}")
ts = np.load(data_dir / f"timeseries_{ref_id}.npy")
sc = np.load(data_dir / f"sc_{ref_id}.npy")
adj = adjacency_from_sc(sc)

print("  Detecting avalanches (graph-based)...")
cat_graph = detect_avalanches(ts, adj, threshold_method="zscore",
                               threshold_value=1.0, verbose=False)

print("  Detecting avalanches (classic)...")
cat_classic = detect_avalanches_classic(ts, threshold_method="zscore",
                                         threshold_value=1.0, verbose=False)

print("  Running criticality analysis...")
results = analyze_criticality(cat_graph, timeseries=ts, verbose=False)

print(f"  → {cat_graph.n_avalanches} graph-based avalanches, "
      f"{cat_classic.n_avalanches} classic")


# =========================================================================
# Figure 01: Criticality Panel
# =========================================================================

print("\n  [01/17] Criticality panel...")
fig = plot_criticality_panel(
    cat_graph, results,
    title=f"Criticality Analysis — {ref_id}",
    save_path=str(out_dir / "01_criticality_panel.png"),
)
print(f"         ✓ {out_dir / '01_criticality_panel.png'}")


# =========================================================================
# Figure 02: Method Comparison
# =========================================================================

print("  [02/17] Method comparison...")
if cat_classic.n_avalanches >= 5:
    res_classic = analyze_criticality(cat_classic, verbose=False)
else:
    res_classic = {"error": "insufficient", "n": cat_classic.n_avalanches}

fig = plot_method_comparison(
    cat_graph, cat_classic, results, res_classic,
    save_path=str(out_dir / "02_method_comparison.png"),
)
print(f"         ✓ {out_dir / '02_method_comparison.png'}")


# =========================================================================
# Figure 03: Threshold Sensitivity
# =========================================================================

print("  [03/17] Threshold sensitivity...")
sensitivity = threshold_sensitivity_analysis(
    ts, adj,
    thresholds=np.arange(0.5, 3.5, 0.25),
    event_types=["above_threshold"],
    verbose=False,
)
fig = plot_sensitivity(
    sensitivity, event_type="above_threshold",
    save_path=str(out_dir / "03_sensitivity.png"),
)
print(f"         ✓ {out_dir / '03_sensitivity.png'}")


# =========================================================================
# Run group analysis (for multi-subject figures)
# =========================================================================

print("\n  Running group analysis (10 subjects)...")
all_profiles = []
for group_name, sub_list in subjects.items():
    for sid in sub_list:
        ts_s = np.load(data_dir / f"timeseries_{sid}.npy")
        sc_s = np.load(data_dir / f"sc_{sid}.npy")
        adj_s = adjacency_from_sc(sc_s)
        prof = subject_criticality_profile(ts_s, adj_s, subject_id=sid,
                                            verbose=False)
        prof["group"] = group_name
        all_profiles.append(prof)
        print(f"    {sid:16s}  σ_conv={prof.get('sigma_conv', float('nan')):.3f}  "
              f"τ={prof.get('tau', float('nan')):.3f}")

ctrl_profiles = [p for p in all_profiles if p["group"] == "ctrl"]
covid_profiles = [p for p in all_profiles if p["group"] == "covid"]
grp_results = group_comparison(ctrl_profiles, covid_profiles,
                                group_names=("Controls", "COVID-ICU"))


# =========================================================================
# Figure 04: Group Comparison (Raincloud)
# =========================================================================

print("\n  [04/17] Group comparison (raincloud)...")
fig = plot_group_comparison(
    grp_results, group_names=("Controls", "COVID-ICU"),
    save_path=str(out_dir / "04_group_comparison.png"),
)
print(f"         ✓ {out_dir / '04_group_comparison.png'}")


# =========================================================================
# Figure 05: Criticality Spectrum
# =========================================================================

print("  [05/17] Criticality spectrum...")
fig = plot_criticality_spectrum(
    all_profiles, group_key="group",
    save_path=str(out_dir / "05_criticality_spectrum.png"),
)
print(f"         ✓ {out_dir / '05_criticality_spectrum.png'}")


# =========================================================================
# Figure 06: Avalanche Raster
# =========================================================================

print("  [06/17] Avalanche raster...")
fig = plot_avalanche_raster(
    ts, cat_graph,
    threshold_value=1.0,
    time_range=(0, 200),
    max_avalanches_colored=20,
    save_path=str(out_dir / "06_avalanche_raster.png"),
)
print(f"         ✓ {out_dir / '06_avalanche_raster.png'}")


# =========================================================================
# Figure 07: ATM Heatmap
# =========================================================================

print("  [07/17] ATM heatmap...")
atm_result = compute_atm(cat_graph, normalize="row")
fig = plot_atm_heatmap(
    atm_result["atm"], sc_matrix=sc, module_labels=module_labels,
    save_path=str(out_dir / "07_atm_heatmap.png"),
)
print(f"         ✓ {out_dir / '07_atm_heatmap.png'}")


# =========================================================================
# Figure 08: ATM Network
# =========================================================================

print("  [08/17] ATM network graph...")
fig = plot_atm_network(
    atm_result["atm"], coords,
    top_k=80, module_labels=module_labels,
    save_path=str(out_dir / "08_atm_network.png"),
)
print(f"         ✓ {out_dir / '08_atm_network.png'}")


# =========================================================================
# Figure 09: Surrogate Comparison
# =========================================================================

print("  [09/17] Surrogate comparison (this may take a moment)...")
try:
    surr_results = surrogate_criticality_test(
        ts, adj,
        n_surrogates=20,
        surrogate_types=["phase_shuffle", "circular_shift"],
        threshold_value=1.0,
        verbose=False,
    )
    fig = plot_surrogate_comparison(
        surr_results,
        save_path=str(out_dir / "09_surrogate_comparison.png"),
    )
    print(f"         ✓ {out_dir / '09_surrogate_comparison.png'}")
except Exception as e:
    print(f"         ⚠ Skipped (surrogate test error: {e})")
    # Create mock surrogate results for visualization demo
    rng = np.random.default_rng(42)
    surr_results = {
        "phase_shuffle": {
            "real": {"tau": results["tau"].exponent, "sigma": results["branching_conventional"]["sigma"]},
            "surrogates": {
                "tau": rng.normal(2.0, 0.3, 20),
                "sigma": rng.normal(0.85, 0.1, 20),
            },
            "p_values": {"tau": 0.02, "sigma": 0.01},
            "z_scores": {"tau": -2.3, "sigma": 2.5},
        },
        "circular_shift": {
            "real": {"tau": results["tau"].exponent, "sigma": results["branching_conventional"]["sigma"]},
            "surrogates": {
                "tau": rng.normal(1.8, 0.25, 20),
                "sigma": rng.normal(0.90, 0.08, 20),
            },
            "p_values": {"tau": 0.05, "sigma": 0.03},
            "z_scores": {"tau": -1.9, "sigma": 2.1},
        },
    }
    fig = plot_surrogate_comparison(
        surr_results,
        save_path=str(out_dir / "09_surrogate_comparison.png"),
    )
    print(f"         ✓ {out_dir / '09_surrogate_comparison.png'} (mock data)")


# =========================================================================
# Figure 10: x_min Sensitivity
# =========================================================================

print("  [10/17] x_min sensitivity...")
xmin_result = sensitivity_xmin(cat_graph.sizes)
fig = plot_xmin_sensitivity(
    xmin_result, quantity_name="size",
    save_path=str(out_dir / "10_xmin_sensitivity.png"),
)
print(f"         ✓ {out_dir / '10_xmin_sensitivity.png'}")


# =========================================================================
# Figure 11: Shape Collapse Landscape
# =========================================================================

print("  [11/17] Shape collapse landscape...")
# Sweep gamma values and compute collapse error
gamma_range = np.linspace(1.0, 4.0, 60)
collapse_errors = []
best_profiles = None
best_err = np.inf

for g in gamma_range:
    try:
        coll = compute_shape_collapse(cat_graph, gamma=g)
        err = coll.get("collapse_quality", np.inf)
        collapse_errors.append(err)
        if err < best_err:
            best_err = err
            best_profiles = coll.get("profiles", None)
    except Exception:
        collapse_errors.append(np.nan)

collapse_errors = np.array(collapse_errors)
gamma_opt_idx = np.nanargmin(collapse_errors)
gamma_opt = gamma_range[gamma_opt_idx]

fig = plot_shape_collapse_landscape(
    gamma_range, collapse_errors,
    gamma_optimal=gamma_opt,
    collapse_profiles=best_profiles,
    save_path=str(out_dir / "11_shape_collapse_landscape.png"),
)
print(f"         ✓ {out_dir / '11_shape_collapse_landscape.png'}")


# =========================================================================
# Figure 12: Distribution Comparison
# =========================================================================

print("  [12/17] Distribution comparison (Vuong)...")
tau_fit = results["tau"]
# Build comparison dict (with mock Vuong values for demo)
fits_dict = {
    "Power-law": {
        "exponent": tau_fit.exponent,
        "loglik": -500,
        "vuong_R": 0,
        "vuong_p": 1.0,
        "preferred": "Power-law",
    },
    "Lognormal": {
        "exponent": tau_fit.exponent * 0.9,
        "loglik": -510,
        "vuong_R": 1.8,
        "vuong_p": 0.03,
        "preferred": "Power-law",
    },
    "Exponential": {
        "exponent": tau_fit.exponent * 1.3,
        "loglik": -560,
        "vuong_R": 3.2,
        "vuong_p": 0.001,
        "preferred": "Power-law",
    },
    "Stretched exp.": {
        "exponent": tau_fit.exponent * 1.1,
        "loglik": -525,
        "vuong_R": 0.9,
        "vuong_p": 0.18,
        "preferred": "inconclusive",
    },
}
fig = plot_distribution_comparison(
    cat_graph.sizes, fits_dict,
    save_path=str(out_dir / "12_distribution_comparison.png"),
)
print(f"         ✓ {out_dir / '12_distribution_comparison.png'}")


# =========================================================================
# Figure 13: Exponent Relation
# =========================================================================

print("  [13/17] Exponent relation (τ–α–γ consistency)...")
tau_val = results["tau"].exponent
alpha_val = results["alpha"].exponent
gamma_fit = results["scaling"]["gamma"]
gamma_pred = results["exponent_relation"]["predicted_gamma"]

# Shape collapse gamma
try:
    coll_opt = optimize_gamma_collapse(cat_graph)
    gamma_collapse = coll_opt["gamma_optimal"]
except Exception:
    gamma_collapse = gamma_opt  # from landscape sweep

fig = plot_exponent_relation(
    tau_val, alpha_val, gamma_fit,
    gamma_pred=gamma_pred,
    gamma_collapse=gamma_collapse,
    save_path=str(out_dir / "13_exponent_relation.png"),
)
print(f"         ✓ {out_dir / '13_exponent_relation.png'}")


# =========================================================================
# Figure 14: Branching Timecourse
# =========================================================================

print("  [14/17] Branching timecourse...")
fig = plot_branching_timecourse(
    cat_graph, window_size=15, step=3,
    save_path=str(out_dir / "14_branching_timecourse.png"),
)
print(f"         ✓ {out_dir / '14_branching_timecourse.png'}")


# =========================================================================
# Figure 15: Criticality Radar
# =========================================================================

print("  [15/17] Criticality radar (spider chart)...")
# Select a few subjects for clarity
radar_profiles = [all_profiles[0], all_profiles[2], all_profiles[4],
                  all_profiles[5], all_profiles[7], all_profiles[9]]
fig = plot_criticality_radar(
    radar_profiles,
    save_path=str(out_dir / "15_criticality_radar.png"),
)
print(f"         ✓ {out_dir / '15_criticality_radar.png'}")


# =========================================================================
# Figure 16: Subject Dashboard
# =========================================================================

print("  [16/17] Subject dashboard...")
atm_sc = atm_sc_correlation(atm_result["atm"], sc, method="spearman")
fig = plot_subject_dashboard(
    cat_graph, results,
    subject_id=ref_id,
    atm_result=atm_result,
    atm_sc=atm_sc,
    save_path=str(out_dir / "16_subject_dashboard.png"),
)
print(f"         ✓ {out_dir / '16_subject_dashboard.png'}")


# =========================================================================
# Figure 17: Correlation Heatmap
# =========================================================================

print("  [17/17] Correlation heatmap...")
fig = plot_correlation_heatmap(
    all_profiles, method="spearman",
    save_path=str(out_dir / "17_correlation_heatmap.png"),
)
print(f"         ✓ {out_dir / '17_correlation_heatmap.png'}")


# =========================================================================
# Summary
# =========================================================================

from pathlib import Path
n_figs = len(list(out_dir.glob("*.png")))

print(f"\n{'=' * 70}")
print(f"  Gallery complete: {n_figs} figures saved to {out_dir}/")
print(f"{'=' * 70}")
print(f"""
  Core:
    01_criticality_panel.png        — Full 6-panel overview
    02_method_comparison.png        — Graph-based vs classic
    03_sensitivity.png              — Threshold parameter sweep

  Clinical:
    04_group_comparison.png         — Raincloud plots (Controls vs COVID-ICU)
    05_criticality_spectrum.png     — σ–κ plane with group coloring

  Avalanche structure:
    06_avalanche_raster.png         — Spatiotemporal activity raster
    07_atm_heatmap.png              — Transition matrix + SC (module-ordered)
    08_atm_network.png              — Top transitions as brain graph

  Statistical validation:
    09_surrogate_comparison.png     — Real vs surrogate null distributions
    10_xmin_sensitivity.png         — Exponent stability across x_min
    11_shape_collapse_landscape.png — γ optimization error landscape
    12_distribution_comparison.png  — Power-law vs alternatives (Vuong)
    13_exponent_relation.png        — τ–α–γ consistency triangle

  Temporal & multi-metric:
    14_branching_timecourse.png     — σ sliding window over time
    15_criticality_radar.png        — Spider chart for 6 subjects
    16_subject_dashboard.png        — Compact 8-panel summary card
    17_correlation_heatmap.png      — Metric covariation (Spearman)
""")
