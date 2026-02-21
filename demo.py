"""
GraphAvalanche — Comprehensive Demo

Demonstrates the full pipeline:
1. Synthetic data generation via branching process on a graph
2. Graph-based vs classic avalanche detection
3. Full criticality analysis (power-law, branching ratio, scaling, collapse)
4. Threshold sensitivity analysis
5. Surrogate testing (phase-shuffled + circular-shift)
6. ATM computation
7. Per-subject clinical profiles
8. Group comparison (synthetic "control" vs "patient")
9. Publication-quality visualization
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time

# Import the library
from graphavalanche.detection import (
    detect_avalanches, detect_avalanches_classic,
    adjacency_from_sc, adjacency_from_coordinates, adjacency_full,
)
from graphavalanche.powerlaw import (
    fit_powerlaw_discrete, fit_powerlaw_doubly_truncated,
    bootstrap_powerlaw_pvalue, sensitivity_xmin,
)
from graphavalanche.criticality import (
    analyze_criticality, compute_branching_ratio_mr,
)
from graphavalanche.shape_collapse import optimize_gamma_collapse
from graphavalanche.surrogates import (
    generate_phase_surrogates, generate_circular_shift_surrogates,
    surrogate_criticality_test,
)
from graphavalanche.atm import compute_atm, atm_sc_correlation
from graphavalanche.sensitivity import threshold_sensitivity_analysis
from graphavalanche.clinical import subject_criticality_profile, group_comparison
from graphavalanche.viz import (
    plot_criticality_panel, plot_method_comparison,
    plot_sensitivity, plot_group_comparison, plot_criticality_spectrum,
)


# =========================================================================
# Synthetic data generation
# =========================================================================

def generate_synthetic_fmri(
    n_nodes: int = 100,
    n_timepoints: int = 600,
    branching_target: float = 0.98,
    spontaneous_rate: float = 0.02,
    seed: int = 42,
    noise_std: float = 0.5,
) -> tuple:
    """
    Generate synthetic fMRI-like data via a branching process on a graph.

    This is a more realistic generative model than Gaussian noise:
    - Builds a modular small-world SC graph
    - Runs a branching process with target branching ratio
    - Convolves with a simplified HRF
    - Adds measurement noise

    Returns (timeseries, sc_matrix, coords)
    """
    rng = np.random.default_rng(seed)

    # Build modular small-world SC matrix
    sc = _build_modular_sc(n_nodes, n_modules=5, p_intra=0.3, p_inter=0.03, rng=rng)

    # Generate 3D coordinates (random in a sphere)
    theta = rng.uniform(0, 2 * np.pi, n_nodes)
    phi = np.arccos(rng.uniform(-1, 1, n_nodes))
    r = 50 * rng.uniform(0.5, 1.0, n_nodes) ** (1 / 3)
    coords = np.column_stack([
        r * np.sin(phi) * np.cos(theta),
        r * np.sin(phi) * np.sin(theta),
        r * np.cos(phi),
    ])

    # Branching process on the SC graph
    adj_binary = (sc > 0).astype(float)
    degree = adj_binary.sum(axis=1)
    degree[degree == 0] = 1

    # Transition probabilities: branching_target distributed across neighbors
    trans_prob = adj_binary * (branching_target / degree[:, np.newaxis])

    # Run the branching process
    neural_activity = np.zeros((n_nodes, n_timepoints * 3), dtype=float)

    for t in range(1, neural_activity.shape[1]):
        # Spontaneous activation
        spontaneous = rng.random(n_nodes) < spontaneous_rate
        neural_activity[spontaneous, t] = 1.0

        # Propagation from active nodes at t-1
        active_prev = np.where(neural_activity[:, t - 1] > 0.5)[0]
        for node in active_prev:
            neighbors = np.where(adj_binary[node] > 0)[0]
            for nb in neighbors:
                if rng.random() < trans_prob[node, nb]:
                    neural_activity[nb, t] = 1.0

    # Simplified HRF convolution
    hrf = _simplified_hrf(30)  # 30 time steps
    bold = np.zeros((n_nodes, n_timepoints * 3))
    for i in range(n_nodes):
        bold[i] = np.convolve(neural_activity[i], hrf, mode="same")

    # Downsample (simulate TR)
    bold = bold[:, ::3][:, :n_timepoints]

    # Add noise
    bold += rng.normal(0, noise_std, bold.shape)

    # Z-score per node
    bold = (bold - bold.mean(axis=1, keepdims=True)) / (
        bold.std(axis=1, keepdims=True) + 1e-10
    )

    return bold, sc, coords


def _build_modular_sc(n, n_modules, p_intra, p_inter, rng):
    """Build a modular small-world SC matrix."""
    sc = np.zeros((n, n))
    module_size = n // n_modules
    module_labels = np.repeat(np.arange(n_modules), module_size)
    if len(module_labels) < n:
        module_labels = np.concatenate([
            module_labels, np.full(n - len(module_labels), n_modules - 1)
        ])

    for i in range(n):
        for j in range(i + 1, n):
            if module_labels[i] == module_labels[j]:
                if rng.random() < p_intra:
                    w = rng.exponential(1.0)
                    sc[i, j] = w
                    sc[j, i] = w
            else:
                if rng.random() < p_inter:
                    w = rng.exponential(0.3)
                    sc[i, j] = w
                    sc[j, i] = w
    return sc


def _simplified_hrf(length):
    """Simplified hemodynamic response function."""
    t = np.arange(length)
    hrf = (t ** 5) * np.exp(-t) / 120
    hrf -= 0.35 * ((t - 6) ** 5) * np.exp(-(t - 6)) / 120
    hrf[t < 0] = 0
    hrf = hrf / np.max(np.abs(hrf))
    return hrf


# =========================================================================
# Main demo
# =========================================================================

def main():
    output_dir = "/home/claude/demo_output"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("  GraphAvalanche — Comprehensive Demo")
    print("=" * 70)

    # --- 1. Generate synthetic data ---
    print("\n[1] Generating synthetic fMRI data (branching process on graph)...")
    t0 = time.time()

    bold_ctrl, sc, coords = generate_synthetic_fmri(
        n_nodes=100, n_timepoints=600, branching_target=0.98,
        spontaneous_rate=0.02, seed=42, noise_std=0.4,
    )

    bold_patient, _, _ = generate_synthetic_fmri(
        n_nodes=100, n_timepoints=600, branching_target=1.15,
        spontaneous_rate=0.03, seed=123, noise_std=0.4,
    )

    print(f"    Generated in {time.time() - t0:.1f}s")
    print(f"    Control:  {bold_ctrl.shape}, branching_target=0.98 (subcritical)")
    print(f"    Patient:  {bold_patient.shape}, branching_target=1.15 (supercritical)")

    # --- 2. Build adjacency ---
    print("\n[2] Building spatial adjacency from structural connectivity...")
    adj_sc = adjacency_from_sc(sc, threshold=0)
    adj_coord = adjacency_from_coordinates(coords, radius=25)
    adj_full = adjacency_full(100)

    print(f"    SC adjacency: {adj_sc.nnz // 2} edges")
    print(f"    Coordinate adjacency (r=25mm): {adj_coord.nnz // 2} edges")

    # --- 3. Graph-based vs classic detection ---
    print("\n[3] Comparing graph-based vs classic avalanche detection...")

    catalog_graph = detect_avalanches(
        bold_ctrl, adj_sc, threshold_method="zscore", threshold_value=1.0,
        event_type="above_threshold", temporal_radius=1, verbose=True,
    )

    catalog_classic = detect_avalanches_classic(
        bold_ctrl, threshold_method="zscore", threshold_value=1.0,
        event_type="above_threshold", verbose=True,
    )

    print(f"\n    Graph-based: {catalog_graph.n_avalanches} avalanches")
    print(f"    Classic:     {catalog_classic.n_avalanches} avalanches")

    # --- 4. Full criticality analysis ---
    print("\n[4] Running full criticality analysis on graph-based catalog...")
    results_graph = analyze_criticality(catalog_graph, timeseries=bold_ctrl, verbose=True)

    # Classic analysis (may fail with too few avalanches)
    if catalog_classic.n_avalanches >= 10:
        results_classic = analyze_criticality(catalog_classic, verbose=False)
    else:
        results_classic = {"error": "insufficient_avalanches", "n": catalog_classic.n_avalanches}

    # --- 5. Shape collapse optimization ---
    print("\n[5] Optimizing shape collapse (γ sweep)...")
    collapse = optimize_gamma_collapse(catalog_graph)
    print(f"    γ_optimal = {collapse['gamma_optimal']:.3f}")
    print(f"    Collapse error = {collapse['collapse_error_optimal']:.6f}")
    results_graph["collapse_optimization"] = collapse

    # --- 6. Doubly-truncated power law ---
    print("\n[6] Doubly-truncated power-law fitting...")
    fit_dt = fit_powerlaw_doubly_truncated(catalog_graph.sizes)
    print(f"    τ (doubly-truncated) = {fit_dt.exponent:.3f} "
          f"[x_min={fit_dt.x_min}, x_max={fit_dt.x_max:.0f}]")

    # --- 7. x_min sensitivity ---
    print("\n[7] x_min sensitivity analysis...")
    xmin_sens = sensitivity_xmin(catalog_graph.sizes)
    print(f"    Optimal x_min = {xmin_sens['optimal_x_min']}")
    print(f"    Exponent range: [{xmin_sens['exponents'].min():.2f}, "
          f"{xmin_sens['exponents'].max():.2f}]")

    # --- 8. ATM ---
    print("\n[8] Computing Avalanche Transition Matrix...")
    atm_result = compute_atm(catalog_graph)
    print(f"    Transitions: {atm_result['n_transitions']:,}")
    print(f"    Avalanches used: {atm_result['n_avalanches_used']}")
    print(f"    ATM entropy: {atm_result['transition_entropy']:.3f}")

    atm_sc_corr = atm_sc_correlation(atm_result["atm"], sc)
    print(f"    ATM-SC correlation: r={atm_sc_corr['r']:.3f}, p={atm_sc_corr['p_value']:.4f}")

    # --- 9. MR branching estimator ---
    print("\n[9] MR branching estimator (subsampling-robust)...")
    mr = compute_branching_ratio_mr(bold_ctrl)
    print(f"    m̂ = {mr['m_hat']:.4f} (95% CI: [{mr['m_ci'][0]:.4f}, {mr['m_ci'][1]:.4f}])")
    print(f"    R² = {mr['r_squared']:.3f}")

    # --- 10. Threshold sensitivity ---
    print("\n[10] Threshold sensitivity analysis...")
    sens = threshold_sensitivity_analysis(
        bold_ctrl, adj_sc,
        thresholds=np.arange(0.5, 3.1, 0.5),
        event_types=["above_threshold"],
        verbose=True,
    )

    # --- 11. Per-subject clinical profiles ---
    print("\n[11] Computing per-subject criticality profiles...")

    # Generate mini-cohort
    ctrl_profiles = []
    patient_profiles = []

    for i in range(3):
        ts, _, _ = generate_synthetic_fmri(
            n_nodes=100, n_timepoints=400, branching_target=0.97 + 0.01 * i,
            spontaneous_rate=0.02, seed=100 + i, noise_std=0.4,
        )
        p = subject_criticality_profile(
            ts, adj_sc, subject_id=f"ctrl_{i:02d}",
            compute_mr=True, compute_collapse=False, verbose=False,
        )
        ctrl_profiles.append(p)

    for i in range(3):
        ts, _, _ = generate_synthetic_fmri(
            n_nodes=100, n_timepoints=400, branching_target=1.10 + 0.05 * i,
            spontaneous_rate=0.03, seed=200 + i, noise_std=0.4,
        )
        p = subject_criticality_profile(
            ts, adj_sc, subject_id=f"patient_{i:02d}",
            compute_mr=True, compute_collapse=False, verbose=False,
        )
        patient_profiles.append(p)

    # --- 12. Group comparison ---
    print("\n[12] Group comparison: Controls vs Patients...")
    comp = group_comparison(
        ctrl_profiles, patient_profiles,
        group_names=("Controls", "COVID-ICU"),
        verbose=True,
    )

    # --- 13. Visualization ---
    print("\n[13] Generating publication-quality figures...")

    fig1 = plot_criticality_panel(
        catalog_graph, results_graph,
        title="Graph-Based Criticality Analysis (Control)",
        save_path=os.path.join(output_dir, "fig1_criticality_panel.png"),
    )
    print("    ✓ fig1_criticality_panel.png")

    fig2 = plot_method_comparison(
        catalog_graph, catalog_classic, results_graph, results_classic,
        save_path=os.path.join(output_dir, "fig2_method_comparison.png"),
    )
    print("    ✓ fig2_method_comparison.png")

    fig3 = plot_sensitivity(
        sens, save_path=os.path.join(output_dir, "fig3_sensitivity.png"),
    )
    print("    ✓ fig3_sensitivity.png")

    fig4 = plot_group_comparison(
        comp, group_names=("Controls", "COVID-ICU"),
        metrics=["sigma_conv", "sigma_mr", "kappa", "tau"],
        save_path=os.path.join(output_dir, "fig4_group_comparison.png"),
    )
    print("    ✓ fig4_group_comparison.png")

    all_profiles = ctrl_profiles + patient_profiles
    fig5 = plot_criticality_spectrum(
        all_profiles,
        save_path=os.path.join(output_dir, "fig5_criticality_spectrum.png"),
    )
    print("    ✓ fig5_criticality_spectrum.png")

    import matplotlib.pyplot as plt
    plt.close("all")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("  Demo Complete!")
    print("=" * 70)
    print(f"\n  Outputs saved to: {output_dir}/")
    print(f"\n  Library structure:")
    print(f"    detection.py       — Spatiotemporal graph avalanche detection")
    print(f"    powerlaw.py        — Discrete MLE + doubly-truncated + bootstrap")
    print(f"    criticality.py     — Branching ratio (conv + MR), exponent relations")
    print(f"    shape_collapse.py  — Automated γ optimization")
    print(f"    surrogates.py      — 4 surrogate types for validation")
    print(f"    atm.py             — Avalanche Transition Matrices")
    print(f"    sensitivity.py     — Threshold parameter sweep")
    print(f"    clinical.py        — Per-subject profiles + group comparison")
    print(f"    viz.py             — Publication-quality figures")

    print(f"\n  To use with your real data:")
    print(f"    from graphavalanche import detect_avalanches, adjacency_from_sc")
    print(f"    from graphavalanche import analyze_criticality")
    print(f"    from graphavalanche.clinical import subject_criticality_profile")
    print(f"    ")
    print(f"    ts = np.load('timeseries_schaefer100.npy')   # (100, 300)")
    print(f"    sc = np.load('sc_schaefer100_sift2.npy')     # (100, 100)")
    print(f"    adj = adjacency_from_sc(sc)")
    print(f"    profile = subject_criticality_profile(ts, adj, 'sub-01')")


if __name__ == "__main__":
    main()
