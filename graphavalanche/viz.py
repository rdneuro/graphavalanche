"""
Publication-Quality Visualization for Criticality Analysis.

10 figure types:
    1. Full criticality panel (6 subplots)
    2. Method comparison (graph-based vs classic)
    3. Avalanche raster plot
    4. Threshold sensitivity landscape
    5. x_min sensitivity
    6. Shape collapse optimization
    7. Surrogate comparison
    8. ATM heatmap
    9. Group comparison (clinical)
   10. Subject criticality spectrum
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional, Dict, List

from .detection import AvalancheCatalog
from .powerlaw import PowerLawFit


# =========================================================================
# Style configuration
# =========================================================================

COLORS = {
    "graph": "#2980B9",
    "classic": "#E74C3C",
    "fit": "#2C3E50",
    "accent": "#F39C12",
    "green": "#27AE60",
    "purple": "#8E44AD",
    "critical": "#E74C3C",
    "subcritical": "#3498DB",
    "supercritical": "#E67E22",
    "group1": "#2980B9",
    "group2": "#E74C3C",
}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "axes.grid.which": "major",
        "grid.alpha": 0.2,
        "grid.linewidth": 0.5,
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def logbin_histogram(data, n_bins=20):
    """Logarithmically binned histogram for power-law data."""
    data = data[data > 0]
    if len(data) == 0:
        return np.array([]), np.array([])
    log_min, log_max = np.log10(data.min()), np.log10(data.max())
    if log_min == log_max:
        return np.array([data.min()]), np.array([1.0])
    edges = np.logspace(log_min, log_max, n_bins + 1)
    counts, _ = np.histogram(data, bins=edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    widths = edges[1:] - edges[:-1]
    pdf = counts / (len(data) * widths)
    valid = pdf > 0
    return centers[valid], pdf[valid]


# =========================================================================
# 1. Full criticality panel
# =========================================================================

def plot_criticality_panel(
    catalog, results, title="Criticality Analysis",
    figsize=(18, 14), save_path=None,
):
    """6-panel criticality figure: distributions, scaling, collapse, branching, summary."""
    setup_style()
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(3, 2, hspace=0.4, wspace=0.3)

    # A: Size distribution
    ax = fig.add_subplot(gs[0, 0])
    _plot_powerlaw_fit(ax, catalog.sizes, results["tau"],
                       "Avalanche size S", "P(S)", "A. Size distribution",
                       COLORS["graph"])

    # B: Duration distribution
    ax = fig.add_subplot(gs[0, 1])
    _plot_powerlaw_fit(ax, catalog.durations, results["alpha"],
                       "Duration D (bins)", "P(D)", "B. Duration distribution",
                       COLORS["purple"])

    # C: Size-duration scaling
    ax = fig.add_subplot(gs[1, 0])
    scaling = results.get("scaling", {})
    ud = scaling.get("unique_durations", np.array([]))
    ms = scaling.get("mean_sizes", np.array([]))
    gamma = scaling.get("gamma", np.nan)
    if len(ud) > 0:
        ax.scatter(ud, ms, s=60, color=COLORS["accent"], edgecolors="white",
                   linewidth=1.5, zorder=3, alpha=0.8)
        if not np.isnan(gamma):
            d_fit = np.logspace(np.log10(ud.min()), np.log10(ud.max()), 50)
            s_fit = np.exp(scaling["intercept"]) * d_fit ** gamma
            ax.plot(d_fit, s_fit, "--", color=COLORS["fit"], linewidth=2,
                    label=f'γ = {gamma:.2f} (R²={scaling["r_squared"]:.3f})')
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Duration D"); ax.set_ylabel("⟨S⟩(D)")
    ax.set_title("C. Size–duration scaling"); ax.legend(fontsize=10)

    # D: Shape collapse
    ax = fig.add_subplot(gs[1, 1])
    collapse = results.get("shape_collapse", results.get("collapse_optimization", {}))
    if isinstance(collapse, dict) and "best_collapse" in collapse and collapse["best_collapse"]:
        _plot_shape_collapse(ax, collapse["best_collapse"],
                             gamma_label=collapse.get("gamma_optimal", np.nan))
    elif isinstance(collapse, dict) and "profiles" in collapse:
        _plot_shape_collapse(ax, collapse,
                             gamma_label=collapse.get("gamma_used", np.nan))
    ax.set_title("D. Shape collapse")

    # E: Branching ratio
    ax = fig.add_subplot(gs[2, 0])
    branching = results.get("branching_conventional", results.get("branching", {}))
    ratios = branching.get("ratios", np.array([]))
    if len(ratios) > 0:
        ax.hist(ratios, bins=50, density=True, color=COLORS["green"],
                alpha=0.7, edgecolor="white", linewidth=0.8)
        sigma = branching["sigma"]
        ax.axvline(sigma, color=COLORS["fit"], linewidth=2.5,
                   label=f"σ = {sigma:.3f}")
        ax.axvline(1.0, color=COLORS["critical"], linewidth=2, linestyle="--",
                   alpha=0.7, label="Critical (σ=1)")
        ax.legend(fontsize=10)
    ax.set_xlabel("Branching ratio σ_t"); ax.set_ylabel("Density")
    ax.set_title("E. Branching ratio distribution")

    # F: Summary
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    _plot_summary_box(ax, results)
    ax.set_title("F. Criticality summary")

    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def _plot_powerlaw_fit(ax, data, fit, xlabel, ylabel, title, color):
    centers, pdf = logbin_histogram(data, n_bins=25)
    if len(centers) == 0:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return
    ax.scatter(centers, pdf, s=50, color=color, edgecolors="white",
               linewidth=1.5, zorder=3, alpha=0.8)
    if isinstance(fit, PowerLawFit) and not np.isnan(fit.exponent) and fit.x_min > 0:
        x_fit = np.logspace(np.log10(fit.x_min), np.log10(data.max()), 50)
        y_at_xmin = np.interp(fit.x_min, centers, pdf)
        if y_at_xmin > 0:
            y_fit = y_at_xmin * (x_fit / fit.x_min) ** (-fit.exponent)
            ax.plot(x_fit, y_fit, "--", color=COLORS["fit"], linewidth=2.5,
                    label=f"α={fit.exponent:.2f}, x_min={fit.x_min}\nKS={fit.ks_statistic:.3f}")
        ax.axvline(fit.x_min, color=COLORS["fit"], linewidth=1, linestyle=":", alpha=0.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=9)


def _plot_shape_collapse(ax, collapse, gamma_label=np.nan):
    profiles = collapse.get("profiles", {})
    rescaled_t = collapse.get("rescaled_time", np.linspace(0, 1, 50))
    if profiles:
        cmap = plt.cm.viridis
        sorted_d = sorted(profiles.keys())
        for i, D in enumerate(sorted_d):
            c = cmap(i / max(1, len(sorted_d) - 1))
            ax.plot(rescaled_t, profiles[D], color=c, linewidth=2, alpha=0.8,
                    label=f"D={D}")
        ax.legend(fontsize=8, ncol=2)
        cq = collapse.get("collapse_quality", np.nan)
        info = f"γ={gamma_label:.2f}" if not np.isnan(gamma_label) else ""
        if not np.isnan(cq):
            info += f"\nErr={cq:.4f}"
        if info:
            ax.text(0.95, 0.95, info, transform=ax.transAxes, ha="right", va="top",
                    fontsize=10, bbox=dict(boxstyle="round", fc="wheat", alpha=0.5))
    ax.set_xlabel("Rescaled time t/T")
    ax.set_ylabel("T^{1-γ}·s(t,T)")


def _plot_summary_box(ax, results):
    tau = results.get("tau", PowerLawFit(np.nan))
    alpha = results.get("alpha", PowerLawFit(np.nan))
    tau_val = tau.exponent if isinstance(tau, PowerLawFit) else np.nan
    alpha_val = alpha.exponent if isinstance(alpha, PowerLawFit) else np.nan
    scaling = results.get("scaling", {})
    gamma = scaling.get("gamma", np.nan)
    exp_rel = results.get("exponent_relation", {})
    gamma_pred = exp_rel.get("predicted_gamma", np.nan)
    branching = results.get("branching_conventional", results.get("branching", {}))
    sigma = branching.get("sigma", np.nan)
    mr = results.get("branching_mr", {})
    m_hat = mr.get("m_hat", np.nan)
    kappa = results.get("kappa", np.nan)

    lines = [
        "Exponents:",
        f"  τ (size)       = {tau_val:.3f}" if not np.isnan(tau_val) else "  τ = N/A",
        f"  α (duration)   = {alpha_val:.3f}" if not np.isnan(alpha_val) else "  α = N/A",
        f"  γ (observed)   = {gamma:.3f}" if not np.isnan(gamma) else "  γ = N/A",
        f"  γ (predicted)  = {gamma_pred:.3f}" if not np.isnan(gamma_pred) else "  γ_pred = N/A",
        "",
        "Criticality:",
        f"  σ (branching)  = {sigma:.3f}" if not np.isnan(sigma) else "  σ = N/A",
        f"  m̂ (MR)         = {m_hat:.3f}" if not np.isnan(m_hat) else "",
        f"  κ (DCC)        = {kappa:.3f}" if not np.isnan(kappa) else "  κ = N/A",
        "",
        "Mean-field reference: τ=1.5, α=2, γ=2, σ=1, κ=1",
    ]

    text = "\n".join([l for l in lines if l or l == ""])
    ax.text(0.05, 0.95, text, transform=ax.transAxes, va="top",
            fontsize=11, family="monospace",
            bbox=dict(boxstyle="round", fc="#f0f0f0", alpha=0.8))


# =========================================================================
# 2. Method comparison
# =========================================================================

def plot_method_comparison(
    catalog_graph, catalog_classic, results_graph, results_classic,
    figsize=(18, 10), save_path=None,
):
    """4-panel comparison: graph-based vs classic detection."""
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    methods = [
        ("Graph-based", catalog_graph, results_graph, COLORS["graph"]),
        ("Classic", catalog_classic, results_classic, COLORS["classic"]),
    ]

    # A: Size distributions
    ax = axes[0, 0]
    for name, cat, res, color in methods:
        if cat.n_avalanches == 0: continue
        c, p = logbin_histogram(cat.sizes, 20)
        if len(c) > 0:
            ax.scatter(c, p, s=40, color=color, alpha=0.7,
                       edgecolors="white", linewidth=1, label=f"{name} (n={cat.n_avalanches})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Size S"); ax.set_ylabel("P(S)")
    ax.set_title("A. Size distributions"); ax.legend()

    # B: Duration distributions
    ax = axes[0, 1]
    for name, cat, res, color in methods:
        if cat.n_avalanches == 0: continue
        c, p = logbin_histogram(cat.durations, 15)
        if len(c) > 0:
            ax.scatter(c, p, s=40, color=color, alpha=0.7,
                       edgecolors="white", linewidth=1, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Duration D"); ax.set_ylabel("P(D)")
    ax.set_title("B. Duration distributions"); ax.legend()

    # C: Scaling
    ax = axes[1, 0]
    for name, cat, res, color in methods:
        s = res.get("scaling", {})
        ud, ms, g = s.get("unique_durations", np.array([])), s.get("mean_sizes", np.array([])), s.get("gamma", np.nan)
        if len(ud) > 0:
            ax.scatter(ud, ms, s=40, color=color, alpha=0.7, edgecolors="white", linewidth=1)
            if not np.isnan(g):
                df = np.logspace(np.log10(ud.min()), np.log10(ud.max()), 50)
                sf = np.exp(s["intercept"]) * df ** g
                ax.plot(df, sf, "--", color=color, linewidth=2, label=f"{name}: γ={g:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Duration D"); ax.set_ylabel("⟨S⟩(D)")
    ax.set_title("C. Size–duration scaling"); ax.legend()

    # D: Summary table
    ax = axes[1, 1]; ax.axis("off")
    row_labels = ["N avalanches", "τ", "α", "γ", "σ", "κ"]
    def _vals(res, cat):
        t = res.get("tau", PowerLawFit(np.nan))
        a = res.get("alpha", PowerLawFit(np.nan))
        s = res.get("scaling", {"gamma": np.nan})
        b = res.get("branching_conventional", res.get("branching", {"sigma": np.nan}))
        k = res.get("kappa", np.nan)
        return [f"{cat.n_avalanches}",
                f"{t.exponent:.3f}" if isinstance(t, PowerLawFit) and not np.isnan(t.exponent) else "—",
                f"{a.exponent:.3f}" if isinstance(a, PowerLawFit) and not np.isnan(a.exponent) else "—",
                f"{s.get('gamma', np.nan):.3f}" if not np.isnan(s.get('gamma', np.nan)) else "—",
                f"{b.get('sigma', np.nan):.3f}" if not np.isnan(b.get('sigma', np.nan)) else "—",
                f"{k:.3f}" if not np.isnan(k) else "—"]
    vg = _vals(results_graph, catalog_graph)
    vc = _vals(results_classic, catalog_classic)
    table = ax.table(cellText=[[r, g, c] for r, g, c in zip(row_labels, vg, vc)],
                     colLabels=["Metric", "Graph-based", "Classic"],
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1, 1.8)
    for j in range(3):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold")
    ax.set_title("D. Method comparison", pad=20)

    fig.suptitle("Graph-Based vs Classic Avalanche Detection",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight")
    return fig


# =========================================================================
# 4. Threshold sensitivity landscape
# =========================================================================

def plot_sensitivity(
    sensitivity_results, event_type="above_threshold",
    figsize=(16, 12), save_path=None,
):
    """4-panel threshold sensitivity: τ, σ, n_aval, KS across thresholds."""
    setup_style()
    data = sensitivity_results.get(event_type, {})
    thresholds = data.get("thresholds", np.array([]))
    if len(thresholds) == 0:
        return None

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)

    # A: Exponents
    ax = axes[0, 0]
    valid_tau = ~np.isnan(data["tau"])
    valid_alpha = ~np.isnan(data["alpha"])
    ax.plot(thresholds[valid_tau], data["tau"][valid_tau], "o-",
            color=COLORS["graph"], label="τ (size)")
    ax.plot(thresholds[valid_alpha], data["alpha"][valid_alpha], "s-",
            color=COLORS["purple"], label="α (duration)")
    ax.axhline(1.5, color=COLORS["graph"], linestyle=":", alpha=0.4, label="MF τ=3/2")
    ax.axhline(2.0, color=COLORS["purple"], linestyle=":", alpha=0.4, label="MF α=2")
    ax.set_ylabel("Exponent"); ax.set_title("A. Power-law exponents"); ax.legend(fontsize=9)

    # B: Branching ratio
    ax = axes[0, 1]
    valid = ~np.isnan(data["sigma"])
    ax.plot(thresholds[valid], data["sigma"][valid], "o-", color=COLORS["green"])
    ax.axhline(1.0, color=COLORS["critical"], linestyle="--", linewidth=2, alpha=0.7, label="σ=1")
    ax.fill_between(thresholds, 0.95, 1.05, color=COLORS["critical"], alpha=0.1)
    opt = data.get("optimal_threshold", np.nan)
    if not np.isnan(opt):
        ax.axvline(opt, color=COLORS["accent"], linewidth=2, linestyle=":", label=f"Optimal z={opt:.2f}")
    ax.set_ylabel("σ"); ax.set_title("B. Branching ratio"); ax.legend(fontsize=9)

    # C: Number of avalanches
    ax = axes[1, 0]
    ax.plot(thresholds, data["n_avalanches"], "o-", color=COLORS["fit"])
    ax2 = ax.twinx()
    ax2.plot(thresholds, data["frac_active"] * 100, "s--", color=COLORS["accent"], alpha=0.7)
    ax2.set_ylabel("% active events", color=COLORS["accent"])
    ax.set_xlabel("Threshold (z-score)"); ax.set_ylabel("N avalanches")
    ax.set_title("C. Avalanche count & activity")

    # D: KS statistics
    ax = axes[1, 1]
    valid_ks_s = ~np.isnan(data["ks_size"])
    valid_ks_d = ~np.isnan(data["ks_duration"])
    ax.plot(thresholds[valid_ks_s], data["ks_size"][valid_ks_s], "o-",
            color=COLORS["graph"], label="KS (size)")
    ax.plot(thresholds[valid_ks_d], data["ks_duration"][valid_ks_d], "s-",
            color=COLORS["purple"], label="KS (duration)")
    ax.set_xlabel("Threshold (z-score)"); ax.set_ylabel("KS statistic")
    ax.set_title("D. Goodness of fit"); ax.legend(fontsize=9)

    fig.suptitle(f"Threshold Sensitivity ({event_type})",
                 fontsize=16, fontweight="bold")
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight")
    return fig


# =========================================================================
# 9. Group comparison (clinical)
# =========================================================================

def plot_group_comparison(
    comparison_results, group_names=("Controls", "Patients"),
    metrics=None, figsize=(16, 8), save_path=None,
):
    """Violin/box plots for group comparison of criticality metrics."""
    setup_style()
    if metrics is None:
        metrics = [k for k, v in comparison_results.items()
                   if isinstance(v, dict) and "group1_values" in v]

    if len(metrics) == 0:
        return None

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        data = comparison_results[metric]
        v1, v2 = data["group1_values"], data["group2_values"]
        positions = [1, 2]
        bp = ax.boxplot([v1, v2], positions=positions, widths=0.6,
                        patch_artist=True, showfliers=False)
        bp["boxes"][0].set_facecolor(COLORS["group1"])
        bp["boxes"][1].set_facecolor(COLORS["group2"])
        for b in bp["boxes"]:
            b.set_alpha(0.4)

        # Overlay individual points
        jitter1 = np.random.default_rng(42).normal(0, 0.05, len(v1))
        jitter2 = np.random.default_rng(43).normal(0, 0.05, len(v2))
        ax.scatter(1 + jitter1, v1, s=30, color=COLORS["group1"],
                   alpha=0.7, edgecolors="white", linewidth=0.5, zorder=3)
        ax.scatter(2 + jitter2, v2, s=30, color=COLORS["group2"],
                   alpha=0.7, edgecolors="white", linewidth=0.5, zorder=3)

        ax.set_xticks(positions)
        ax.set_xticklabels(group_names, fontsize=10)
        ax.set_ylabel(metric)

        # Significance
        p = data.get("mann_whitney_p", np.nan)
        d = data.get("cohens_d", np.nan)
        if not np.isnan(p):
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            ax.set_title(f"{metric}\np={p:.3f} {sig}, d={d:+.2f}", fontsize=10)

        # Reference lines for critical values
        if metric in ("sigma_conv", "sigma_mr"):
            ax.axhline(1.0, color=COLORS["critical"], linestyle="--", alpha=0.5)
        elif metric == "kappa":
            ax.axhline(1.0, color=COLORS["critical"], linestyle="--", alpha=0.5)

    fig.suptitle(f"{group_names[0]} vs {group_names[1]}: Criticality Metrics",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight")
    return fig


# =========================================================================
# 10. Subject criticality spectrum
# =========================================================================

def plot_criticality_spectrum(
    profiles, figsize=(14, 8), save_path=None,
):
    """
    Map subjects onto the subcritical-critical-supercritical spectrum.
    X-axis: branching ratio σ. Y-axis: DCC κ.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)

    sigmas, kappas, labels = [], [], []
    for p in profiles:
        s = p.get("sigma_mr", p.get("sigma_conv", np.nan))
        k = p.get("kappa", np.nan)
        if not np.isnan(s) and not np.isnan(k):
            sigmas.append(s)
            kappas.append(k)
            labels.append(p.get("subject_id", ""))

    if len(sigmas) == 0:
        return None

    sigmas = np.array(sigmas)
    kappas = np.array(kappas)

    # Color by distance from criticality
    dist = np.sqrt((sigmas - 1) ** 2 + (kappas - 1) ** 2)
    sc = ax.scatter(sigmas, kappas, c=dist, cmap="RdYlGn_r", s=100,
                    edgecolors="white", linewidth=1.5, zorder=3)
    plt.colorbar(sc, label="Distance from criticality", ax=ax)

    # Label points
    for s, k, lab in zip(sigmas, kappas, labels):
        ax.annotate(lab, (s, k), fontsize=8, alpha=0.7,
                    xytext=(5, 5), textcoords="offset points")

    # Critical point
    ax.plot(1, 1, "*", color=COLORS["critical"], markersize=20, zorder=5,
            label="Critical point (σ=1, κ=1)")

    # Background regions
    ax.axvspan(0, 0.95, alpha=0.05, color=COLORS["subcritical"])
    ax.axvspan(1.05, ax.get_xlim()[1] if ax.get_xlim()[1] > 1.5 else 2, alpha=0.05,
               color=COLORS["supercritical"])
    ax.text(0.7, ax.get_ylim()[1] * 0.9, "Subcritical", fontsize=12,
            color=COLORS["subcritical"], alpha=0.5)
    ax.text(1.3, ax.get_ylim()[1] * 0.9, "Supercritical", fontsize=12,
            color=COLORS["supercritical"], alpha=0.5)

    ax.set_xlabel("Branching ratio σ (or m̂)")
    ax.set_ylabel("DCC κ")
    ax.set_title("Subject Criticality Spectrum")
    ax.legend(fontsize=10)

    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight")
    return fig
