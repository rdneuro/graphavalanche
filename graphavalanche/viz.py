"""
Publication-Quality Visualization for GraphAvalanche.

17 figure types for avalanche detection and criticality analysis.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from typing import Optional, Dict, List, Tuple, Union
import warnings

from .detection import AvalancheCatalog
from .powerlaw import PowerLawFit


# =========================================================================
# Design system
# =========================================================================

PALETTE = {
    "deep_blue": "#1B4F72", "ocean": "#2980B9", "sky": "#5DADE2",
    "teal": "#1ABC9C", "mint": "#48C9B0",
    "coral": "#E74C3C", "amber": "#F39C12", "peach": "#F5B041",
    "rose": "#E91E63",
    "charcoal": "#2C3E50", "slate": "#5D6D7E", "silver": "#AEB6BF",
    "cloud": "#ECF0F1", "snow": "#FAFBFC",
    "graph": "#1B4F72", "classic": "#E74C3C", "fit": "#2C3E50",
    "critical": "#E74C3C", "subcritical": "#2980B9",
    "supercritical": "#E67E22",
    "group1": "#1B4F72", "group2": "#E74C3C",
    "surrogate": "#95A5A6", "reference": "#BDC3C7",
    "positive": "#27AE60", "negative": "#C0392B",
}

# Aliases for backward compatibility
COLORS = PALETTE

CMAP_DIVERGING = LinearSegmentedColormap.from_list(
    "ga_div", ["#1B4F72", "#5DADE2", "#ECF0F1", "#F5B041", "#E74C3C"], N=256)
CMAP_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "ga_seq", ["#ECF0F1", "#5DADE2", "#1B4F72", "#0B2545"], N=256)
CMAP_WARM = LinearSegmentedColormap.from_list(
    "ga_warm", ["#FDEBD0", "#F5B041", "#E74C3C", "#78281F"], N=256)


def setup_style():
    """Configure matplotlib for publication-quality output."""
    plt.rcParams.update({
        "figure.facecolor": "white", "figure.edgecolor": "none",
        "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.facecolor": "white",
        "savefig.pad_inches": 0.15,
        "axes.facecolor": "white", "axes.edgecolor": PALETTE["silver"],
        "axes.linewidth": 0.8, "axes.grid": True,
        "axes.grid.which": "major", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.alpha": 0.15, "grid.linewidth": 0.5,
        "grid.color": PALETTE["slate"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica",
                            "DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 10.5, "axes.labelsize": 12,
        "axes.titlesize": 13, "axes.titleweight": "semibold",
        "axes.labelweight": "medium",
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5, "legend.frameon": True,
        "legend.framealpha": 0.9, "legend.edgecolor": PALETTE["silver"],
        "legend.fancybox": True,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "lines.linewidth": 1.8, "lines.markersize": 6,
    })


def _panel_label(ax, label, x=-0.08, y=1.08, fontsize=16):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top", ha="left",
            color=PALETTE["charcoal"])


def _significance_bracket(ax, x1, x2, y, p_value, h=0.02):
    sig = ("***" if p_value < 0.001 else "**" if p_value < 0.01
           else "*" if p_value < 0.05 else "n.s.")
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.2, c=PALETTE["charcoal"])
    ax.text((x1+x2)/2, y+h, sig, ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=PALETTE["charcoal"])


def logbin_histogram(data, n_bins=20):
    """Logarithmically binned histogram for power-law data."""
    data = np.asarray(data, dtype=float)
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
# Internal helpers
# =========================================================================

def _plot_powerlaw_fit(ax, data, fit, xlabel, ylabel, title, color):
    """Log-binned histogram with power-law fit overlay."""
    data = np.asarray(data, dtype=float)
    centers, pdf = logbin_histogram(data, n_bins=28)
    if len(centers) == 0:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", color=PALETTE["slate"])
        return
    ax.scatter(centers, pdf, s=50, color=color, edgecolors="white",
               linewidth=1.2, zorder=3, alpha=0.85)
    if isinstance(fit, PowerLawFit) and not np.isnan(fit.exponent) and fit.x_min > 0:
        x_fit = np.logspace(np.log10(fit.x_min), np.log10(data.max()), 80)
        y_at_xmin = np.interp(fit.x_min, centers, pdf)
        if y_at_xmin > 0:
            y_fit = y_at_xmin * (x_fit / fit.x_min) ** (-fit.exponent)
            ax.plot(x_fit, y_fit, "-", color=PALETTE["charcoal"], linewidth=2.2,
                    label=(f"$\\alpha = {fit.exponent:.2f}$,  "
                           f"$x_{{\\min}} = {fit.x_min}$\n"
                           f"KS = {fit.ks_statistic:.3f}"), zorder=4)
        ax.axvline(fit.x_min, color=PALETTE["charcoal"], linewidth=0.8,
                   linestyle=":", alpha=0.4)
        ax.scatter([fit.x_min], [y_at_xmin] if y_at_xmin > 0 else [pdf[0]],
                   s=80, marker="v", color=PALETTE["charcoal"], zorder=5, alpha=0.7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8.5, loc="upper right")


def _plot_shape_collapse(ax, collapse, gamma_label=np.nan):
    """Rescaled avalanche profiles for shape collapse."""
    profiles = collapse.get("profiles", {})
    rescaled_t = collapse.get("rescaled_time", np.linspace(0, 1, 50))
    if not profiles:
        return
    cmap = plt.cm.viridis
    sorted_d = sorted(profiles.keys())
    n = len(sorted_d)
    for i, D in enumerate(sorted_d):
        c = cmap(i / max(1, n - 1))
        ax.plot(rescaled_t, profiles[D], color=c, linewidth=2, alpha=0.8)
    # Mean-field parabola
    x = np.linspace(0, 1, 100)
    parabola = 4 * x * (1 - x)
    all_vals = np.concatenate([np.array(v) for v in profiles.values()])
    if len(all_vals) > 0 and np.any(all_vals > 0):
        parabola *= np.median(np.abs(all_vals[all_vals > 0]))
        ax.plot(x, parabola, "--", color=PALETTE["reference"], linewidth=1.5,
                alpha=0.5, label="MF parabola")
    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=Normalize(vmin=min(sorted_d), vmax=max(sorted_d)))
    cbar = plt.colorbar(sm, ax=ax, pad=0.02, aspect=30, shrink=0.8)
    cbar.set_label("Duration $D$", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    # Info box
    cq = collapse.get("collapse_quality", np.nan)
    info = []
    if not np.isnan(gamma_label): info.append(f"$\\gamma = {gamma_label:.2f}$")
    if not np.isnan(cq): info.append(f"err $= {cq:.4f}$")
    if info:
        ax.text(0.97, 0.97, "  |  ".join(info), transform=ax.transAxes,
                ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", fc="white",
                          ec=PALETTE["silver"], alpha=0.9))
    ax.set_xlabel("Rescaled time  $t/T$")
    ax.set_ylabel("$T^{1-\\gamma} \\cdot s(t, T)$")
    if ax.get_legend_handles_labels()[1]:
        ax.legend(fontsize=8, loc="lower right")


def _plot_summary_card(ax, results, catalog):
    """Compact summary card with metrics and regime classification."""
    tau = results.get("tau", PowerLawFit(np.nan))
    alpha = results.get("alpha", PowerLawFit(np.nan))
    tau_val = tau.exponent if isinstance(tau, PowerLawFit) else np.nan
    alpha_val = alpha.exponent if isinstance(alpha, PowerLawFit) else np.nan
    scaling = results.get("scaling", {})
    gamma = scaling.get("gamma", np.nan)
    gamma_pred = results.get("exponent_relation", {}).get("predicted_gamma", np.nan)
    branching = results.get("branching_conventional", results.get("branching", {}))
    sigma = branching.get("sigma", np.nan)
    mr = results.get("branching_mr", {})
    m_hat = mr.get("m_hat", np.nan)
    kappa = results.get("kappa", np.nan)
    regime = results.get("ei_ratio", {}).get("regime",
             results.get("regime", "unknown"))

    card = mpatches.FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02",
        facecolor=PALETTE["snow"], edgecolor=PALETTE["silver"],
        linewidth=1.5, transform=ax.transAxes)
    ax.add_patch(card)
    ax.text(0.5, 0.94, "Criticality Summary", transform=ax.transAxes,
            ha="center", va="top", fontsize=13, fontweight="bold",
            color=PALETTE["charcoal"])

    y, dy = 0.82, 0.085
    left = [
        ("$N_{\\mathrm{aval}}$", f"{catalog.n_avalanches}", None),
        ("$\\tau$ (size)", f"{tau_val:.3f}" if not np.isnan(tau_val) else "---", 1.5),
        ("$\\alpha$ (dur.)", f"{alpha_val:.3f}" if not np.isnan(alpha_val) else "---", 2.0),
        ("$\\gamma$ (obs.)", f"{gamma:.3f}" if not np.isnan(gamma) else "---", 2.0),
        ("$\\gamma$ (pred.)", f"{gamma_pred:.3f}" if not np.isnan(gamma_pred) else "---", None),
    ]
    right = [
        ("$\\sigma$", f"{sigma:.3f}" if not np.isnan(sigma) else "---", 1.0),
        ("$\\hat{{m}}$ (MR)", f"{m_hat:.3f}" if not np.isnan(m_hat) else "---", 1.0),
        ("$\\kappa$ (DCC)", f"{kappa:.3f}" if not np.isnan(kappa) else "---", 1.0),
    ]
    for i, (name, val, ref) in enumerate(left):
        yi = y - i * dy
        ax.text(0.08, yi, name, transform=ax.transAxes, fontsize=10,
                color=PALETTE["slate"], va="center")
        ax.text(0.43, yi, val, transform=ax.transAxes, fontsize=10.5,
                fontweight="semibold", color=PALETTE["charcoal"],
                va="center", ha="right")
        if ref is not None:
            ax.text(0.46, yi, f"(MF: {ref})", transform=ax.transAxes,
                    fontsize=8, color=PALETTE["silver"], va="center")
    for i, (name, val, ref) in enumerate(right):
        yi = y - i * dy
        ax.text(0.55, yi, name, transform=ax.transAxes, fontsize=10,
                color=PALETTE["slate"], va="center")
        ax.text(0.92, yi, val, transform=ax.transAxes, fontsize=10.5,
                fontweight="semibold", color=PALETTE["charcoal"],
                va="center", ha="right")
        if ref is not None:
            ax.text(0.95, yi, f"({ref})", transform=ax.transAxes,
                    fontsize=8, color=PALETTE["silver"], va="center")
    # Regime badge
    regime_colors = {
        "subcritical": PALETTE["subcritical"],
        "slightly_subcritical": PALETTE["ocean"],
        "near_critical": PALETTE["positive"],
        "slightly_supercritical": PALETTE["amber"],
        "supercritical": PALETTE["supercritical"],
    }
    bc = regime_colors.get(regime, PALETTE["slate"])
    badge = mpatches.FancyBboxPatch(
        (0.2, 0.04), 0.6, 0.10, boxstyle="round,pad=0.02",
        facecolor=bc, edgecolor="none", alpha=0.15,
        transform=ax.transAxes)
    ax.add_patch(badge)
    rl = regime.replace("_", " ").title() if isinstance(regime, str) else "Unknown"
    ax.text(0.5, 0.09, rl, transform=ax.transAxes,
            ha="center", va="center", fontsize=12, fontweight="bold", color=bc)


def _raincloud_half_violin(ax, data, position, color, width=0.4, side="left"):
    """Half-violin for raincloud plots."""
    from scipy.stats import gaussian_kde
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) < 3:
        return
    try:
        kde = gaussian_kde(data, bw_method=0.3)
    except Exception:
        return
    y_range = np.linspace(data.min() - 0.1 * np.ptp(data),
                          data.max() + 0.1 * np.ptp(data), 100)
    density = kde(y_range)
    density = density / density.max() * width
    if side == "left":
        ax.fill_betweenx(y_range, position - density, position,
                         color=color, alpha=0.3, linewidth=0)
        ax.plot(position - density, y_range, color=color, linewidth=1.2, alpha=0.6)
    else:
        ax.fill_betweenx(y_range, position, position + density,
                         color=color, alpha=0.3, linewidth=0)
        ax.plot(position + density, y_range, color=color, linewidth=1.2, alpha=0.6)



# =========================================================================
# 1. Full criticality panel (6 subplots)
# =========================================================================

def plot_criticality_panel(
    catalog, results, title="Criticality Analysis",
    figsize=(16, 13), save_path=None,
):
    """6-panel criticality figure: distributions, scaling, collapse, branching, summary."""
    setup_style()
    fig = plt.figure(figsize=figsize, facecolor="white")
    gs = gridspec.GridSpec(3, 2, hspace=0.42, wspace=0.32,
                           left=0.07, right=0.97, top=0.92, bottom=0.06)

    # A: Size distribution
    ax = fig.add_subplot(gs[0, 0])
    _panel_label(ax, "A")
    _plot_powerlaw_fit(ax, catalog.sizes, results.get("tau"),
                       "Avalanche size  $S$", "$P(S)$",
                       "Size distribution", PALETTE["deep_blue"])

    # B: Duration distribution
    ax = fig.add_subplot(gs[0, 1])
    _panel_label(ax, "B")
    _plot_powerlaw_fit(ax, catalog.durations, results.get("alpha"),
                       "Duration  $D$ (bins)", "$P(D)$",
                       "Duration distribution", PALETTE["rose"])

    # C: Size-duration scaling
    ax = fig.add_subplot(gs[1, 0])
    _panel_label(ax, "C")
    scaling = results.get("scaling", {})
    ud = scaling.get("unique_durations", np.array([]))
    ms = scaling.get("mean_sizes", np.array([]))
    gamma = scaling.get("gamma", np.nan)
    if len(ud) > 0:
        ax.scatter(ud, ms, s=65, color=PALETTE["amber"],
                   edgecolors=PALETTE["charcoal"], linewidth=0.8,
                   zorder=3, alpha=0.85)
        if not np.isnan(gamma):
            d_fit = np.logspace(np.log10(ud.min()), np.log10(ud.max()), 100)
            s_fit = np.exp(scaling.get("intercept", 0)) * d_fit ** gamma
            ax.plot(d_fit, s_fit, "-", color=PALETTE["charcoal"], linewidth=2.2,
                    label=f'$\\gamma = {gamma:.2f}$  ($R^2 = {scaling.get("r_squared", 0):.3f}$)')
            s_mf = np.exp(scaling.get("intercept", 0)) * d_fit ** 2
            ax.plot(d_fit, s_mf, ":", color=PALETTE["reference"], linewidth=1.5,
                    label="Mean-field $\\gamma = 2$", alpha=0.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Duration  $D$"); ax.set_ylabel("$\\langle S \\rangle (D)$")
    ax.set_title("Size\u2013duration scaling")
    ax.legend(fontsize=9, loc="upper left")

    # D: Shape collapse
    ax = fig.add_subplot(gs[1, 1])
    _panel_label(ax, "D")
    collapse = results.get("shape_collapse", results.get("collapse_optimization", {}))
    if isinstance(collapse, dict) and "best_collapse" in collapse and collapse["best_collapse"]:
        _plot_shape_collapse(ax, collapse["best_collapse"],
                             gamma_label=collapse.get("gamma_optimal", np.nan))
    elif isinstance(collapse, dict) and "profiles" in collapse:
        _plot_shape_collapse(ax, collapse,
                             gamma_label=collapse.get("gamma_used", np.nan))
    else:
        ax.text(0.5, 0.5, "Insufficient duration range\nfor shape collapse",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11, color=PALETTE["slate"], style="italic")
    ax.set_title("Shape collapse")

    # E: Branching ratio distribution
    ax = fig.add_subplot(gs[2, 0])
    _panel_label(ax, "E")
    branching = results.get("branching_conventional", results.get("branching", {}))
    ratios = branching.get("ratios", np.array([]))
    if len(ratios) > 0:
        ratios_c = ratios[np.isfinite(ratios)]
        ax.hist(ratios_c, bins=60, density=True, color=PALETTE["teal"],
                alpha=0.65, edgecolor="white", linewidth=0.6)
        sigma = branching.get("sigma", np.nan)
        if not np.isnan(sigma):
            ax.axvline(sigma, color=PALETTE["deep_blue"], linewidth=2.5,
                       label=f"$\\sigma = {sigma:.3f}$", zorder=4)
        ax.axvline(1.0, color=PALETTE["critical"], linewidth=1.8, linestyle="--",
                   alpha=0.65, label="Critical ($\\sigma = 1$)")
        xlim = ax.get_xlim()
        ax.axvspan(xlim[0], 1.0, alpha=0.03, color=PALETTE["subcritical"])
        ax.axvspan(1.0, xlim[1], alpha=0.03, color=PALETTE["supercritical"])
        ax.legend(fontsize=9)
    ax.set_xlabel("Branching ratio  $\\sigma_t$"); ax.set_ylabel("Density")
    ax.set_title("Branching ratio distribution")

    # F: Summary card
    ax = fig.add_subplot(gs[2, 1])
    _panel_label(ax, "F")
    ax.axis("off")
    _plot_summary_card(ax, results, catalog)

    fig.suptitle(title, fontsize=17, fontweight="bold",
                 color=PALETTE["charcoal"], y=0.97)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 2. Method comparison
# =========================================================================

def plot_method_comparison(
    catalog_graph, catalog_classic, results_graph, results_classic,
    figsize=(16, 10), save_path=None,
):
    """4-panel comparison: graph-based vs classic detection."""
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    methods = [
        ("Graph-based", catalog_graph, results_graph, PALETTE["graph"]),
        ("Classic", catalog_classic, results_classic, PALETTE["classic"]),
    ]

    # A: Size distributions
    ax = axes[0, 0]; _panel_label(ax, "A")
    for name, cat, res, color in methods:
        if cat.n_avalanches == 0: continue
        c, p = logbin_histogram(cat.sizes, 20)
        if len(c) > 0:
            ax.scatter(c, p, s=45, color=color, alpha=0.75,
                       edgecolors="white", linewidth=1,
                       label=f"{name} ($n={cat.n_avalanches}$)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Size $S$"); ax.set_ylabel("$P(S)$")
    ax.set_title("Size distributions"); ax.legend(fontsize=9)

    # B: Duration distributions
    ax = axes[0, 1]; _panel_label(ax, "B")
    for name, cat, res, color in methods:
        if cat.n_avalanches == 0: continue
        c, p = logbin_histogram(cat.durations, 15)
        if len(c) > 0:
            ax.scatter(c, p, s=45, color=color, alpha=0.75,
                       edgecolors="white", linewidth=1, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Duration $D$"); ax.set_ylabel("$P(D)$")
    ax.set_title("Duration distributions"); ax.legend(fontsize=9)

    # C: Size-duration scaling
    ax = axes[1, 0]; _panel_label(ax, "C")
    for name, cat, res, color in methods:
        if isinstance(res, dict) and "error" not in res:
            s = res.get("scaling", {})
            ud = s.get("unique_durations", np.array([]))
            ms = s.get("mean_sizes", np.array([]))
            g = s.get("gamma", np.nan)
            if len(ud) > 0:
                ax.scatter(ud, ms, s=40, color=color, alpha=0.7,
                           edgecolors="white", linewidth=1)
                if not np.isnan(g):
                    df = np.logspace(np.log10(ud.min()), np.log10(ud.max()), 50)
                    sf = np.exp(s.get("intercept", 0)) * df ** g
                    ax.plot(df, sf, "--", color=color, linewidth=2,
                            label=f"{name}: $\\gamma={g:.2f}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Duration $D$"); ax.set_ylabel("$\\langle S \\rangle(D)$")
    ax.set_title("Size\u2013duration scaling"); ax.legend(fontsize=9)

    # D: Summary table
    ax = axes[1, 1]; _panel_label(ax, "D")
    ax.axis("off")
    row_labels = ["$N$ avalanches", "$\\tau$", "$\\alpha$",
                  "$\\gamma$", "$\\sigma$", "$\\kappa$"]
    def _vals(res, cat):
        if isinstance(res, dict) and "error" in res:
            return [f"{cat.n_avalanches}"] + ["---"] * 5
        t = res.get("tau", PowerLawFit(np.nan))
        a = res.get("alpha", PowerLawFit(np.nan))
        s = res.get("scaling", {"gamma": np.nan})
        b = res.get("branching_conventional", res.get("branching", {"sigma": np.nan}))
        k = res.get("kappa", np.nan)
        return [
            f"{cat.n_avalanches}",
            f"{t.exponent:.3f}" if isinstance(t, PowerLawFit) and not np.isnan(t.exponent) else "---",
            f"{a.exponent:.3f}" if isinstance(a, PowerLawFit) and not np.isnan(a.exponent) else "---",
            f"{s.get('gamma', np.nan):.3f}" if not np.isnan(s.get('gamma', np.nan)) else "---",
            f"{b.get('sigma', np.nan):.3f}" if not np.isnan(b.get('sigma', np.nan)) else "---",
            f"{k:.3f}" if not np.isnan(k) else "---",
        ]
    vg = _vals(results_graph, catalog_graph)
    vc = _vals(results_classic, catalog_classic)
    table = ax.table(
        cellText=[[r, g, c] for r, g, c in zip(row_labels, vg, vc)],
        colLabels=["Metric", "Graph-based", "Classic"],
        loc="center", cellLoc="center")
    table.auto_set_font_size(False); table.set_fontsize(10.5); table.scale(1, 1.8)
    for j in range(3):
        table[0, j].set_facecolor(PALETTE["charcoal"])
        table[0, j].set_text_props(color="white", fontweight="bold")
    # Alternating row colors
    for i in range(1, len(row_labels) + 1):
        for j in range(3):
            if i % 2 == 0:
                table[i, j].set_facecolor(PALETTE["snow"])
    ax.set_title("Method comparison", pad=20)

    fig.suptitle("Graph-Based vs Classic Avalanche Detection",
                 fontsize=15, fontweight="bold", color=PALETTE["charcoal"])
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 3. Threshold sensitivity landscape
# =========================================================================

def plot_sensitivity(
    sensitivity_results, event_type="above_threshold",
    figsize=(16, 12), save_path=None,
):
    """4-panel threshold sensitivity: exponents, sigma, counts, KS."""
    setup_style()
    data = sensitivity_results.get(event_type, {})
    thresholds = data.get("thresholds", np.array([]))
    if len(thresholds) == 0:
        return None

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)

    # A: Exponents
    ax = axes[0, 0]; _panel_label(ax, "A")
    valid_t = ~np.isnan(data["tau"])
    valid_a = ~np.isnan(data["alpha"])
    ax.plot(thresholds[valid_t], data["tau"][valid_t], "o-",
            color=PALETTE["deep_blue"], markersize=5, label="$\\tau$ (size)")
    ax.plot(thresholds[valid_a], data["alpha"][valid_a], "s-",
            color=PALETTE["rose"], markersize=5, label="$\\alpha$ (duration)")
    ax.axhline(1.5, color=PALETTE["deep_blue"], linestyle=":", alpha=0.3, label="MF $\\tau = 3/2$")
    ax.axhline(2.0, color=PALETTE["rose"], linestyle=":", alpha=0.3, label="MF $\\alpha = 2$")
    ax.set_ylabel("Exponent"); ax.set_title("Power-law exponents"); ax.legend(fontsize=8)

    # B: Branching ratio
    ax = axes[0, 1]; _panel_label(ax, "B")
    valid = ~np.isnan(data["sigma"])
    ax.plot(thresholds[valid], data["sigma"][valid], "o-",
            color=PALETTE["teal"], markersize=5)
    ax.axhline(1.0, color=PALETTE["critical"], linestyle="--", linewidth=2,
               alpha=0.65, label="$\\sigma = 1$")
    ax.fill_between(thresholds, 0.95, 1.05, color=PALETTE["critical"], alpha=0.06)
    opt = data.get("optimal_threshold", np.nan)
    if not np.isnan(opt):
        ax.axvline(opt, color=PALETTE["amber"], linewidth=2, linestyle=":",
                   label=f"Optimal $z = {opt:.2f}$")
    ax.set_ylabel("$\\sigma$"); ax.set_title("Branching ratio"); ax.legend(fontsize=8)

    # C: Avalanche count
    ax = axes[1, 0]; _panel_label(ax, "C")
    ax.fill_between(thresholds, 0, data["n_avalanches"],
                    color=PALETTE["deep_blue"], alpha=0.15)
    ax.plot(thresholds, data["n_avalanches"], "o-", color=PALETTE["deep_blue"],
            markersize=5)
    ax2 = ax.twinx()
    ax2.plot(thresholds, data["frac_active"] * 100, "s--",
             color=PALETTE["amber"], alpha=0.7, markersize=4)
    ax2.set_ylabel("% active events", color=PALETTE["amber"], fontsize=10)
    ax2.tick_params(axis="y", labelcolor=PALETTE["amber"])
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(PALETTE["amber"])
    ax.set_xlabel("Threshold (z-score)"); ax.set_ylabel("$N$ avalanches")
    ax.set_title("Avalanche count & activity")

    # D: KS statistics
    ax = axes[1, 1]; _panel_label(ax, "D")
    valid_ks = ~np.isnan(data["ks_size"])
    valid_kd = ~np.isnan(data["ks_duration"])
    ax.plot(thresholds[valid_ks], data["ks_size"][valid_ks], "o-",
            color=PALETTE["deep_blue"], markersize=5, label="KS (size)")
    ax.plot(thresholds[valid_kd], data["ks_duration"][valid_kd], "s-",
            color=PALETTE["rose"], markersize=5, label="KS (duration)")
    ax.axhline(0.1, color=PALETTE["positive"], linestyle=":", alpha=0.4,
               label="Good fit (KS < 0.1)")
    ax.set_xlabel("Threshold (z-score)"); ax.set_ylabel("KS statistic")
    ax.set_title("Goodness of fit"); ax.legend(fontsize=8)

    fig.suptitle(f"Threshold Sensitivity ({event_type.replace('_', ' ').title()})",
                 fontsize=15, fontweight="bold", color=PALETTE["charcoal"])
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig



# =========================================================================
# 4. Group comparison (raincloud plots)
# =========================================================================

def plot_group_comparison(
    comparison_results, group_names=("Controls", "Patients"),
    metrics=None, figsize=None, save_path=None,
):
    """Raincloud plots for group comparison of criticality metrics.

    Combines half-violin (distribution shape), box plot (quartiles),
    and individual data points (raw data).
    """
    setup_style()
    if metrics is None:
        metrics = [k for k, v in comparison_results.items()
                   if isinstance(v, dict) and "group1_values" in v]
    if len(metrics) == 0:
        return None

    n = len(metrics)
    if figsize is None:
        figsize = (max(4 * n, 10), 7)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1: axes = [axes]

    colors = [PALETTE["group1"], PALETTE["group2"]]

    for idx, (ax, metric) in enumerate(zip(axes, metrics)):
        _panel_label(ax, chr(65 + idx))
        data = comparison_results[metric]
        v1 = np.asarray(data["group1_values"], dtype=float)
        v2 = np.asarray(data["group2_values"], dtype=float)

        # Half-violins
        _raincloud_half_violin(ax, v1, 1, colors[0], width=0.35, side="left")
        _raincloud_half_violin(ax, v2, 2, colors[1], width=0.35, side="left")

        # Box plots (narrow)
        bp = ax.boxplot([v1[np.isfinite(v1)], v2[np.isfinite(v2)]],
                        positions=[1.15, 2.15], widths=0.18,
                        patch_artist=True, showfliers=False)
        for b, c in zip(bp["boxes"], colors):
            b.set_facecolor(c); b.set_alpha(0.4); b.set_edgecolor(c)
        for w in bp["whiskers"]: w.set_color(PALETTE["slate"]); w.set_linewidth(1)
        for cap in bp["caps"]: cap.set_color(PALETTE["slate"])
        for m in bp["medians"]: m.set_color(PALETTE["charcoal"]); m.set_linewidth(2)

        # Individual points with jitter
        rng = np.random.default_rng(42)
        for vals, pos, c in [(v1, 1.32, colors[0]), (v2, 2.32, colors[1])]:
            vals_f = vals[np.isfinite(vals)]
            jitter = rng.normal(0, 0.03, len(vals_f))
            ax.scatter(pos + jitter, vals_f, s=28, color=c, alpha=0.7,
                       edgecolors="white", linewidth=0.5, zorder=3)

        ax.set_xticks([1.15, 2.15])
        ax.set_xticklabels(group_names, fontsize=10)
        ax.set_xlim(0.3, 2.8)

        # Metric-specific formatting
        label = metric.replace("_", " ")
        ax.set_ylabel(label, fontsize=11)

        # Reference lines
        if metric in ("sigma_conv", "sigma_mr"):
            ax.axhline(1.0, color=PALETTE["critical"], linestyle="--", alpha=0.4, linewidth=1.2)
        elif metric == "kappa":
            ax.axhline(1.0, color=PALETTE["critical"], linestyle="--", alpha=0.4, linewidth=1.2)

        # Significance annotation
        p = data.get("mann_whitney_p", np.nan)
        d = data.get("cohens_d", np.nan)
        if not np.isnan(p):
            sig = ("***" if p < 0.001 else "**" if p < 0.01
                   else "*" if p < 0.05 else "n.s.")
            d_str = f"$d = {d:+.2f}$" if not np.isnan(d) else ""
            all_vals = np.concatenate([v1[np.isfinite(v1)], v2[np.isfinite(v2)]])
            if len(all_vals) > 0:
                ymax = np.max(all_vals) + 0.1 * np.ptp(all_vals)
                _significance_bracket(ax, 1.15, 2.15, ymax, p, h=0.02 * np.ptp(all_vals))
            title_str = f"{label}\n$p = {p:.3f}$ {sig}   {d_str}"
            ax.set_title(title_str, fontsize=10, pad=12)
        else:
            ax.set_title(label, fontsize=11)

    fig.suptitle(f"{group_names[0]} vs {group_names[1]}: Criticality Metrics",
                 fontsize=14, fontweight="bold", color=PALETTE["charcoal"])
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 5. Criticality spectrum (sigma-kappa plane)
# =========================================================================

def plot_criticality_spectrum(
    profiles, group_key="group", figsize=(12, 9), save_path=None,
):
    """Map subjects onto subcritical-critical-supercritical spectrum.

    X: branching ratio sigma (or MR m_hat). Y: DCC kappa.
    Points colored by group if group_key is found in profiles.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)

    sigmas, kappas, labels, groups = [], [], [], []
    for p in profiles:
        s = p.get("sigma_mr", p.get("sigma_conv", np.nan))
        k = p.get("kappa", np.nan)
        if not np.isnan(s) and not np.isnan(k):
            sigmas.append(s)
            kappas.append(k)
            labels.append(p.get("subject_id", ""))
            groups.append(p.get(group_key, "unknown"))

    if len(sigmas) == 0:
        return None

    sigmas = np.array(sigmas)
    kappas = np.array(kappas)
    unique_groups = sorted(set(groups))

    # Background zones
    s_range = max(sigmas.max() - sigmas.min(), 0.3)
    k_range = max(kappas.max() - kappas.min(), 1.0)
    ax.axvspan(sigmas.min() - 0.1 * s_range, 0.97, alpha=0.04,
               color=PALETTE["subcritical"])
    ax.axvspan(1.03, sigmas.max() + 0.1 * s_range, alpha=0.04,
               color=PALETTE["supercritical"])
    ax.axvspan(0.97, 1.03, alpha=0.04, color=PALETTE["positive"])

    # Zone labels
    ax.text(0.02, 0.98, "Subcritical", transform=ax.transAxes,
            fontsize=11, color=PALETTE["subcritical"], alpha=0.5,
            va="top", fontweight="bold")
    ax.text(0.98, 0.98, "Supercritical", transform=ax.transAxes,
            fontsize=11, color=PALETTE["supercritical"], alpha=0.5,
            va="top", ha="right", fontweight="bold")

    # Group-colored scatter
    group_colors = [PALETTE["group1"], PALETTE["group2"], PALETTE["amber"],
                    PALETTE["teal"], PALETTE["rose"]]
    for gi, g in enumerate(unique_groups):
        mask = [grp == g for grp in groups]
        c = group_colors[gi % len(group_colors)]
        ax.scatter(sigmas[mask], kappas[mask], s=110, color=c,
                   edgecolors="white", linewidth=1.5, zorder=3, alpha=0.85,
                   label=g.replace("_", " ").title())

    # Labels
    for s, k, lab in zip(sigmas, kappas, labels):
        ax.annotate(lab, (s, k), fontsize=7.5, alpha=0.6,
                    xytext=(6, 4), textcoords="offset points",
                    color=PALETTE["slate"])

    # Critical point
    ax.plot(1, 1, "*", color=PALETTE["critical"], markersize=22, zorder=5,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate("Critical point\n($\\sigma = 1, \\kappa = 1$)",
                xy=(1, 1), xytext=(1.02, 0.5 * kappas.max()),
                fontsize=9, color=PALETTE["critical"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["critical"],
                                lw=1.2, connectionstyle="arc3,rad=0.15"),
                fontweight="bold")

    ax.set_xlabel("Branching ratio  $\\sigma$ (or $\\hat{m}$)", fontsize=12)
    ax.set_ylabel("DCC  $\\kappa$", fontsize=12)
    ax.set_title("Subject Criticality Spectrum", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper left")

    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 6. Avalanche raster
# =========================================================================

def plot_avalanche_raster(
    timeseries, catalog, threshold_value=1.0,
    time_range=None, max_avalanches_colored=20,
    figsize=(18, 8), save_path=None,
):
    """Spatiotemporal raster of suprathreshold activity with avalanche coloring.

    Top panel: number of active parcels per time bin.
    Bottom panel: raster (parcels x time) with each avalanche in a distinct color.
    """
    setup_style()
    N, T = timeseries.shape
    if time_range is None:
        t0, t1 = 0, min(T, 300)
    else:
        t0, t1 = time_range

    ts_slice = timeseries[:, t0:t1]
    active = (ts_slice > threshold_value).astype(float)

    fig, (ax_top, ax_main) = plt.subplots(
        2, 1, figsize=figsize, height_ratios=[1, 4],
        sharex=True, gridspec_kw={"hspace": 0.05})

    # Top: activity count per time bin
    n_active = active.sum(axis=0)
    ax_top.fill_between(np.arange(t0, t1), 0, n_active,
                        color=PALETTE["deep_blue"], alpha=0.3)
    ax_top.plot(np.arange(t0, t1), n_active, color=PALETTE["deep_blue"],
                linewidth=1.2)
    ax_top.set_ylabel("$N_{\\mathrm{active}}$", fontsize=10)
    ax_top.set_title(f"Spatiotemporal Avalanche Raster  "
                     f"(z > {threshold_value:.1f}, TRs {t0}\u2013{t1})",
                     fontsize=13, fontweight="bold", color=PALETTE["charcoal"])
    _panel_label(ax_top, "A", x=-0.04)

    # Bottom: raster with avalanche coloring
    # Base: gray for suprathreshold, white for subthreshold
    raster = np.full((N, t1 - t0, 3), 1.0)
    for i in range(N):
        for t in range(t1 - t0):
            if active[i, t] > 0:
                raster[i, t] = [0.85, 0.85, 0.85]  # light gray

    # Color avalanches
    cmap = plt.cm.tab20
    colored = 0
    for ai, aval in enumerate(catalog.avalanches):
        if colored >= max_avalanches_colored:
            break
        c = np.array(cmap(ai % 20)[:3])
        has_visible = False
        for step_i, nodes_at_step in enumerate(aval.active_nodes_per_step):
            time_idx = aval.t_start + step_i
            if t0 <= time_idx < t1:
                nodes = np.atleast_1d(nodes_at_step)
                for node in nodes:
                    raster[int(node), time_idx - t0] = c
                if len(nodes) > 0:
                    has_visible = True
        if has_visible:
            colored += 1

    ax_main.imshow(raster, aspect="auto", interpolation="nearest",
                   extent=[t0, t1, N, 0])
    ax_main.set_xlabel("Time (TR)", fontsize=11)
    ax_main.set_ylabel("Parcel index", fontsize=11)
    _panel_label(ax_main, "B", x=-0.04)

    # Legend
    if colored > 0:
        handles = [mpatches.Patch(facecolor=cmap(i % 20), label=f"Aval. {i+1}")
                   for i in range(min(8, colored))]
        if colored > 8:
            handles.append(mpatches.Patch(facecolor=PALETTE["silver"],
                                          label=f"+{colored - 8} more"))
        ax_main.legend(handles=handles, loc="upper right", fontsize=7.5,
                       ncol=2, framealpha=0.9)

    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 7. ATM heatmap
# =========================================================================

def plot_atm_heatmap(
    atm_matrix, sc_matrix=None, module_labels=None,
    figsize=(14, 6), save_path=None,
):
    """Avalanche transition matrix heatmap, optionally with SC comparison.

    If module_labels provided, parcels are reordered by module for block
    structure visualization.
    """
    setup_style()
    n_panels = 2 if sc_matrix is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1: axes = [axes]

    # Reorder by module
    if module_labels is not None:
        order = np.argsort(module_labels)
        atm_sorted = atm_matrix[np.ix_(order, order)]
        if sc_matrix is not None:
            sc_sorted = sc_matrix[np.ix_(order, order)]
        # Module boundaries
        labels_sorted = np.array(module_labels)[order]
        boundaries = np.where(np.diff(labels_sorted) != 0)[0] + 0.5
    else:
        atm_sorted = atm_matrix
        sc_sorted = sc_matrix if sc_matrix is not None else None
        boundaries = []

    # ATM
    ax = axes[0]; _panel_label(ax, "A")
    vmax = np.percentile(atm_sorted[atm_sorted > 0], 95) if np.any(atm_sorted > 0) else 1
    im = ax.imshow(atm_sorted, cmap=CMAP_SEQUENTIAL, aspect="equal",
                   interpolation="nearest", vmin=0, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label("Transition probability", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    for b in boundaries:
        ax.axhline(b, color="white", linewidth=0.8, alpha=0.7)
        ax.axvline(b, color="white", linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Target parcel"); ax.set_ylabel("Source parcel")
    ax.set_title("Avalanche Transition Matrix", fontweight="bold")

    # SC
    if sc_matrix is not None:
        ax = axes[1]; _panel_label(ax, "B")
        sc_plot = np.log1p(sc_sorted) if sc_sorted is not None else np.zeros_like(atm_sorted)
        vmax_sc = np.percentile(sc_plot[sc_plot > 0], 95) if np.any(sc_plot > 0) else 1
        im2 = ax.imshow(sc_plot, cmap=CMAP_WARM, aspect="equal",
                        interpolation="nearest", vmin=0, vmax=vmax_sc)
        cbar2 = plt.colorbar(im2, ax=ax, pad=0.02, shrink=0.85)
        cbar2.set_label("log(1 + SC weight)", fontsize=9)
        cbar2.ax.tick_params(labelsize=8)
        for b in boundaries:
            ax.axhline(b, color="white", linewidth=0.8, alpha=0.7)
            ax.axvline(b, color="white", linewidth=0.8, alpha=0.7)
        ax.set_xlabel("Target parcel"); ax.set_ylabel("Source parcel")
        ax.set_title("Structural Connectivity", fontweight="bold")

    fig.suptitle("Transition Matrix & Structural Connectivity",
                 fontsize=14, fontweight="bold", color=PALETTE["charcoal"], y=1.02)
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 8. ATM network graph
# =========================================================================

def plot_atm_network(
    atm_matrix, coords, top_k=100, node_sizes=None,
    module_labels=None, figsize=(10, 10), save_path=None,
):
    """Top-k strongest ATM transitions as a brain network graph (2D projection)."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)

    N = atm_matrix.shape[0]
    if coords.shape[1] >= 2:
        x, y = coords[:, 0], coords[:, 1]
    else:
        x = np.arange(N); y = np.zeros(N)

    # Get top-k transitions
    atm_flat = atm_matrix.copy()
    np.fill_diagonal(atm_flat, 0)
    flat_idx = np.argsort(atm_flat.ravel())[::-1][:top_k]
    rows, cols = np.unravel_index(flat_idx, atm_flat.shape)
    weights = atm_flat[rows, cols]
    weights = weights[weights > 0]
    rows = rows[:len(weights)]; cols = cols[:len(weights)]

    if len(weights) == 0:
        ax.text(0.5, 0.5, "No transitions found", transform=ax.transAxes,
                ha="center", fontsize=14, color=PALETTE["slate"])
        return fig

    # Normalize weights for line width and alpha
    w_norm = weights / weights.max()

    # Draw edges
    for i, (r, c, w) in enumerate(zip(rows, cols, w_norm)):
        ax.plot([x[r], x[c]], [y[r], y[c]],
                color=PALETTE["deep_blue"], alpha=0.1 + 0.6 * w,
                linewidth=0.5 + 3 * w, zorder=1)

    # Node colors by module
    if module_labels is not None:
        cmap = plt.cm.Set2
        unique_mods = sorted(set(module_labels))
        node_colors = [cmap(module_labels[i] / max(1, len(unique_mods) - 1))
                       for i in range(N)]
    else:
        node_colors = [PALETTE["ocean"]] * N

    # Node sizes by out-degree in ATM
    if node_sizes is None:
        node_sizes = 30 + 200 * (atm_matrix.sum(axis=1) / max(1, atm_matrix.sum(axis=1).max()))

    ax.scatter(x, y, s=node_sizes, c=node_colors, edgecolors="white",
               linewidth=1.2, zorder=3, alpha=0.9)

    ax.set_xlabel("MNI X (mm)"); ax.set_ylabel("MNI Y (mm)")
    ax.set_title(f"ATM Network (top {len(weights)} transitions)",
                 fontsize=13, fontweight="bold", color=PALETTE["charcoal"])
    ax.set_aspect("equal")
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig



# =========================================================================
# 9. Surrogate comparison
# =========================================================================

def plot_surrogate_comparison(
    surrogate_results, figsize=(16, 10), save_path=None,
):
    """Statistical comparison of real data vs surrogate distributions.

    Shows each surrogate type as a column, with rows for different metrics.
    Real value shown as red line against surrogate distribution.

    Parameters
    ----------
    surrogate_results : dict
        Output from surrogate_criticality_test(). Expected structure:
        {surrogate_type: {"real": {metric: value},
                          "surrogates": {metric: [values]},
                          "p_values": {metric: p},
                          "z_scores": {metric: z}}}
    """
    setup_style()
    surr_types = [k for k in surrogate_results.keys()
                  if isinstance(surrogate_results[k], dict)
                  and "real" in surrogate_results[k]]
    if len(surr_types) == 0:
        return None

    # Determine metrics to plot
    first = surrogate_results[surr_types[0]]
    metrics = [m for m in first.get("surrogates", {}).keys()
               if isinstance(first["surrogates"][m], (list, np.ndarray))
               and len(first["surrogates"][m]) > 0]
    if len(metrics) == 0:
        return None

    n_rows = min(len(metrics), 5)
    n_cols = len(surr_types)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)

    surr_colors = [PALETTE["surrogate"], PALETTE["sky"],
                   PALETTE["mint"], PALETTE["peach"]]

    for col, stype in enumerate(surr_types):
        sdata = surrogate_results[stype]
        real_vals = sdata.get("real", {})
        surr_vals = sdata.get("surrogates", {})
        p_vals = sdata.get("p_values", {})
        z_vals = sdata.get("z_scores", {})
        sc = surr_colors[col % len(surr_colors)]

        for row, metric in enumerate(metrics[:n_rows]):
            ax = axes[row, col]
            if col == 0:
                _panel_label(ax, chr(65 + row), x=-0.12)

            s_dist = np.asarray(surr_vals.get(metric, []), dtype=float)
            s_dist = s_dist[np.isfinite(s_dist)]
            real = real_vals.get(metric, np.nan)

            if len(s_dist) > 2:
                ax.hist(s_dist, bins=25, density=True, color=sc,
                        alpha=0.5, edgecolor="white", linewidth=0.5)
                # KDE overlay
                try:
                    from scipy.stats import gaussian_kde
                    kde = gaussian_kde(s_dist, bw_method=0.3)
                    x_range = np.linspace(s_dist.min(), s_dist.max(), 100)
                    ax.plot(x_range, kde(x_range), color=sc, linewidth=1.8)
                except Exception:
                    pass

            if not np.isnan(real):
                ax.axvline(real, color=PALETTE["coral"], linewidth=2.5,
                           linestyle="-", zorder=4, label="Real data")

            # p-value and z-score annotation
            p = p_vals.get(metric, np.nan)
            z = z_vals.get(metric, np.nan)
            info = []
            if not np.isnan(p): info.append(f"$p = {p:.3f}$")
            if not np.isnan(z): info.append(f"$z = {z:.1f}$")
            if info:
                sig_color = (PALETTE["positive"] if not np.isnan(p) and p < 0.05
                             else PALETTE["slate"])
                ax.text(0.97, 0.95, "\n".join(info), transform=ax.transAxes,
                        ha="right", va="top", fontsize=8.5, color=sig_color,
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec=sig_color, alpha=0.8))

            if row == 0:
                name = stype.replace("_", " ").title()
                ax.set_title(name, fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(metric.replace("_", " "), fontsize=10)
            if row == n_rows - 1:
                ax.set_xlabel("Value")
            if row == 0 and col == 0:
                ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Surrogate Testing: Real Data vs Null Distributions",
                 fontsize=14, fontweight="bold", color=PALETTE["charcoal"])
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 10. x_min sensitivity
# =========================================================================

def plot_xmin_sensitivity(
    xmin_results, quantity_name="size", figsize=(12, 8), save_path=None,
):
    """Exponent and KS statistic vs x_min for power-law fitting robustness.

    Parameters
    ----------
    xmin_results : dict
        Output from sensitivity_xmin(). Keys: x_min_values, exponents,
        ks_values, optimal_x_min, n_tail.
    """
    setup_style()
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize, sharex=True,
                                         gridspec_kw={"hspace": 0.12})

    xmins = xmin_results.get("x_min_values", np.array([]))
    exponents = xmin_results.get("exponents", np.array([]))
    ks_vals = xmin_results.get("ks_values", np.array([]))
    n_tail = xmin_results.get("n_tail", np.array([]))
    opt = xmin_results.get("optimal_x_min", np.nan)

    if len(xmins) == 0:
        return None

    # A: Exponent vs x_min
    _panel_label(ax1, "A")
    ax1.plot(xmins, exponents, "o-", color=PALETTE["deep_blue"],
             markersize=5, linewidth=1.5)
    if not np.isnan(opt):
        idx = np.argmin(np.abs(xmins - opt))
        ax1.axvline(opt, color=PALETTE["amber"], linewidth=2, linestyle=":",
                    alpha=0.7, label=f"Optimal $x_{{\\min}} = {opt}$")
        ax1.scatter([opt], [exponents[idx]], s=120, color=PALETTE["amber"],
                    edgecolors=PALETTE["charcoal"], linewidth=1.5, zorder=5,
                    marker="D")
    # Stability band: +/- 1 std of exponent
    exp_mean = np.mean(exponents)
    exp_std = np.std(exponents)
    ax1.axhspan(exp_mean - exp_std, exp_mean + exp_std,
                color=PALETTE["deep_blue"], alpha=0.06)
    ax1.axhline(exp_mean, color=PALETTE["deep_blue"], linestyle="--",
                alpha=0.3, linewidth=1)
    ax1.set_ylabel(f"Exponent ($\\tau$ or $\\alpha$)")
    ax1.set_title(f"$x_{{\\min}}$ Sensitivity Analysis ({quantity_name.title()})",
                  fontsize=13, fontweight="bold", color=PALETTE["charcoal"])
    ax1.legend(fontsize=9)

    # B: KS statistic vs x_min
    _panel_label(ax2, "B")
    ax2.plot(xmins, ks_vals, "s-", color=PALETTE["rose"],
             markersize=5, linewidth=1.5)
    ax2.axhline(0.1, color=PALETTE["positive"], linestyle=":",
                alpha=0.5, linewidth=1.2, label="Good fit (KS < 0.1)")
    if not np.isnan(opt):
        ax2.axvline(opt, color=PALETTE["amber"], linewidth=2,
                    linestyle=":", alpha=0.7)
    ax2.set_ylabel("KS statistic")
    ax2.legend(fontsize=9)

    # C: Tail size vs x_min
    _panel_label(ax3, "C")
    if len(n_tail) == len(xmins):
        ax3.fill_between(xmins, 0, n_tail, color=PALETTE["teal"], alpha=0.2)
        ax3.plot(xmins, n_tail, "o-", color=PALETTE["teal"],
                 markersize=4, linewidth=1.5)
        ax3.axhline(50, color=PALETTE["slate"], linestyle=":",
                    alpha=0.5, linewidth=1, label="$n_{\\mathrm{tail}} = 50$ (minimum)")
        if not np.isnan(opt):
            ax3.axvline(opt, color=PALETTE["amber"], linewidth=2,
                        linestyle=":", alpha=0.7)
        ax3.set_ylabel("$n_{\\mathrm{tail}}$")
        ax3.legend(fontsize=9)
    ax3.set_xlabel("$x_{\\min}$")

    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 11. Shape collapse optimization landscape
# =========================================================================

def plot_shape_collapse_landscape(
    gamma_values, collapse_errors, gamma_optimal=None,
    collapse_profiles=None, figsize=(14, 6), save_path=None,
):
    """Gamma optimization error landscape with optional best collapse.

    Parameters
    ----------
    gamma_values : array
        Range of gamma values tested.
    collapse_errors : array
        Collapse error at each gamma.
    gamma_optimal : float, optional
        Optimal gamma value.
    collapse_profiles : dict, optional
        Best collapse profiles {D: array} at gamma_optimal.
    """
    setup_style()
    n_panels = 2 if collapse_profiles else 1
    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1: axes = [axes]

    # A: Error landscape
    ax = axes[0]; _panel_label(ax, "A")
    ax.fill_between(gamma_values, 0, collapse_errors,
                    color=PALETTE["deep_blue"], alpha=0.1)
    ax.plot(gamma_values, collapse_errors, "-", color=PALETTE["deep_blue"],
            linewidth=2.2)
    if gamma_optimal is not None:
        idx = np.argmin(np.abs(gamma_values - gamma_optimal))
        ax.scatter([gamma_optimal], [collapse_errors[idx]], s=120,
                   color=PALETTE["amber"], edgecolors=PALETTE["charcoal"],
                   linewidth=1.5, zorder=5, marker="*")
        ax.axvline(gamma_optimal, color=PALETTE["amber"], linewidth=1.5,
                   linestyle=":", alpha=0.7,
                   label=f"$\\gamma_{{\\mathrm{{opt}}}} = {gamma_optimal:.3f}$")
    # Mean-field reference
    ax.axvline(2.0, color=PALETTE["reference"], linewidth=1.5,
               linestyle="--", alpha=0.5, label="MF $\\gamma = 2$")
    ax.set_xlabel("$\\gamma$"); ax.set_ylabel("Collapse error")
    ax.set_title("Shape Collapse Optimization", fontweight="bold")
    ax.legend(fontsize=9)

    # B: Best collapse profiles
    if collapse_profiles and n_panels > 1:
        ax = axes[1]; _panel_label(ax, "B")
        cmap = plt.cm.viridis
        sorted_d = sorted(collapse_profiles.keys())
        n = len(sorted_d)
        rescaled_t = np.linspace(0, 1, len(list(collapse_profiles.values())[0]))
        for i, D in enumerate(sorted_d):
            c = cmap(i / max(1, n - 1))
            ax.plot(rescaled_t, collapse_profiles[D], color=c,
                    linewidth=2, alpha=0.8)
        # Colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap,
                                    norm=Normalize(vmin=min(sorted_d), vmax=max(sorted_d)))
        cbar = plt.colorbar(sm, ax=ax, pad=0.02, aspect=30, shrink=0.85)
        cbar.set_label("Duration $D$", fontsize=9)
        ax.set_xlabel("Rescaled time  $t/T$")
        ax.set_ylabel("$T^{1-\\gamma} \\cdot s(t, T)$")
        ax.set_title(f"Best Collapse ($\\gamma = {gamma_optimal:.3f}$)",
                     fontweight="bold")

    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 12. Distribution comparison (Vuong test)
# =========================================================================

def plot_distribution_comparison(
    data, fits_dict, figsize=(14, 8), save_path=None,
):
    """Compare multiple candidate distributions against power-law fit.

    Parameters
    ----------
    data : array
        Avalanche sizes or durations.
    fits_dict : dict
        {dist_name: {"exponent": float, "loglik": float, "vuong_R": float,
                      "vuong_p": float, "preferred": str}}
    """
    setup_style()
    fig, (ax_data, ax_vuong) = plt.subplots(1, 2, figsize=figsize)

    # A: Data with all distribution fits overlaid
    _panel_label(ax_data, "A")
    data = np.asarray(data, dtype=float)
    centers, pdf = logbin_histogram(data, n_bins=30)
    if len(centers) > 0:
        ax_data.scatter(centers, pdf, s=60, color=PALETTE["charcoal"],
                        edgecolors="white", linewidth=1.2, zorder=3,
                        alpha=0.8, label="Data")

    dist_colors = [PALETTE["deep_blue"], PALETTE["rose"], PALETTE["teal"],
                   PALETTE["amber"], PALETTE["ocean"]]
    for i, (dname, dfit) in enumerate(fits_dict.items()):
        c = dist_colors[i % len(dist_colors)]
        # Simple power-law overlay for visualization
        if "exponent" in dfit and not np.isnan(dfit["exponent"]) and len(centers) > 0:
            x_fit = np.logspace(np.log10(centers[0]), np.log10(centers[-1]), 80)
            y_fit = pdf[0] * (x_fit / centers[0]) ** (-dfit["exponent"])
            ls = "-" if dfit.get("preferred", "") == dname else "--"
            ax_data.plot(x_fit, y_fit, ls, color=c, linewidth=1.8,
                        alpha=0.7, label=f"{dname} ($\\alpha = {dfit['exponent']:.2f}$)")

    ax_data.set_xscale("log"); ax_data.set_yscale("log")
    ax_data.set_xlabel("Value"); ax_data.set_ylabel("$P(x)$")
    ax_data.set_title("Distribution Fits", fontweight="bold")
    ax_data.legend(fontsize=8.5)

    # B: Vuong test results (horizontal bar chart)
    _panel_label(ax_vuong, "B")
    names = list(fits_dict.keys())
    R_vals = [fits_dict[n].get("vuong_R", 0) for n in names]
    p_vals = [fits_dict[n].get("vuong_p", 1) for n in names]

    y_pos = np.arange(len(names))
    colors_bar = [PALETTE["positive"] if R > 0 else PALETTE["negative"]
                  for R in R_vals]
    alphas = [0.8 if p < 0.05 else 0.35 for p in p_vals]

    bars = ax_vuong.barh(y_pos, R_vals, color=colors_bar, alpha=1.0,
                         edgecolor="white", linewidth=0.8, height=0.5)
    for bar, a in zip(bars, alphas):
        bar.set_alpha(a)

    ax_vuong.set_yticks(y_pos)
    ax_vuong.set_yticklabels(names, fontsize=10)
    ax_vuong.axvline(0, color=PALETTE["charcoal"], linewidth=1.2, alpha=0.5)
    ax_vuong.set_xlabel("Vuong $R$ (> 0: power-law preferred)", fontsize=10)
    ax_vuong.set_title("Vuong Likelihood Ratio Tests", fontweight="bold")

    # Annotations
    for i, (R, p) in enumerate(zip(R_vals, p_vals)):
        sig = ("***" if p < 0.001 else "**" if p < 0.01
               else "*" if p < 0.05 else "n.s.")
        ax_vuong.text(R + 0.05 * np.sign(R), i,
                      f"$p = {p:.3f}$ {sig}", va="center", fontsize=8.5,
                      color=PALETTE["charcoal"])

    # Legend
    handles = [
        mpatches.Patch(facecolor=PALETTE["positive"], alpha=0.8, label="PL preferred"),
        mpatches.Patch(facecolor=PALETTE["negative"], alpha=0.8, label="Alternative preferred"),
        mpatches.Patch(facecolor=PALETTE["slate"], alpha=0.35, label="Not significant"),
    ]
    ax_vuong.legend(handles=handles, fontsize=8, loc="lower right")

    fig.suptitle("Distribution Comparison", fontsize=14, fontweight="bold",
                 color=PALETTE["charcoal"])
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 13. Exponent relation triangle
# =========================================================================

def plot_exponent_relation(
    tau, alpha, gamma_fit, gamma_pred=None, gamma_collapse=None,
    tau_ci=None, alpha_ci=None, figsize=(10, 8), save_path=None,
):
    """Visualize consistency of tau-alpha-gamma exponent relation.

    Shows: (a) gamma comparison (3 estimates), (b) exponent space with
    crackling noise relation constraint.

    Parameters
    ----------
    tau, alpha, gamma_fit : float
        Estimated exponents.
    gamma_pred : float, optional
        Predicted gamma = (alpha-1)/(tau-1).
    gamma_collapse : float, optional
        Gamma from shape collapse optimization.
    """
    setup_style()
    fig, (ax_bar, ax_plane) = plt.subplots(1, 2, figsize=figsize)

    # A: Gamma comparison bar chart
    _panel_label(ax_bar, "A")
    labels, values, colors = [], [], []
    if not np.isnan(gamma_fit):
        labels.append("$\\gamma_{\\mathrm{fit}}$\n(scaling)")
        values.append(gamma_fit); colors.append(PALETTE["amber"])
    if gamma_pred is not None and not np.isnan(gamma_pred):
        labels.append("$\\gamma_{\\mathrm{pred}}$\n(exponent rel.)")
        values.append(gamma_pred); colors.append(PALETTE["deep_blue"])
    if gamma_collapse is not None and not np.isnan(gamma_collapse):
        labels.append("$\\gamma_{\\mathrm{collapse}}$\n(shape opt.)")
        values.append(gamma_collapse); colors.append(PALETTE["teal"])

    if len(values) > 0:
        x_pos = np.arange(len(values))
        bars = ax_bar.bar(x_pos, values, color=colors, width=0.5,
                          edgecolor="white", linewidth=1.5, alpha=0.8)
        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(labels, fontsize=10)
        ax_bar.axhline(2.0, color=PALETTE["reference"], linestyle="--",
                       linewidth=1.5, alpha=0.5, label="MF $\\gamma = 2$")
        # Tolerance band around mean
        mean_g = np.mean(values)
        ax_bar.axhspan(mean_g * 0.9, mean_g * 1.1,
                       color=PALETTE["positive"], alpha=0.08,
                       label="$\\pm 10\\%$ band")
        ax_bar.set_ylabel("$\\gamma$")
        ax_bar.legend(fontsize=8.5)

        # Consistency check
        spread = (max(values) - min(values)) / mean_g if mean_g > 0 else 0
        if spread < 0.10:
            verdict = "Consistent ($< 10\\%$)"
            v_color = PALETTE["positive"]
        elif spread < 0.20:
            verdict = "Marginal ($10\\text{-}20\\%$)"
            v_color = PALETTE["amber"]
        else:
            verdict = f"Inconsistent (${spread*100:.0f}\\%$)"
            v_color = PALETTE["negative"]
        ax_bar.set_title(f"Three $\\gamma$ estimates: {verdict}",
                         fontsize=11, fontweight="bold", color=v_color)
    else:
        ax_bar.text(0.5, 0.5, "Insufficient data", transform=ax_bar.transAxes,
                    ha="center", fontsize=12, color=PALETTE["slate"])

    # B: tau-alpha plane with crackling noise constraint
    _panel_label(ax_plane, "B")
    tau_range = np.linspace(1.1, 3.0, 100)
    # gamma = (alpha-1)/(tau-1) => alpha = gamma*(tau-1) + 1
    for g, c, ls in [(1.5, PALETTE["sky"], ":"),
                      (2.0, PALETTE["reference"], "--"),
                      (2.5, PALETTE["peach"], ":")]:
        alpha_line = g * (tau_range - 1) + 1
        ax_plane.plot(tau_range, alpha_line, ls, color=c, linewidth=1.5,
                      alpha=0.5, label=f"$\\gamma = {g}$")

    # Actual point
    if not np.isnan(tau) and not np.isnan(alpha):
        ax_plane.scatter([tau], [alpha], s=180, color=PALETTE["coral"],
                         edgecolors=PALETTE["charcoal"], linewidth=2,
                         zorder=5, marker="*")
        ax_plane.annotate(f"($\\tau = {tau:.2f}$, $\\alpha = {alpha:.2f}$)",
                          xy=(tau, alpha),
                          xytext=(tau + 0.15, alpha + 0.15),
                          fontsize=9, fontweight="bold", color=PALETTE["coral"],
                          arrowprops=dict(arrowstyle="->", color=PALETTE["coral"]))

    # Mean-field point
    ax_plane.scatter([1.5], [2.0], s=120, color=PALETTE["reference"],
                     edgecolors=PALETTE["charcoal"], linewidth=1.5,
                     zorder=4, marker="D", label="MF ($\\tau = 3/2, \\alpha = 2$)")

    ax_plane.set_xlabel("$\\tau$ (size exponent)")
    ax_plane.set_ylabel("$\\alpha$ (duration exponent)")
    ax_plane.set_title("Exponent Space & Crackling Noise Relation",
                       fontsize=11, fontweight="bold")
    ax_plane.legend(fontsize=8, loc="upper left")
    ax_plane.set_xlim(1.0, 3.2); ax_plane.set_ylim(1.0, 4.0)

    fig.suptitle("Exponent Relation Consistency",
                 fontsize=14, fontweight="bold", color=PALETTE["charcoal"])
    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig



# =========================================================================
# 14. Branching ratio timecourse
# =========================================================================

def plot_branching_timecourse(
    catalog, window_size=20, step=5,
    figsize=(16, 6), save_path=None,
):
    """Temporal evolution of branching ratio using sliding window.

    Computes sigma in sliding windows across avalanches, revealing
    temporal dynamics of excitation-inhibition balance.

    Parameters
    ----------
    catalog : AvalancheCatalog
        Detected avalanches (must have active_nodes_per_step).
    window_size : int
        Number of avalanches per window.
    step : int
        Step between windows.
    """
    setup_style()
    fig, (ax_sigma, ax_size) = plt.subplots(2, 1, figsize=figsize,
                                              sharex=True,
                                              gridspec_kw={"hspace": 0.08,
                                                           "height_ratios": [3, 1]})

    # Compute per-avalanche sigma
    aval_sigmas = []
    aval_times = []
    for aval in catalog.avalanches:
        profile = aval.temporal_profile
        if len(profile) > 1:
            ratios = []
            for t in range(len(profile) - 1):
                if profile[t] > 0:
                    ratios.append(profile[t + 1] / profile[t])
            if ratios:
                aval_sigmas.append(np.mean(ratios))
                aval_times.append(aval.t_start)

    aval_sigmas = np.array(aval_sigmas)
    aval_times = np.array(aval_times)

    if len(aval_sigmas) < window_size:
        fig.text(0.5, 0.5, f"Need at least {window_size} avalanches\n"
                 f"(have {len(aval_sigmas)})",
                 ha="center", va="center", fontsize=14, color=PALETTE["slate"])
        return fig

    # Sliding window
    win_centers = []
    win_means = []
    win_ci_low = []
    win_ci_high = []

    for start in range(0, len(aval_sigmas) - window_size + 1, step):
        end = start + window_size
        window = aval_sigmas[start:end]
        win_centers.append(np.mean(aval_times[start:end]))
        win_means.append(np.mean(window))
        sem = np.std(window) / np.sqrt(len(window))
        win_ci_low.append(np.mean(window) - 1.96 * sem)
        win_ci_high.append(np.mean(window) + 1.96 * sem)

    win_centers = np.array(win_centers)
    win_means = np.array(win_means)
    win_ci_low = np.array(win_ci_low)
    win_ci_high = np.array(win_ci_high)

    # A: Sigma timecourse
    _panel_label(ax_sigma, "A")
    ax_sigma.fill_between(win_centers, win_ci_low, win_ci_high,
                          color=PALETTE["teal"], alpha=0.15)
    ax_sigma.plot(win_centers, win_means, "-", color=PALETTE["teal"],
                  linewidth=2.2)
    ax_sigma.scatter(aval_times, aval_sigmas, s=12, color=PALETTE["teal"],
                     alpha=0.2, zorder=1)

    ax_sigma.axhline(1.0, color=PALETTE["critical"], linewidth=1.8,
                     linestyle="--", alpha=0.6, label="Critical ($\\sigma = 1$)")
    global_sigma = np.mean(aval_sigmas)
    ax_sigma.axhline(global_sigma, color=PALETTE["deep_blue"], linewidth=1.5,
                     linestyle=":", alpha=0.5,
                     label=f"Global $\\sigma = {global_sigma:.3f}$")

    # Shade zones
    ylim = ax_sigma.get_ylim()
    ax_sigma.axhspan(ylim[0], 1.0, alpha=0.02, color=PALETTE["subcritical"])
    ax_sigma.axhspan(1.0, ylim[1], alpha=0.02, color=PALETTE["supercritical"])

    ax_sigma.set_ylabel("Branching ratio $\\sigma$", fontsize=11)
    ax_sigma.set_title("Branching Ratio Timecourse  "
                       f"(window = {window_size} avalanches, step = {step})",
                       fontsize=13, fontweight="bold", color=PALETTE["charcoal"])
    ax_sigma.legend(fontsize=9)

    # B: Avalanche size over time (context)
    _panel_label(ax_size, "B")
    sizes = catalog.sizes[:len(aval_times)]
    ax_size.bar(aval_times, sizes, width=max(1, (aval_times[-1] - aval_times[0]) / len(aval_times) * 0.8),
                color=PALETTE["deep_blue"], alpha=0.4, edgecolor="none")
    ax_size.set_xlabel("Time (TR)")
    ax_size.set_ylabel("Size $S$", fontsize=10)
    ax_size.set_yscale("log")

    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 15. Criticality radar / spider chart
# =========================================================================

def plot_criticality_radar(
    profiles, metric_keys=None, metric_labels=None,
    reference_values=None, figsize=(9, 9), save_path=None,
):
    """Spider/radar chart for multi-metric criticality profile.

    Each axis is a criticality metric, normalized to [0, 1] where
    1 = critical. Multiple subjects can be overlaid.

    Parameters
    ----------
    profiles : list of dict
        Each dict: {metric_key: value, "subject_id": str, "group": str}.
    metric_keys : list of str, optional
        Metrics to include on radar.
    reference_values : dict, optional
        Critical-point reference for each metric (used for normalization).
    """
    setup_style()

    if metric_keys is None:
        metric_keys = ["sigma_conv", "sigma_mr", "tau", "alpha", "gamma", "kappa"]
    if metric_labels is None:
        metric_labels = {
            "sigma_conv": "$\\sigma$",
            "sigma_mr": "$\\hat{m}$ (MR)",
            "tau": "$\\tau$",
            "alpha": "$\\alpha$",
            "gamma": "$\\gamma$",
            "kappa": "$\\kappa$",
        }
    if reference_values is None:
        reference_values = {
            "sigma_conv": 1.0, "sigma_mr": 1.0,
            "tau": 1.5, "alpha": 2.0, "gamma": 2.0, "kappa": 1.0,
        }

    # Filter to available metrics
    avail_keys = [k for k in metric_keys
                  if any(k in p for p in profiles)]
    if len(avail_keys) < 3:
        warnings.warn("Need at least 3 metrics for radar chart.")
        return None

    N_metrics = len(avail_keys)
    angles = np.linspace(0, 2 * np.pi, N_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Axis labels
    labels = [metric_labels.get(k, k) for k in avail_keys]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)

    # Normalize: distance from critical point (0 = at critical, 1 = far)
    # Invert so 1 = at critical
    group_colors = [PALETTE["group1"], PALETTE["group2"], PALETTE["amber"],
                    PALETTE["teal"], PALETTE["rose"]]
    unique_groups = sorted(set(p.get("group", "unknown") for p in profiles))

    for pi, p in enumerate(profiles):
        values = []
        for k in avail_keys:
            v = p.get(k, np.nan)
            ref = reference_values.get(k, 1.0)
            if np.isnan(v) or ref == 0:
                values.append(0)
            else:
                # Closeness to critical: 1 - |v - ref| / ref, clipped [0, 1]
                closeness = max(0, min(1, 1 - abs(v - ref) / max(abs(ref), 0.01)))
                values.append(closeness)
        values += values[:1]  # close polygon

        group = p.get("group", "unknown")
        gi = unique_groups.index(group) if group in unique_groups else 0
        c = group_colors[gi % len(group_colors)]

        ax.fill(angles, values, alpha=0.08, color=c)
        ax.plot(angles, values, "o-", color=c, linewidth=1.8, markersize=5,
                alpha=0.6, label=p.get("subject_id", f"Subject {pi+1}"))

    # Critical reference (perfect circle at 1)
    ref_vals = [1.0] * N_metrics + [1.0]
    ax.plot(angles, ref_vals, "--", color=PALETTE["critical"],
            linewidth=2, alpha=0.4, label="Critical")

    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8,
                       color=PALETTE["slate"])

    # Only show legend if manageable number of subjects
    if len(profiles) <= 12:
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)

    ax.set_title("Criticality Profile (Radar)\n"
                 "1.0 = at critical point",
                 fontsize=13, fontweight="bold", color=PALETTE["charcoal"],
                 pad=30)

    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 16. Subject dashboard (compact single-subject summary)
# =========================================================================

def plot_subject_dashboard(
    catalog, results, subject_id="", atm_result=None, atm_sc=None,
    figsize=(18, 10), save_path=None,
):
    """Compact single-subject dashboard: 8-panel summary.

    Layout:
        Row 1: [Size dist] [Duration dist] [Scaling] [Summary card]
        Row 2: [Branching hist] [Branching timecourse] [ATM snippet] [Regime badge]
    """
    setup_style()
    fig = plt.figure(figsize=figsize, facecolor="white")
    gs = gridspec.GridSpec(2, 4, hspace=0.4, wspace=0.35,
                           left=0.05, right=0.98, top=0.90, bottom=0.06)

    # Row 1
    ax = fig.add_subplot(gs[0, 0]); _panel_label(ax, "A")
    _plot_powerlaw_fit(ax, catalog.sizes, results.get("tau"),
                       "$S$", "$P(S)$", "Size dist.", PALETTE["deep_blue"])

    ax = fig.add_subplot(gs[0, 1]); _panel_label(ax, "B")
    _plot_powerlaw_fit(ax, catalog.durations, results.get("alpha"),
                       "$D$", "$P(D)$", "Duration dist.", PALETTE["rose"])

    ax = fig.add_subplot(gs[0, 2]); _panel_label(ax, "C")
    scaling = results.get("scaling", {})
    ud = scaling.get("unique_durations", np.array([]))
    ms = scaling.get("mean_sizes", np.array([]))
    gamma = scaling.get("gamma", np.nan)
    if len(ud) > 0:
        ax.scatter(ud, ms, s=40, color=PALETTE["amber"],
                   edgecolors=PALETTE["charcoal"], linewidth=0.6, alpha=0.8)
        if not np.isnan(gamma):
            df = np.logspace(np.log10(ud.min()), np.log10(ud.max()), 50)
            sf = np.exp(scaling.get("intercept", 0)) * df ** gamma
            ax.plot(df, sf, "-", color=PALETTE["charcoal"], linewidth=1.8,
                    label=f"$\\gamma = {gamma:.2f}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$D$"); ax.set_ylabel("$\\langle S \\rangle$")
    ax.set_title("Scaling"); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[0, 3]); _panel_label(ax, "D")
    ax.axis("off")
    _plot_summary_card(ax, results, catalog)

    # Row 2
    ax = fig.add_subplot(gs[1, 0]); _panel_label(ax, "E")
    branching = results.get("branching_conventional", results.get("branching", {}))
    ratios = branching.get("ratios", np.array([]))
    if len(ratios) > 0:
        r_clean = ratios[np.isfinite(ratios)]
        ax.hist(r_clean, bins=40, density=True, color=PALETTE["teal"],
                alpha=0.6, edgecolor="white", linewidth=0.5)
        sigma = branching.get("sigma", np.nan)
        if not np.isnan(sigma):
            ax.axvline(sigma, color=PALETTE["deep_blue"], linewidth=2)
        ax.axvline(1.0, color=PALETTE["critical"], linewidth=1.5,
                   linestyle="--", alpha=0.5)
    ax.set_xlabel("$\\sigma_t$"); ax.set_ylabel("Density")
    ax.set_title("Branching dist.")

    # Branching timecourse (simplified)
    ax = fig.add_subplot(gs[1, 1:3]); _panel_label(ax, "F")
    aval_sigmas = []
    aval_times_list = []
    for aval in catalog.avalanches:
        profile = aval.temporal_profile
        if len(profile) > 1:
            rs = [profile[t+1] / profile[t] for t in range(len(profile)-1)
                  if profile[t] > 0]
            if rs:
                aval_sigmas.append(np.mean(rs))
                aval_times_list.append(aval.t_start)
    if len(aval_sigmas) > 5:
        aval_sigmas = np.array(aval_sigmas)
        aval_times_arr = np.array(aval_times_list)
        ax.scatter(aval_times_arr, aval_sigmas, s=15, color=PALETTE["teal"],
                   alpha=0.4, edgecolors="none")
        # Rolling mean
        if len(aval_sigmas) > 10:
            win = min(10, len(aval_sigmas) // 3)
            rm = np.convolve(aval_sigmas, np.ones(win)/win, mode="valid")
            rm_t = aval_times_arr[win//2:win//2+len(rm)]
            ax.plot(rm_t, rm, color=PALETTE["deep_blue"], linewidth=2)
        ax.axhline(1.0, color=PALETTE["critical"], linewidth=1.5,
                   linestyle="--", alpha=0.5)
    ax.set_xlabel("Time (TR)"); ax.set_ylabel("$\\sigma$")
    ax.set_title("Branching timecourse")

    # Mini regime badge
    ax = fig.add_subplot(gs[1, 3]); _panel_label(ax, "G")
    ax.axis("off")
    regime = results.get("ei_ratio", {}).get("regime", "unknown")
    regime_colors = {
        "subcritical": PALETTE["subcritical"],
        "slightly_subcritical": PALETTE["ocean"],
        "near_critical": PALETTE["positive"],
        "slightly_supercritical": PALETTE["amber"],
        "supercritical": PALETTE["supercritical"],
    }
    bc = regime_colors.get(regime, PALETTE["slate"])
    circle = plt.Circle((0.5, 0.55), 0.35, transform=ax.transAxes,
                         color=bc, alpha=0.15)
    ax.add_patch(circle)
    rl = regime.replace("_", " ").title() if isinstance(regime, str) else "Unknown"
    ax.text(0.5, 0.55, rl, transform=ax.transAxes, ha="center", va="center",
            fontsize=13, fontweight="bold", color=bc)
    # ATM-SC info
    if atm_sc is not None:
        r_val = atm_sc.get("r", np.nan)
        p_val = atm_sc.get("p_value", np.nan)
        if not np.isnan(r_val):
            ax.text(0.5, 0.15, f"ATM-SC $r = {r_val:.3f}$\n$p = {p_val:.2e}$",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=9, color=PALETTE["slate"])

    title = f"Subject Dashboard \u2014 {subject_id}" if subject_id else "Subject Dashboard"
    fig.suptitle(title, fontsize=15, fontweight="bold",
                 color=PALETTE["charcoal"], y=0.96)
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig


# =========================================================================
# 17. Correlation heatmap across subjects
# =========================================================================

def plot_correlation_heatmap(
    profiles, metric_keys=None, method="spearman",
    figsize=(10, 9), save_path=None,
):
    """Correlation matrix of criticality metrics across subjects.

    Parameters
    ----------
    profiles : list of dict
        Subject profiles with metric values.
    metric_keys : list of str, optional
        Which metrics to include.
    method : str
        "spearman" or "pearson".
    """
    setup_style()
    if metric_keys is None:
        metric_keys = ["n_avalanches", "tau", "alpha", "gamma",
                       "sigma_conv", "sigma_mr", "kappa"]

    # Build data matrix
    avail = [k for k in metric_keys
             if any(k in p for p in profiles)]
    if len(avail) < 2:
        return None

    data = np.full((len(profiles), len(avail)), np.nan)
    for i, p in enumerate(profiles):
        for j, k in enumerate(avail):
            data[i, j] = p.get(k, np.nan)

    # Remove metrics with all NaN
    valid_cols = ~np.all(np.isnan(data), axis=0)
    data = data[:, valid_cols]
    avail = [a for a, v in zip(avail, valid_cols) if v]

    if data.shape[1] < 2:
        return None

    # Compute correlation matrix
    from scipy import stats
    n = data.shape[1]
    corr = np.full((n, n), np.nan)
    pvals = np.full((n, n), np.nan)

    for i in range(n):
        for j in range(n):
            valid = np.isfinite(data[:, i]) & np.isfinite(data[:, j])
            if valid.sum() >= 3:
                if method == "spearman":
                    r, p = stats.spearmanr(data[valid, i], data[valid, j])
                else:
                    r, p = stats.pearsonr(data[valid, i], data[valid, j])
                corr[i, j] = r
                pvals[i, j] = p

    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    corr_masked = np.ma.array(corr, mask=mask)

    im = ax.imshow(corr_masked, cmap=CMAP_DIVERGING, vmin=-1, vmax=1,
                   aspect="equal", interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax, pad=0.02, shrink=0.85, aspect=30)
    method_label = "Spearman" if method == "spearman" else "Pearson"
    cbar.set_label(f"{method_label} $r$", fontsize=10)

    # Labels
    labels_fmt = {
        "n_avalanches": "$N_{\\mathrm{aval}}$",
        "tau": "$\\tau$", "alpha": "$\\alpha$",
        "gamma": "$\\gamma$", "sigma_conv": "$\\sigma$",
        "sigma_mr": "$\\hat{m}$", "kappa": "$\\kappa$",
    }
    tick_labels = [labels_fmt.get(k, k) for k in avail]
    ax.set_xticks(range(n))
    ax.set_xticklabels(tick_labels, fontsize=11, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(tick_labels, fontsize=11)

    # Annotate with r values and significance
    for i in range(n):
        for j in range(n):
            if not mask[i, j] and not np.isnan(corr[i, j]):
                p = pvals[i, j]
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                color = "white" if abs(corr[i, j]) > 0.6 else PALETTE["charcoal"]
                ax.text(j, i, f"{corr[i, j]:.2f}\n{sig}",
                        ha="center", va="center", fontsize=9, color=color,
                        fontweight="bold" if sig else "normal")

    ax.set_title(f"Metric Correlations ({method_label}, $n = {len(profiles)}$)",
                 fontsize=14, fontweight="bold", color=PALETTE["charcoal"], pad=15)

    plt.tight_layout()
    if save_path: fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    return fig
