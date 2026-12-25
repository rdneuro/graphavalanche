"""Figures.

Every function returns the matplotlib figure. With ``save_path`` the figure is written at 600 dpi
and its caption goes to a text file with the same name. Panels carry only a letter; what they
show is in the caption. The style is applied inside each function and the global matplotlib
settings are left alone.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy import special, stats

from .criticality import compute_branching_ratio
from .detection import zscore
from .powerlaw import PowerLawFit

INK, MUTED, GRID = "#1f2933", "#6b7785", "#dde3e8"
BLUE, RED, TEAL, GOLD, PURPLE = "#23608c", "#c2452d", "#1d8a7a", "#d08a14", "#6d4c94"
GROUPS = (BLUE, RED, GOLD, TEAL, PURPLE)
SEQUENTIAL = LinearSegmentedColormap.from_list("ga_seq", ["#f4f7f9", "#8fb8d0", "#23608c", "#0b2239"])
DIVERGING = LinearSegmentedColormap.from_list(
    "ga_div", ["#23608c", "#a9c8dc", "#f7f7f5", "#e8b09f", "#c2452d"])
STYLE = {
    "figure.dpi": 110, "savefig.dpi": 600, "font.size": 10, "font.family": "sans-serif",
    "font.sans-serif": ["Aptos", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.8, "pdf.fonttype": 42,
}
LABELS = {
    "n_avalanches": "Avalanches", "tau": r"$\tau$", "alpha": r"$\alpha$", "gamma": r"$\gamma$",
    "gamma_fit": r"$\gamma$ (scaling)", "gamma_pred": r"$\gamma$ (predicted)",
    "gamma_collapse": r"$\gamma$ (collapse)", "sigma": r"$\sigma$", "sigma_conv": r"$\sigma$",
    "sigma_pooled": r"$\sigma$ (pooled)", "sigma_mr": r"$\hat{m}$", "kappa": r"$\kappa$",
    "dcc": "DCC", "collapse_quality": "Collapse error", "ei_proxy": r"$\sigma - 1$",
    "atm_entropy": "ATM entropy (bits)", "max_size": "Largest size",
    "tau_doubly_truncated": r"$\tau$ (truncated)", "alpha_doubly_truncated": r"$\alpha$ (truncated)",
}
SURROGATE_NAMES = {"phase_shuffled": "Phase", "multivariate_phase": "Multivariate phase",
                   "iaaft": "IAAFT", "circular_shift": "Circular shift"}


def _styled(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return function(*args, **kwargs)
    return wrapper


def _finish(fig, save_path, caption):
    _log_ticks(*[ax for ax in fig.axes if ax.axison])
    fig.caption = " ".join(caption.split())
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        path.with_suffix(".txt").write_text(fig.caption + "\n", encoding="utf-8")
    return fig


def _letters(axes):
    for letter, ax in zip("ABCDEFGHIJKL", axes):
        ax.annotate(letter, (0, 1), (-34, 8), xycoords="axes fraction",
                    textcoords="offset points", fontsize=14, fontweight="bold", va="bottom")


def _label(key):
    return LABELS.get(key, key.replace("_", " ").capitalize())


def _empty(ax, text):
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=MUTED)


def _p(p):
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"


def _log_ticks(*axes):
    """Readable ticks on logarithmic axes, also when they span less than two decades."""
    for ax in axes:
        for axis, scale, limits in ((ax.xaxis, ax.get_xscale(), ax.get_xlim()),
                                    (ax.yaxis, ax.get_yscale(), ax.get_ylim())):
            if scale != "log":
                continue
            axis.set_minor_formatter(NullFormatter())
            if limits[1] / limits[0] < 60:
                axis.set_major_locator(LogLocator(10, subs=(1, 2, 5)))
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _get(p, key):
    """A scalar from a profile, accepting the old name of the scaling exponent."""
    v = p.get(key, p.get("gamma_fit") if key == "gamma" else np.nan)
    return np.nan if v is None else float(v)


def logbin_histogram(data, n_bins: int = 20):
    """Probability per integer in logarithmic bins. Returns bin centers and probabilities."""
    x = np.asarray(data, float)
    x = x[x > 0]
    if len(x) == 0:
        return np.array([]), np.array([])
    lo, hi = int(x.min()), int(x.max())
    edges = np.unique(np.round(np.geomspace(lo, hi + 1, n_bins + 1)).astype(int))
    if len(edges) < 2:
        return np.array([float(lo)]), np.array([1.0])
    counts, _ = np.histogram(x, edges - 0.5)
    width = np.diff(edges)                                       # integers in each bin
    keep = counts > 0
    centers = np.sqrt(edges[:-1] * (edges[1:] - 1.0))
    return centers[keep], (counts / (len(x) * width))[keep]


# -- pieces shared by several figures --------------------------------------------------------

def _distribution(ax, data, fit, symbol, exponent, color):
    x, p = logbin_histogram(data)
    if len(x) == 0:
        return _empty(ax, "No avalanches")
    ax.scatter(x, p, s=26, color=color, alpha=0.85, lw=0, zorder=3)
    if isinstance(fit, PowerLawFit) and np.isfinite(fit.exponent):
        top = fit.x_max if np.isfinite(fit.x_max) else np.max(data)
        k = np.geomspace(fit.x_min, max(top, fit.x_min + 1), 100)
        if np.isfinite(fit.x_max):
            norm = np.sum(np.arange(fit.x_min, fit.x_max + 1) ** -fit.exponent)
        else:
            norm = special.zeta(fit.exponent, fit.x_min)
        share = fit.n_tail / np.sum(np.asarray(data) > 0)
        ax.plot(k, share * k ** -fit.exponent / norm, color=INK, zorder=4,
                label=rf"${exponent} = {fit.exponent:.2f}$")
        ax.axvline(fit.x_min, color=MUTED, lw=0.8, ls=":")
        ax.legend(loc="upper right")
    ax.set(xscale="log", yscale="log", xlabel=symbol[0], ylabel=symbol[1])


def _scaling(ax, scaling, color=GOLD, name=None, reference=True):
    d, s, g = scaling["unique_durations"], scaling["mean_sizes"], scaling["gamma"]
    if len(d) == 0:
        return _empty(ax, "No durations in range")
    ax.scatter(d, s, s=26, color=color, alpha=0.85, lw=0, zorder=3)
    if np.isfinite(g):
        x = np.geomspace(d.min(), d.max(), 50)
        label = rf"$\gamma = {g:.2f}$" if name is None else rf"{name}, $\gamma = {g:.2f}$"
        ax.plot(x, np.exp(scaling["intercept"]) * x ** g, color=INK if reference else color,
                label=label)
        ax.legend(loc="upper left")
    ax.set(xscale="log", yscale="log", xlabel="Duration $D$ (frames)", ylabel=r"$\langle S \rangle$")


def _collapse(fig, ax, best, colorbar=True):
    if not best or not best.get("profiles"):
        return _empty(ax, "Too few durations\nfor a collapse")
    d = sorted(best["profiles"])
    norm = Normalize(min(d), max(d))
    for k in d:
        ax.plot(best["rescaled_time"], best["profiles"][k], color=plt.cm.viridis(norm(k)), lw=1.3)
    if colorbar:
        bar = fig.colorbar(plt.cm.ScalarMappable(norm, "viridis"), ax=ax, pad=0.02)
        bar.set_label("Duration $D$")
        bar.outline.set_visible(False)
    ax.set(xlabel="Relative time $t/D$", ylabel=r"$s(t, D)\, D^{1-\gamma}$", ylim=(0, None))


def _decay(ax, mr):
    if not mr or len(mr["autocorr"]) == 0 or not np.isfinite(mr["m_hat"]):
        return _empty(ax, "No time series given")
    ax.axhline(0, color=GRID, lw=1)
    ax.scatter(mr["lags"], mr["autocorr"], s=26, color=TEAL, lw=0, zorder=3)
    k = np.linspace(mr["lags"][0], mr["lags"][-1], 100)
    ax.plot(k, mr["b"] * mr["m_hat"] ** k, color=INK, label=rf"$\hat{{m}} = {mr['m_hat']:.3f}$")
    ax.set(xlabel="Lag $k$ (frames)", ylabel="$r_k$")
    ax.legend(loc="upper right")


def _gammas(ax, observed, predicted, collapse):
    values = [observed, predicted, collapse]
    ax.axhline(2, color=MUTED, lw=1, ls=":")
    ax.scatter(range(3), values, s=70, color=[GOLD, BLUE, TEAL], zorder=3)
    for i, v in enumerate(values):
        if np.isfinite(v):
            ax.annotate(f"{v:.2f}", (i, v), (9, 0), textcoords="offset points", va="center")
    ax.set(xlim=(-0.5, 2.7), ylabel=r"$\gamma$")
    ax.set_xticks(range(3), ["Scaling", "Predicted", "Collapse"])


def _table(ax, rows, header):
    ax.axis("off")
    t = ax.table(rows, colLabels=header, loc="center", cellLoc="right", edges="horizontal")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.6)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_text_props(color=INK, weight="bold" if r == 0 else "normal",
                            ha="left" if c == 0 else "right")


def _summary(results, catalog):
    if "error" in results:
        return [["Avalanches", f"{catalog.n_avalanches}"]]
    b, mr = results["branching_conventional"], results.get("branching_mr", {})
    pairs = [("Avalanches", catalog.n_avalanches, "d"), (r"$\tau$", results["tau"].exponent, ".2f"),
             (r"$\alpha$", results["alpha"].exponent, ".2f"),
             (r"$\gamma$", results["scaling"]["gamma"], ".2f"), ("DCC", results["dcc"], ".2f"),
             (r"$\kappa$", results["kappa"], ".2f"), (r"$\sigma$", b["sigma"], ".3f"),
             (r"$\hat{m}$", mr.get("m_corrected", np.nan), ".3f")]
    return [[k, format(v, f) if np.isfinite(v) else "-"] for k, v, f in pairs]


# -- 1 to 3: one recording -------------------------------------------------------------------

@_styled
def plot_criticality_panel(catalog, results, collapse=None, figsize=(13, 7.4), save_path=None):
    """Distributions, scaling, collapse, autocorrelation decay and the three gammas.

    ``results`` comes from :func:`~graphavalanche.criticality.analyze_criticality` and ``collapse``
    from :func:`~graphavalanche.shape_collapse.optimize_gamma_collapse`.
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.15)
    ax = axes.ravel()
    _letters(ax)
    collapse = collapse or {}
    _distribution(ax[0], catalog.sizes, results.get("tau"), ("Size $S$", "$P(S)$"), r"\tau", BLUE)
    _distribution(ax[1], catalog.durations, results.get("alpha"),
                  ("Duration $D$ (frames)", "$P(D)$"), r"\alpha", RED)
    if "scaling" in results:
        _scaling(ax[2], results["scaling"])
        _gammas(ax[5], results["scaling"]["gamma"], results["exponent_relation"]["predicted_gamma"],
                collapse.get("gamma_optimal", np.nan))
    else:
        _empty(ax[2], "Too few avalanches")
        _empty(ax[5], "Too few avalanches")
    _collapse(fig, ax[3], collapse.get("best_collapse"))
    _decay(ax[4], results.get("branching_mr"))
    return _finish(fig, save_path, f"""Criticality measures of {catalog.n_avalanches} avalanches.
        (A) Size and (B) duration distributions in logarithmic bins, with the maximum-likelihood
        power law above its cutoff (dotted line). (C) Mean size for each duration and the
        regression that gives gamma. (D) Mean avalanche shapes rescaled with the gamma of the best
        collapse. (E) Regression slopes of the summed activity against lag, with the fitted
        exponential decay. (F) The three estimates of gamma; the dotted line is the mean-field
        value.""")


@_styled
def plot_method_comparison(catalog_graph, catalog_classic, results_graph, results_classic,
                           figsize=(11, 8), save_path=None):
    """Avalanches on a spatial graph against the classic, purely temporal ones."""
    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained")
    ax = axes.ravel()
    _letters(ax)
    pairs = (("Graph", catalog_graph, results_graph, BLUE),
             ("Classic", catalog_classic, results_classic, RED))
    for name, cat, res, color in pairs:
        for a, data in ((ax[0], cat.sizes), (ax[1], cat.durations)):
            a.scatter(*logbin_histogram(data), s=28, color=color, alpha=0.8, lw=0,
                      label=f"{name} ({cat.n_avalanches})")
        if "scaling" in res:
            _scaling(ax[2], res["scaling"], color, name, reference=False)
    ax[0].set(xscale="log", yscale="log", xlabel="Size $S$", ylabel="$P(S)$")
    ax[1].set(xscale="log", yscale="log", xlabel="Duration $D$ (frames)", ylabel="$P(D)$")
    ax[0].legend()
    if not ax[2].has_data():
        _empty(ax[2], "Too few avalanches")
    left, right = (dict(_summary(r, c)) for _, c, r, _ in pairs)
    keys = list(left) if len(left) >= len(right) else list(right)
    _table(ax[3], [[k, left.get(k, "-"), right.get(k, "-")] for k in keys], ["", "Graph", "Classic"])
    return _finish(fig, save_path, """Avalanches defined on a spatial graph and by time alone.
        (A) Size and (B) duration distributions, with the number of avalanches. (C) Mean size
        against duration. (D) Measures of both definitions; a dash marks what could not be
        measured.""")


@_styled
def plot_sensitivity(sensitivity_results, event_type="above_threshold", figsize=(11, 7.6),
                     save_path=None):
    """Measures against the threshold."""
    r = sensitivity_results[event_type]
    z = r["thresholds"]
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, layout="constrained")
    ax = axes.ravel()
    _letters(ax)
    for key, color in (("tau", BLUE), ("alpha", RED), ("gamma", GOLD)):
        ax[0].plot(z, r[key], "o-", ms=4, color=color, label=LABELS[key])
    ax[0].set_ylabel("Exponent")
    ax[1].axhline(1, color=MUTED, lw=1, ls=":")
    ax[1].plot(z, r["sigma"], "o-", ms=4, color=TEAL, label=LABELS["sigma"])
    ax[1].plot(z, r["kappa"], "s-", ms=4, color=PURPLE, label=LABELS["kappa"])
    ax[1].set_ylabel("Index")
    ax[2].plot(z, np.where(r["n_avalanches"] > 0, r["n_avalanches"], np.nan), "o-", ms=4, color=INK)
    ax[2].set(yscale="log", ylabel="Avalanches", xlabel="Threshold ($z$)")
    ax[3].plot(z, 100 * r["frac_active"], "o-", ms=4, color=GOLD, label="Active events")
    ax[3].plot(z, 100 * r["largest_share"], "s-", ms=4, color=RED, label="In the largest avalanche")
    ax[3].set(ylabel="Events (%)", xlabel="Threshold ($z$)", ylim=(0, None))
    for a in (ax[0], ax[1], ax[3]):
        a.legend()
    return _finish(fig, save_path, f"""Dependence on the threshold ({event_type.replace('_', ' ')}).
        (A) Exponents of size, duration and scaling. (B) Branching ratio and kappa; the dotted line
        marks 1. (C) Number of avalanches. (D) Share of the node-frames that are active, and share
        of them that belongs to the largest avalanche; when the latter is high, most of the
        activity has merged into one component.""")


# -- 4, 5, 15, 17: groups --------------------------------------------------------------------

@_styled
def plot_group_comparison(comparison_results, group_names=("Controls", "Patients"), metrics=None,
                          figsize=None, save_path=None):
    """Distribution, quartiles and individual values of two groups."""
    names = [k for k in (metrics or comparison_results)
             if "group1_values" in comparison_results.get(k, {})]
    if not names:
        raise ValueError("no measure has enough subjects in both groups")
    cols = min(4, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=figsize or (3.2 * cols, 3.5 * rows), squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    ax = axes.ravel()
    _letters(ax[:len(names)])
    rng = np.random.default_rng(0)
    for a, name in zip(ax, names):
        r = comparison_results[name]
        for i, (v, color) in enumerate(((r["group1_values"], BLUE), (r["group2_values"], RED))):
            if np.ptp(v) > 0:
                y = np.linspace(v.min() - 0.15 * np.ptp(v), v.max() + 0.15 * np.ptp(v), 120)
                k = stats.gaussian_kde(v)(y)
                a.fill_betweenx(y, i - 0.08 - 0.34 * k / k.max(), i - 0.08, color=color, alpha=0.25,
                                lw=0)
            q = np.percentile(v, [25, 50, 75])
            a.plot([i, i], q[[0, 2]], color=color, lw=6, solid_capstyle="butt", alpha=0.55)
            a.plot([i - 0.06, i + 0.06], [q[1]] * 2, color=INK, lw=1.8, zorder=4)
            a.scatter(i + 0.2 + rng.uniform(-0.06, 0.06, len(v)), v, s=16, color=color, alpha=0.75, lw=0)
        a.set(xlim=(-0.55, 1.45), ylabel=_label(name))
        a.set_xticks([0, 1], group_names)
        a.set_xlabel(f"$d = {r['cohens_d']:+.2f}$, {_p(r['p_holm'])}", color=MUTED)
    for a in ax[len(names):]:
        a.axis("off")
    return _finish(fig, save_path, f"""Criticality measures of {group_names[0]} and {group_names[1]}.
        Each panel has the density, the median with the interquartile range, and one point per
        subject. Below each panel: Cohen's d (positive when {group_names[0]} is higher) and the
        Mann-Whitney p-value with Holm correction over all the measures tested.""")


@_styled
def plot_criticality_spectrum(profiles, group_key="group", figsize=(7.2, 5.6), save_path=None):
    """Subjects in the plane of the branching parameter and kappa, with intervals."""
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    groups = list(dict.fromkeys(str(p.get(group_key, "Subjects")) for p in profiles))
    ax.axvline(1, color=MUTED, lw=1, ls=":")
    ax.axhline(1, color=MUTED, lw=1, ls=":")
    shown = 0
    for p in profiles:
        m, k = _get(p, "sigma_mr"), _get(p, "kappa")
        if np.isfinite([m, k]).all():
            color = GROUPS[groups.index(str(p.get(group_key, "Subjects"))) % len(GROUPS)]
            ax.plot(p.get("m_ci", (m, m)), [k, k], color=color, lw=1, alpha=0.45)
            ax.scatter(m, k, s=42, color=color, zorder=3, lw=0)
            shown += 1
    ax.set(xlabel=r"$\hat{m}$", ylabel=r"$\kappa$")
    if len(groups) > 1:
        ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GROUPS[i % len(GROUPS)], label=g)
                           for i, g in enumerate(groups)])
    return _finish(fig, save_path, f"""Position of {shown} subjects. Horizontal axis: branching
        parameter from the autocorrelation of the summed signal, corrected for the length of the
        recording, with its 95% interval. Vertical axis: kappa of the size distribution. Dotted
        lines mark the critical value of each one.""")


@_styled
def plot_criticality_radar(profiles, metric_keys=None, metric_labels=None, reference_values=None,
                           figsize=(6.4, 6.4), save_path=None):
    """Closeness of each measure to its mean-field critical value, on a radar."""
    reference = {"sigma_conv": 1.0, "sigma_mr": 1.0, "tau": 1.5, "alpha": 2.0, "gamma": 2.0,
                 "gamma_fit": 2.0, "kappa": 1.0, **(reference_values or {})}
    keys = metric_keys or ["sigma_conv", "sigma_mr", "tau", "alpha", "gamma_fit", "kappa"]
    keys = [k for k in keys if any(np.isfinite(_get(p, k)) for p in profiles)]
    if len(keys) < 3:
        raise ValueError("the radar needs at least three measures")
    missing = [k for k in keys if k not in reference]
    if missing:
        raise ValueError(f"give reference_values for {missing}")
    angle = np.linspace(0, 2 * np.pi, len(keys), endpoint=False)
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"polar": True}, layout="constrained")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    groups = list(dict.fromkeys(str(p.get("group", "")) for p in profiles))
    for i, p in enumerate(profiles):
        v = np.array([_get(p, k) for k in keys])
        ref = np.array([reference[k] for k in keys])
        close = np.clip(1 - np.abs(v - ref) / np.abs(ref), 0, 1)       # NaN leaves a gap
        color = GROUPS[(groups.index(str(p.get("group", ""))) if len(groups) > 1 else i) % len(GROUPS)]
        ax.plot(np.r_[angle, angle[0]], np.r_[close, close[0]], "o-", ms=4, color=color, lw=1.4,
                alpha=0.8, label=str(p.get("subject_id", i + 1)))
        if np.isfinite(close).all():
            ax.fill(angle, close, color=color, alpha=0.06)
    ax.set_xticks(angle, [(metric_labels or {}).get(k, _label(k)) for k in keys])
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0.25, 0.5, 0.75, 1], ["", "0.5", "", "1"], color=MUTED, fontsize=8)
    ax.grid(color=GRID)
    ax.spines["polar"].set_color(GRID)
    if 1 < len(profiles) <= 8:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    return _finish(fig, save_path, """Closeness of each measure to its critical mean-field value:
        one at the rim when they are equal, zero at the center when they differ by 100 percent or
        more. A measure that could not be computed leaves a gap.""")


@_styled
def plot_correlation_heatmap(profiles, metric_keys=None, method="spearman", figsize=(6.6, 5.6),
                             save_path=None):
    """Correlation between the measures across subjects."""
    if method not in ("spearman", "pearson"):
        raise ValueError(f"method must be 'spearman' or 'pearson'; got {method!r}")
    keys = metric_keys or ["n_avalanches", "tau", "alpha", "gamma_fit", "dcc", "kappa", "sigma_conv",
                           "sigma_mr"]
    x = np.array([[_get(p, k) for k in keys] for p in profiles])
    use = [i for i in range(len(keys)) if np.isfinite(x[:, i]).sum() >= 4 and np.nanstd(x[:, i]) > 0]
    if len(use) < 2:
        raise ValueError("fewer than two measures have at least four different values")
    x, keys = x[:, use], [keys[i] for i in use]
    corr = getattr(stats, "spearmanr" if method == "spearman" else "pearsonr")
    n = len(keys)
    r, p = np.full((n, n), np.nan), np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i):
            ok = np.isfinite(x[:, [i, j]]).all(axis=1)
            if ok.sum() >= 4 and np.ptp(x[ok, i]) > 0 and np.ptp(x[ok, j]) > 0:
                r[i, j], p[i, j] = corr(x[ok, i], x[ok, j])
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    image = ax.imshow(r[1:, :-1], cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(1, n):
        for j in range(i):
            if np.isfinite(r[i, j]):
                ax.text(j, i - 1, f"{r[i, j]:.2f}" + ("*" if p[i, j] < 0.05 else ""), ha="center",
                        va="center", color="white" if abs(r[i, j]) > 0.65 else INK, fontsize=9)
    ax.set_xticks(range(n - 1), [_label(k) for k in keys[:-1]], rotation=40, ha="right")
    ax.set_yticks(range(n - 1), [_label(k) for k in keys[1:]])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label(r"$\rho$" if method == "spearman" else "$r$")
    bar.outline.set_visible(False)
    return _finish(fig, save_path, f"""{method.capitalize()} correlation between measures over
        {len(profiles)} subjects. Asterisks: p < 0.05, uncorrected. Several measures are functions
        of the same distributions, so some correlation is expected.""")


# -- 6 to 8: avalanches in space and time ----------------------------------------------------

@_styled
def plot_avalanche_raster(timeseries, catalog, time_range=None, max_avalanches_colored=20,
                          figsize=(12, 5.6), save_path=None):
    """Active nodes in time; the largest avalanches of the window in color."""
    t0, t1 = time_range or (0, min(catalog.n_timepoints, 300))
    ts = np.asarray(timeseries, float)
    x = zscore(ts) if "z >" in catalog.threshold_method else ts
    image = np.where((x > catalog.threshold)[:, t0:t1, None], 0.84, 1.0) * np.ones(3)
    inside = [a for a in catalog.avalanches if a.t_start < t1 and a.t_end >= t0]
    for i, a in enumerate(inside[:max_avalanches_colored]):
        for step, nodes in enumerate(a.active_nodes_per_step):
            if t0 <= a.t_start + step < t1:
                image[nodes, a.t_start + step - t0] = plt.cm.tab20(i % 20)[:3]
    active = (x > catalog.threshold)[:, t0:t1].sum(axis=0)
    fig, ax = plt.subplots(2, 1, figsize=figsize, sharex=True, height_ratios=[1, 4],
                           layout="constrained")
    _letters(ax)
    ax[0].fill_between(np.arange(t0, t1), active, step="mid", color=BLUE, alpha=0.35, lw=0)
    ax[0].set(ylabel="Active nodes", ylim=(0, None))
    ax[1].imshow(image, aspect="auto", interpolation="nearest",
                 extent=(t0 - 0.5, t1 - 0.5, len(x) - 0.5, -0.5))
    ax[1].set(xlabel="Time (frames)", ylabel="Node")
    return _finish(fig, save_path, f"""(A) Number of nodes above the threshold
        ({catalog.threshold_method}). (B) The same events by node. The
        {min(len(inside), max_avalanches_colored)} largest avalanches of the window have a color
        each; the other events are gray.""")


@_styled
def plot_atm_heatmap(atm_matrix, sc_matrix=None, module_labels=None, figsize=None, save_path=None):
    """Transition matrix, next to the structural connectivity when it is given."""
    matrices = [np.asarray(atm_matrix, float)] + ([] if sc_matrix is None else [np.asarray(sc_matrix, float)])
    n = len(matrices[0])
    order = np.arange(n) if module_labels is None else np.argsort(module_labels, kind="stable")
    fig, axes = plt.subplots(1, len(matrices), figsize=figsize or (5.6 * len(matrices), 4.9),
                             squeeze=False, layout="constrained")
    ax = axes[0]
    if len(ax) > 1:
        _letters(ax)
    for a, m, name in zip(ax, matrices, ("Transition probability", "SC weight (log)")):
        m = m[np.ix_(order, order)].copy()
        if name.startswith("SC"):
            with np.errstate(divide="ignore"):
                m = np.where(m > 0, np.log10(m), np.nan)
        np.fill_diagonal(m, np.nan)
        lo, hi = np.nanpercentile(m, [2, 98]) if np.isfinite(m).any() else (0, 1)
        image = a.imshow(m, cmap=SEQUENTIAL, vmin=lo, vmax=hi, interpolation="nearest")
        if module_labels is not None:
            for b in np.flatnonzero(np.diff(np.asarray(module_labels)[order])) + 0.5:
                a.axhline(b, color="white", lw=0.9)
                a.axvline(b, color="white", lw=0.9)
        bar = fig.colorbar(image, ax=a, shrink=0.8)
        bar.set_label(name)
        bar.outline.set_visible(False)
        a.set(xlabel="To node" if m is not matrices[-1] else "Node", ylabel="From node")
        a.set_xticks([])
        a.set_yticks([])
    if len(ax) > 1:
        ax[1].set(xlabel="Node", ylabel="Node")
    return _finish(fig, save_path, """Avalanche transition matrix: probability that the node of the
        column is active in the frame after the node of the row, within an avalanche."""
                   + ("" if sc_matrix is None else " (B) Structural connectivity of the same nodes.")
                   + ("" if module_labels is None else " Nodes are ordered by module."))


@_styled
def plot_atm_network(atm_matrix, coords, top_k=150, module_labels=None, figsize=(11, 4.6),
                     save_path=None):
    """The strongest transitions on the axial and sagittal projections of the nodes."""
    m = np.array(atm_matrix, float)
    np.fill_diagonal(m, 0)
    best = np.argsort(-m, axis=None)[:top_k]
    i, j = np.unravel_index(best[m.ravel()[best] > 0], m.shape)
    if len(i) == 0:
        raise ValueError("the matrix has no transitions between different nodes")
    c = np.asarray(coords, float)
    w = m[i, j] / m[i, j].max()
    if module_labels is None:
        color = BLUE
    else:
        color = [plt.cm.tab10(int(v) % 10) for v in np.unique(module_labels, return_inverse=True)[1]]
    size = 14 + 90 * m.sum(axis=1) / m.sum(axis=1).max()
    fig, ax = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    _letters(ax)
    for a, (u, v), names in zip(ax, ((0, 1), (1, 2)), (("x", "y"), ("y", "z"))):
        for s, t, k in zip(i, j, w):
            a.annotate("", c[t][[u, v]], c[s][[u, v]],
                       arrowprops={"arrowstyle": "-|>", "color": INK, "alpha": 0.10 + 0.4 * k,
                                   "lw": 0.4 + 1.2 * k, "shrinkA": 2, "shrinkB": 3})
        a.scatter(c[:, u], c[:, v], s=size, c=color, zorder=3, lw=0.5, edgecolors="white")
        a.set(xlabel=f"${names[0]}$ (mm)", ylabel=f"${names[1]}$ (mm)", aspect="equal")
    return _finish(fig, save_path, f"""The {len(i)} strongest transitions, (A) from above and (B)
        from the side. Arrows go from the node active first to the one active next. The size of a
        node grows with the sum of its outgoing probabilities.""")


# -- 9 to 14 and 16 --------------------------------------------------------------------------

@_styled
def plot_surrogate_comparison(surrogate_results, metrics=("n_avalanches", "tau", "sigma", "kappa"),
                              figsize=None, save_path=None):
    """Distribution of the measures over the surrogates, with the value of the data."""
    kinds = [k for k in surrogate_results if k != "empirical"]
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize or (3.3 * len(metrics), 3.9),
                             squeeze=False, layout="constrained")
    ax = axes[0]
    _letters(ax)
    rng = np.random.default_rng(0)
    for a, metric in zip(ax, metrics):
        for i, kind in enumerate(kinds):
            r = surrogate_results[kind][metric]
            v = r["surrogate_values"]
            if len(v):
                a.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=7, color=GROUPS[i % 5], alpha=0.35, lw=0)
                a.plot([i - 0.27, i + 0.27], [np.median(v)] * 2, color=GROUPS[i % 5], lw=2)
            if np.isfinite(r["p_value"]):
                a.annotate(_p(r["p_value"]), (i, 1.02), xycoords=("data", "axes fraction"),
                           ha="center", fontsize=8, color=MUTED)
            elif not len(v):
                a.annotate("not measurable", (i, 0.5), xycoords=("data", "axes fraction"), rotation=90,
                           ha="center", va="center", fontsize=8, color=MUTED)
        value = surrogate_results["empirical"][metric]
        if np.isfinite(value):
            a.axhline(value, color=INK, lw=1.4)
        a.set(ylabel=_label(metric), xlim=(-0.6, len(kinds) - 0.4))
        a.set_xticks(range(len(kinds)), [SURROGATE_NAMES.get(k, k) for k in kinds], rotation=30, ha="right")
    return _finish(fig, save_path, """Measures of the data (black line) against surrogates. Each
        point is one surrogate, the short bars are medians, and p is two-sided. Only the
        multivariate phase surrogates keep the functional connectivity; a difference from the
        others shows coordination between nodes, not criticality.""")


@_styled
def plot_xmin_sensitivity(xmin_results, quantity_name="size", figsize=(7.5, 6), save_path=None):
    """Exponent and KS distance against the lower cutoff."""
    r = xmin_results
    x, a, se = r["x_min_values"], r["exponents"], r["stderr"]
    if len(x) == 0:
        raise ValueError("no cutoff could be fitted")
    fig, ax = plt.subplots(2, 1, figsize=figsize, sharex=True, layout="constrained")
    _letters(ax)
    ax[0].fill_between(x, a - 1.96 * se, a + 1.96 * se, color=BLUE, alpha=0.18, lw=0)
    ax[0].plot(x, a, "o-", ms=3.5, color=BLUE)
    ax[0].set_ylabel("Exponent")
    ax[1].plot(x, r["ks_values"], "o-", ms=3.5, color=RED)
    ax[1].set(ylabel="KS distance", xlabel=r"$x_{\min}$", xscale="log", ylim=(0, None))
    for a_ in ax:
        a_.axvline(r["optimal_x_min"], color=MUTED, lw=1, ls=":")
    return _finish(fig, save_path, f"""Effect of the lower cutoff on the fit of avalanche
        {quantity_name}. (A) Exponent with its 95% interval. (B) Kolmogorov-Smirnov distance; the
        dotted line marks its minimum, the cutoff that is used. A power law should give a plateau
        in A.""")


@_styled
def plot_shape_collapse_landscape(collapse, figsize=(10.5, 4.2), save_path=None):
    """Collapse error against gamma, and the best collapse.

    ``collapse`` is the output of :func:`~graphavalanche.shape_collapse.optimize_gamma_collapse`.
    """
    fig, ax = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15)
    _letters(ax)
    ax[0].plot(collapse["gamma_values"], collapse["collapse_errors"], color=TEAL)
    if np.isfinite(collapse["gamma_optimal"]):
        ax[0].axvline(collapse["gamma_optimal"], color=INK, lw=1.2,
                      label=rf"$\gamma = {collapse['gamma_optimal']:.2f}$")
        lo, hi = collapse["gamma_ci"]
        if np.isfinite(lo):
            ax[0].axvspan(lo, hi, color=INK, alpha=0.10, lw=0)
        ax[0].legend()
    ax[0].set(xlabel=r"$\gamma$", ylabel="Collapse error")
    if np.isfinite(collapse["collapse_errors"]).any():
        ax[0].set_yscale("log")
    else:
        _empty(ax[0], "Too few durations\nfor a collapse")
    _collapse(fig, ax[1], collapse["best_collapse"])
    return _finish(fig, save_path, """(A) Mismatch between the rescaled mean shapes for each gamma,
        with the best value and, when computed, its 95% bootstrap interval. (B) The shapes rescaled
        with the best value.""")


@_styled
def plot_distribution_comparison(data, fit: PowerLawFit, figsize=(10.5, 4.2), save_path=None):
    """Complementary distribution with the fit, and the likelihood ratios against its rivals."""
    x = np.sort(np.asarray(data, float))
    x = x[x > 0]
    fig, ax = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15)
    _letters(ax)
    u = np.unique(x)
    ax[0].step(u, 1 - np.searchsorted(x, u, side="left") / len(x), where="post", color=BLUE)
    if np.isfinite(fit.exponent) and not np.isfinite(fit.x_max):
        k = np.geomspace(fit.x_min, x.max(), 100)
        ax[0].plot(k, fit.n_tail / len(x) * special.zeta(fit.exponent, k)
                   / special.zeta(fit.exponent, fit.x_min), color=INK, ls="--",
                   label=rf"Exponent {fit.exponent:.2f}, $x_{{\min}} = {fit.x_min}$")
        ax[0].legend()
    ax[0].set(xscale="log", yscale="log", xlabel="$x$", ylabel=r"$P(X \geq x)$")
    names = {"truncated_pl": "Truncated power law", "lognormal": "Log-normal",
             "exponential": "Exponential", "stretched_exp": "Stretched exponential", "gamma": "Gamma"}
    rows = [(names.get(k, k), c) for k, c in fit.comparisons.items() if np.isfinite(c["R"])]
    if rows:
        colors = [MUTED if c["preferred"] == "undecided" else BLUE if c["preferred"] == "power_law"
                  else RED for _, c in rows]
        ax[1].barh(range(len(rows)), [c["R"] for _, c in rows], color=colors, height=0.6)
        ax[1].axvline(0, color=INK, lw=0.8)
        span = max(1.0, max(abs(c["R"]) for _, c in rows))
        for i, (_, c) in enumerate(rows):
            ax[1].annotate(_p(c["p"]), (c["R"], i), (4 if c["R"] >= 0 else -4, 0),
                           textcoords="offset points", va="center", fontsize=8.5,
                           ha="left" if c["R"] >= 0 else "right")
        ax[1].set(xlim=(-1.45 * span, 1.45 * span), xlabel="$R$")
        ax[1].set_yticks(range(len(rows)), [n for n, _ in rows])
        ax[1].invert_yaxis()
    else:
        _empty(ax[1], "No comparisons in this fit")
    return _finish(fig, save_path, """(A) Share of the events that are at least as large as x, with
        the fitted power law. (B) Log-likelihood of the power law minus that of each rival
        distribution, over the same tail. Blue: the power law is better; red: the rival is better;
        gray: undecided at p = 0.05.""")


@_styled
def plot_exponent_relation(tau, alpha, gamma_fit, gamma_collapse=np.nan, tau_stderr=None,
                           alpha_stderr=None, figsize=(10, 4.3), save_path=None):
    """The three gammas, and the exponents in the plane of the crackling-noise relation."""
    fig, ax = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15)
    _letters(ax)
    predicted = (alpha - 1) / (tau - 1) if tau > 1 else np.nan
    _gammas(ax[0], gamma_fit, predicted, gamma_collapse)
    t = np.linspace(1.0, max(2.5, tau + 0.4), 50)
    if np.isfinite(gamma_fit):
        ax[1].plot(t, 1 + gamma_fit * (t - 1), color=GOLD, label=rf"$\gamma = {gamma_fit:.2f}$ (scaling)")
    ax[1].plot(t, 1 + 2 * (t - 1), color=MUTED, lw=1, ls=":", label=r"$\gamma = 2$ (mean field)")
    ax[1].errorbar(tau, alpha, xerr=None if tau_stderr is None else 1.96 * tau_stderr,
                   yerr=None if alpha_stderr is None else 1.96 * alpha_stderr, fmt="o", color=BLUE, ms=7)
    ax[1].scatter(1.5, 2, marker="D", s=34, color=MUTED, zorder=3)
    ax[1].set(xlabel=r"$\tau$", ylabel=r"$\alpha$")
    ax[1].legend(loc="upper left")
    return _finish(fig, save_path, """(A) Gamma from the mean size per duration, from the exponents,
        and from the collapse of the shapes. (B) Exponents of duration and size. They satisfy the
        crackling-noise relation when the point falls on the line of the observed gamma. Diamond:
        mean-field critical branching. Error bars: 95% intervals.""")


@_styled
def plot_branching_timecourse(catalog, window=50, step=5, figsize=(10, 4.8), save_path=None):
    """Branching ratio in sliding windows of ``window`` frames."""
    now, nxt = np.zeros(catalog.n_timepoints), np.zeros(catalog.n_timepoints)
    profiles = [(a.temporal_profile, a.t_end) for a in catalog.avalanches]
    for p, t_end in profiles + catalog.metadata.get("dropped_profiles", []):
        t0 = t_end - len(p) + 1
        now[t0:t_end + 1] += p
        nxt[t0:t_end] += p[1:]
    if window >= catalog.n_timepoints:
        raise ValueError("the window must be shorter than the recording")
    starts = np.arange(0, catalog.n_timepoints - 1 - window + 1, step)
    c_now, c_nxt = np.r_[0, np.cumsum(now)], np.r_[0, np.cumsum(nxt)]
    n, k = c_now[starts + window] - c_now[starts], c_nxt[starts + window] - c_nxt[starts]
    fig, ax = plt.subplots(2, 1, figsize=figsize, sharex=True, height_ratios=[2, 1], layout="constrained")
    _letters(ax)
    ax[0].axhline(1, color=MUTED, lw=1, ls=":")
    ax[0].plot(starts + window / 2, np.divide(k, n, out=np.full(len(n), np.nan), where=n > 0), color=TEAL)
    ax[0].axhline(compute_branching_ratio(catalog)["sigma_pooled"], color=INK, lw=1)
    ax[0].set_ylabel(r"$\sigma$ (pooled)")
    ax[1].fill_between(np.arange(len(now)), now, color=BLUE, alpha=0.35, lw=0)
    ax[1].set(ylabel="Active nodes", xlabel="Time (frames)", ylim=(0, None))
    return _finish(fig, save_path, f"""(A) Pooled branching ratio in windows of {window} frames; the
        black line is the whole recording and the dotted one marks 1. (B) Nodes taking part in
        avalanches.""")


@_styled
def plot_subject_dashboard(profile: Dict, results: Optional[Dict] = None, timeseries=None,
                           figsize=(14, 7.2), save_path=None):
    """One page per subject.

    ``profile`` comes from :func:`~graphavalanche.clinical.subject_criticality_profile`; ``results``
    and ``timeseries``, when given, avoid recomputing and add the decay of the autocorrelation.
    """
    from .criticality import analyze_criticality
    from .shape_collapse import optimize_gamma_collapse

    catalog = profile["catalog"]
    results = results or analyze_criticality(catalog, timeseries, compare=False)
    if "error" in results:
        raise ValueError(f"only {catalog.n_avalanches} avalanches: nothing to show")
    fig = plt.figure(figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    ax = [fig.add_subplot(2, 4, i + 1) for i in range(8)]
    _letters(ax)
    _distribution(ax[0], catalog.sizes, results["tau"], ("Size $S$", "$P(S)$"), r"\tau", BLUE)
    _distribution(ax[1], catalog.durations, results["alpha"], ("Duration $D$ (frames)", "$P(D)$"),
                  r"\alpha", RED)
    _scaling(ax[2], results["scaling"])
    _table(ax[3], _summary(results, catalog), [str(profile.get("subject_id") or "Subject"), ""])
    collapse = optimize_gamma_collapse(catalog)
    _collapse(fig, ax[4], collapse["best_collapse"], colorbar=False)
    _decay(ax[5], results.get("branching_mr"))
    _gammas(ax[6], results["scaling"]["gamma"], results["exponent_relation"]["predicted_gamma"],
            collapse["gamma_optimal"])
    if profile.get("atm") is not None:
        m = profile["atm"].copy()
        np.fill_diagonal(m, np.nan)
        ax[7].imshow(m, cmap=SEQUENTIAL, vmax=np.nanpercentile(m, 98), interpolation="nearest")
        ax[7].set(xlabel="To node", ylabel="From node", xticks=[], yticks=[])
    return _finish(fig, save_path, f"""Subject {profile.get('subject_id', '')}: {profile['regime']
        .replace('_', ' ')} by the branching parameter. (A) Sizes and (B) durations with their power
        laws. (C) Mean size per duration. (D) Summary. (E) Collapse of the mean shapes. (F) Decay of
        the regression slopes of the summed activity. (G) Three estimates of gamma. (H) Avalanche
        transition matrix.""")


__all__: List[str] = [n for n in dir() if n.startswith("plot_")] + ["logbin_histogram"]
