"""Avalanches as connected components of a spatiotemporal graph.

Every suprathreshold (node, time) pair is a vertex. Two vertices are joined when they are at
most ``temporal_radius`` frames apart and their nodes are the same or adjacent in a spatial
graph. An avalanche is a connected component. With the complete spatial graph this is exactly
the classic definition (runs of active frames separated by silent ones), so the classic method
is available as a special case and as a control.

How sparse the spatial graph is decides what the method can do. Whole-brain tractograms often
connect more than half of all pairs of regions; used as they are, such matrices give almost the
same avalanches as the complete graph. Threshold them (``density`` in
:func:`adjacency_from_sc`) and report the density.

References
----------
Shriki et al. (2013) J Neurosci 33:7079. Tagliazucchi et al. (2012) Front Physiol 3:15.
Xu, Feng and Yu (2022) Hum Brain Mapp 43:2534.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

EVENT_TYPES = ("above_threshold", "threshold_crossing", "local_peak")
THRESHOLD_METHODS = ("zscore", "percentile", "fixed", "median_absolute")


class MergedAvalanchesWarning(UserWarning):
    """Most of the events ended up in one avalanche."""


# -- data structures -------------------------------------------------------------------------

@dataclass
class Avalanche:
    """One avalanche.

    Attributes
    ----------
    avalanche_id : position in the catalog (0 = largest).
    size : number of active (node, time) pairs.
    duration : frames from the first to the last active one, both included.
    spatial_extent : number of distinct nodes.
    peak_size, peak_time : largest number of nodes active at once, and its frame counted from
        ``t_start``.
    t_start, t_end : first and last frame.
    node_ids : distinct nodes, sorted.
    temporal_profile : nodes active in each frame, ``(duration,)``.
    mean_activity : mean of the thresholded signal over the active pairs.
    active_nodes_per_step : nodes active in each frame.
    """

    avalanche_id: int
    size: int
    duration: int
    spatial_extent: int
    peak_size: int
    peak_time: int
    t_start: int
    t_end: int
    node_ids: np.ndarray = field(repr=False)
    temporal_profile: np.ndarray = field(repr=False)
    mean_activity: float = 0.0
    active_nodes_per_step: list = field(default_factory=list, repr=False)


@dataclass
class AvalancheCatalog:
    """All the avalanches of one recording, largest first.

    ``metadata['dropped_profiles']`` keeps the temporal profiles of the components that were
    below ``min_size`` or ``min_duration``, with the frame where each one ended. The branching
    ratio needs them: leaving out the avalanches that died at once biases it upwards.
    """

    avalanches: List[Avalanche]
    sizes: np.ndarray
    durations: np.ndarray
    spatial_extents: np.ndarray
    n_avalanches: int
    threshold: float
    threshold_method: str
    event_type: str
    n_nodes: int
    n_timepoints: int
    temporal_radius: int
    metadata: dict = field(default_factory=dict)


# -- spatial graphs --------------------------------------------------------------------------

def adjacency_from_sc(sc_matrix: np.ndarray, threshold: float = 0.0, binary: bool = True,
                      density: Optional[float] = None) -> sparse.csr_matrix:
    """Spatial graph from a structural connectivity matrix.

    Parameters
    ----------
    sc_matrix : (N, N) nonnegative weights. Made symmetric by averaging with its transpose.
    threshold : keep the weights strictly above this value.
    binary : return 1 for every kept edge instead of its weight.
    density : keep only this share of all possible edges, the strongest ones (0 to 1).
    """
    sc = np.array(sc_matrix, dtype=float)
    if sc.ndim != 2 or sc.shape[0] != sc.shape[1]:
        raise ValueError(f"sc_matrix must be square; got shape {sc.shape}")
    if not np.isfinite(sc).all():
        raise ValueError("sc_matrix has NaN or infinite values")
    if (sc < 0).any():
        raise ValueError("sc_matrix has negative weights; structural connectivity cannot")
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)
    sc[sc <= threshold] = 0.0
    if density is not None:
        if not 0 < density <= 1:
            raise ValueError(f"density must be in (0, 1]; got {density}")
        i, j = np.triu_indices(len(sc), 1)
        w = sc[i, j]
        keep = max(1, int(round(density * len(w))))
        if (w > 0).sum() < keep:
            warnings.warn(f"only {(w > 0).mean():.1%} of the pairs are connected, less than the "
                          f"density asked for ({density:.1%}); all of them are kept", stacklevel=2)
        weak = np.argsort(-w, kind="stable")[keep:]
        sc[i[weak], j[weak]] = sc[j[weak], i[weak]] = 0.0
    return sparse.csr_matrix((sc > 0).astype(float) if binary else sc)


def adjacency_from_coordinates(coords: np.ndarray, radius: float) -> sparse.csr_matrix:
    """Join the nodes at most ``radius`` apart. ``coords`` is ``(N, 3)``, in the same unit."""
    from scipy.spatial import cKDTree

    coords = np.asarray(coords, float)
    pairs = cKDTree(coords).query_pairs(r=radius, output_type="ndarray")
    n = len(coords)
    i, j = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    return sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))


def adjacency_from_parcellation(label_volume: np.ndarray, connectivity: int = 6) -> sparse.csr_matrix:
    """Join the parcels that touch in a 3D label volume (0 = background).

    Nodes are the labels in increasing order. ``connectivity`` is 6 (faces), 18 (and edges) or
    26 (and corners).
    """
    if connectivity not in (6, 18, 26):
        raise ValueError(f"connectivity must be 6, 18 or 26; got {connectivity}")
    vol = np.asarray(label_volume)
    if vol.ndim != 3:
        raise ValueError(f"label_volume must be 3D; got {vol.ndim} dimensions")
    labels = np.unique(vol[vol > 0])
    index = np.zeros(vol.shape, dtype=np.int64)
    inside = vol > 0
    index[inside] = np.searchsorted(labels, vol[inside]) + 1
    reach = {6: 1, 18: 2, 26: 3}[connectivity]
    adj = np.zeros((len(labels) + 1,) * 2, dtype=bool)
    steps = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
             if 0 < abs(a) + abs(b) + abs(c) <= reach and (a, b, c) > (0, 0, 0)]
    for step in steps:
        here = tuple(slice(max(0, -s), min(n, n - s)) for s, n in zip(step, vol.shape))
        there = tuple(slice(max(0, s), min(n, n + s)) for s, n in zip(step, vol.shape))
        adj[index[here].ravel(), index[there].ravel()] = True
    adj = (adj | adj.T)[1:, 1:]
    np.fill_diagonal(adj, False)
    return sparse.csr_matrix(adj.astype(float))


def adjacency_full(n_nodes: int) -> sparse.csr_matrix:
    """The complete graph: gives the classic, purely temporal avalanches."""
    return sparse.csr_matrix(np.ones((n_nodes, n_nodes)) - np.eye(n_nodes))


# -- events ----------------------------------------------------------------------------------

def _check_timeseries(timeseries) -> np.ndarray:
    ts = np.asarray(timeseries, dtype=float)
    if ts.ndim != 2:
        raise ValueError(f"timeseries must be (nodes, time); got {ts.ndim} dimensions")
    if not np.isfinite(ts).all():
        bad = np.flatnonzero(~np.isfinite(ts).all(axis=1))
        raise ValueError(f"timeseries has NaN or infinite values in {len(bad)} node(s), "
                         f"for example node {bad[0]}")
    return ts


def zscore(timeseries: np.ndarray) -> np.ndarray:
    """Z-score each node over time. A node that never changes becomes all zeros."""
    ts = _check_timeseries(timeseries)
    centered = ts - ts.mean(axis=1, keepdims=True)
    sd = ts.std(axis=1, keepdims=True)
    flat = sd[:, 0] <= 1e-12 * (np.abs(ts).max(axis=1) + 1e-300)
    if flat.any():
        warnings.warn(f"{flat.sum()} node(s) never change and produce no events", stacklevel=2)
        sd[flat], centered[flat] = 1.0, 0.0
    return centered / sd


def compute_threshold(timeseries: np.ndarray, method: str = "zscore", value: float = 1.0,
                      absolute: bool = False) -> Tuple[float, str]:
    """Threshold and its description.

    ``zscore``: ``value`` standard deviations of each node. ``percentile``: of all the values.
    ``fixed``: ``value`` itself. ``median_absolute``: ``value`` robust standard deviations above
    the median of all the values.
    """
    data = np.abs(timeseries) if absolute else np.asarray(timeseries)
    if method == "zscore":
        return float(value), f"z > {value:g}"
    if method == "fixed":
        return float(value), f"> {value:g}"
    if method == "percentile":
        cut = float(np.percentile(data, value))
        return cut, f"> percentile {value:g} (= {cut:.4g})"
    if method == "median_absolute":
        med = np.median(data)
        cut = float(med + value * 1.4826 * np.median(np.abs(data - med)))
        return cut, f"> median + {value:g} robust SD (= {cut:.4g})"
    raise ValueError(f"threshold method must be one of {THRESHOLD_METHODS}; got {method!r}")


def _detect_events(data: np.ndarray, threshold: float, event_type: str) -> np.ndarray:
    """Boolean event matrix from the signal that is compared with the threshold."""
    above = data > threshold
    if event_type == "above_threshold":
        return above
    if event_type == "threshold_crossing":
        events = above.copy()
        events[:, 1:] &= ~above[:, :-1]
        return events
    if event_type == "local_peak":
        from scipy.signal import find_peaks

        events = np.zeros_like(above)                  # a plateau counts once, edges never
        for i, row in enumerate(data):
            events[i, find_peaks(row)[0]] = True
        return events & above
    raise ValueError(f"event_type must be one of {EVENT_TYPES}; got {event_type!r}")


# -- graph and components --------------------------------------------------------------------

def build_spatiotemporal_graph(
    binary: np.ndarray, spatial_adjacency, temporal_radius: int = 1,
) -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Spatiotemporal graph of a boolean ``(nodes, time)`` event matrix.

    Returns the ``(M, M)`` graph of the M events, and the node and frame of each one.
    """
    binary = np.asarray(binary, dtype=bool)
    n, t_max = binary.shape
    nodes, times = np.nonzero(binary)
    m = len(nodes)
    if m == 0:
        return sparse.csr_matrix((0, 0)), nodes, times
    vertex = np.full(binary.shape, -1, dtype=np.int64)
    vertex[nodes, times] = np.arange(m)

    adj = sparse.coo_matrix(spatial_adjacency)
    keep = (adj.data != 0) & (adj.row != adj.col)
    ei, ej = adj.row[keep], adj.col[keep]
    rows, cols = [], []
    chunk = max(1, 20_000_000 // t_max)
    for lag in range(temporal_radius + 1):
        if lag >= t_max:
            break
        if lag == 0:
            pi, pj = ei[ei < ej], ej[ei < ej]
        else:
            pi, pj = np.r_[ei, np.arange(n)], np.r_[ej, np.arange(n)]
        for s in range(0, len(pi), chunk):
            a, b = pi[s:s + chunk], pj[s:s + chunk]
            e, t = np.nonzero(binary[a, :t_max - lag] & binary[b, lag:])
            rows.append(vertex[a[e], t])
            cols.append(vertex[b[e], t + lag])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    half = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))
    return (half + half.T).tocsr(), nodes, times


def extract_avalanches(graph, active_node_ids, active_time_ids, activity_values=None,
                       min_size: int = 2, min_duration: int = 1):
    """Connected components as a list of :class:`Avalanche`, largest first."""
    return _components(graph, active_node_ids, active_time_ids, activity_values,
                       min_size, min_duration)[0]


def _components(graph, nodes, times, values, min_size, min_duration):
    m = graph.shape[0]
    if m == 0:
        return [], []
    n_comp, labels = connected_components(graph, directed=False)
    order = np.lexsort((nodes, times, labels))
    ends = np.cumsum(np.bincount(labels, minlength=n_comp))
    kept, dropped = [], []
    for start, end in zip(np.r_[0, ends[:-1]], ends):
        idx = order[start:end]                                    # sorted by time, then node
        nd, tm = nodes[idx], times[idx]
        t0, t1 = int(tm[0]), int(tm[-1])
        profile = np.bincount(tm - t0)
        if len(idx) < min_size or len(profile) < min_duration:
            dropped.append((profile, t1))
            continue
        uniq = np.unique(nd)
        kept.append(Avalanche(
            avalanche_id=0, size=len(idx), duration=len(profile), spatial_extent=len(uniq),
            peak_size=int(profile.max()), peak_time=int(profile.argmax()), t_start=t0, t_end=t1,
            node_ids=uniq, temporal_profile=profile,
            mean_activity=float(values[idx].mean()) if values is not None else 0.0,
            active_nodes_per_step=np.split(nd, np.cumsum(profile)[:-1])))
    kept.sort(key=lambda a: (-a.size, a.t_start))
    for i, a in enumerate(kept):
        a.avalanche_id = i
    return kept, dropped


# -- public detection ------------------------------------------------------------------------

def detect_avalanches(
    timeseries: np.ndarray,
    spatial_adjacency: Union[np.ndarray, sparse.spmatrix],
    threshold_method: str = "zscore",
    threshold_value: float = 1.0,
    threshold_absolute: bool = False,
    event_type: str = "above_threshold",
    temporal_radius: int = 1,
    min_size: int = 2,
    min_duration: int = 1,
    verbose: bool = False,
) -> AvalancheCatalog:
    """Detect avalanches in a ``(nodes, time)`` array.

    Parameters
    ----------
    timeseries : (N, T) signals, one node per row.
    spatial_adjacency : (N, N) graph, for example from :func:`adjacency_from_sc`.
    threshold_method, threshold_value : see :func:`compute_threshold`.
    threshold_absolute : threshold the absolute value.
    event_type : 'above_threshold' (every suprathreshold frame), 'threshold_crossing' (upward
        crossings only) or 'local_peak' (suprathreshold local maxima).
    temporal_radius : largest lag, in frames, that joins two events.
    min_size, min_duration : smaller components are left out of the catalog.
    verbose : print a short summary.
    """
    ts = _check_timeseries(timeseries)
    n, t = ts.shape
    adj = sparse.csr_matrix(spatial_adjacency)
    if adj.shape != (n, n):
        hint = " (is timeseries transposed?)" if adj.shape == (t, t) else ""
        raise ValueError(f"spatial_adjacency is {adj.shape} but timeseries has {n} nodes{hint}")
    if temporal_radius < 1:
        raise ValueError("temporal_radius must be at least 1")
    data = zscore(ts) if threshold_method == "zscore" else ts
    if threshold_absolute:
        data = np.abs(data)
    threshold, description = compute_threshold(data, threshold_method, threshold_value)
    binary = _detect_events(data, threshold, event_type)
    graph, nodes, times = build_spatiotemporal_graph(binary, adj, temporal_radius)
    kept, dropped = _components(graph, nodes, times, data[nodes, times], min_size, min_duration)
    catalog = AvalancheCatalog(
        avalanches=kept,
        sizes=np.array([a.size for a in kept], dtype=int),
        durations=np.array([a.duration for a in kept], dtype=int),
        spatial_extents=np.array([a.spatial_extent for a in kept], dtype=int),
        n_avalanches=len(kept), threshold=threshold, threshold_method=description,
        event_type=event_type, n_nodes=n, n_timepoints=t, temporal_radius=temporal_radius,
        metadata={"n_events": int(binary.sum()), "fraction_active": float(binary.mean()),
                  "dropped_profiles": dropped, "min_size": min_size,
                  "min_duration": min_duration})
    if kept and len(nodes) >= 100 and kept[0].size > 0.5 * len(nodes):
        warnings.warn(f"{kept[0].size / len(nodes):.0%} of the events belong to a single avalanche. "
                      "The spatial graph is too dense, or the threshold too low, to separate them; "
                      "try a lower density in adjacency_from_sc or a higher threshold",
                      MergedAvalanchesWarning, stacklevel=2)
    if verbose:
        print(f"  {description}, {event_type}: {catalog.metadata['n_events']} events "
              f"({catalog.metadata['fraction_active']:.1%}), {len(kept)} avalanches "
              f"and {len(dropped)} smaller components")
    return catalog


def detect_avalanches_classic(
    timeseries: np.ndarray, threshold_method: str = "zscore", threshold_value: float = 1.0,
    threshold_absolute: bool = False, event_type: str = "above_threshold", min_size: int = 2,
    min_duration: int = 1, verbose: bool = False,
) -> AvalancheCatalog:
    """Classic avalanches: runs of frames with any event, separated by silent frames.

    The same result as :func:`detect_avalanches` with :func:`adjacency_full`, but cheaper: a
    chain through the events of each run is enough to join them.
    """
    ts = _check_timeseries(timeseries)
    n, t = ts.shape
    data = zscore(ts) if threshold_method == "zscore" else ts
    if threshold_absolute:
        data = np.abs(data)
    threshold, description = compute_threshold(data, threshold_method, threshold_value)
    binary = _detect_events(data, threshold, event_type)
    times, nodes = np.nonzero(binary.T)                            # sorted by time
    m = len(times)
    link = np.flatnonzero(np.diff(times) <= 1)
    graph = sparse.csr_matrix((np.ones(len(link)), (link, link + 1)), shape=(m, m))
    kept, dropped = _components(graph, nodes, times, data[nodes, times], min_size, min_duration)
    return AvalancheCatalog(
        avalanches=kept,
        sizes=np.array([a.size for a in kept], dtype=int),
        durations=np.array([a.duration for a in kept], dtype=int),
        spatial_extents=np.array([a.spatial_extent for a in kept], dtype=int),
        n_avalanches=len(kept), threshold=threshold, threshold_method=f"classic: {description}",
        event_type=event_type, n_nodes=n, n_timepoints=t, temporal_radius=1,
        metadata={"n_events": int(binary.sum()), "fraction_active": float(binary.mean()),
                  "dropped_profiles": dropped, "min_size": min_size,
                  "min_duration": min_duration})
