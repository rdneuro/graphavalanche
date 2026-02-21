"""
Spatiotemporal Avalanche Detection via Graph-Based Connected Components.

An avalanche is a connected component in a spatiotemporal graph G(V,E) where:
    V = {(node_i, time_t) : activity(i,t) > threshold}
    E connects (i,t) to (j,t') iff:
        (a) nodes i,j are spatially adjacent (in the brain graph)
        (b) |t - t'| <= temporal_radius (typically 1 TR)

Supports three event definitions (Xu et al. 2022):
    1. Above-threshold: any suprathreshold frame (default)
    2. Threshold crossing: upward crossings only (Tagliazucchi 2012)
    3. Local peak: suprathreshold local maxima (produces σ ≈ 1)

Four spatial adjacency definitions:
    1. Structural connectivity (SIFT2 tractography)
    2. Coordinate distance (k-d tree)
    3. Parcellation topology (shared voxel boundaries)
    4. Full connectivity (recovers classic temporal-only method)

References:
    Tagliazucchi et al. (2012) Front Physiol 3:15
    Shriki et al. (2013) J Neurosci 33:7079-7090
    Xu, Feng & Yu (2022) Hum Brain Mapp 43:2534-2553
    Sorrentino et al. (2021) eLife 10:e67400
"""

import numpy as np
from scipy import sparse, ndimage
from scipy.sparse.csgraph import connected_components
from typing import Optional, Tuple, Dict, List, Union
from dataclasses import dataclass, field
import warnings


# =========================================================================
# Data structures
# =========================================================================

@dataclass
class Avalanche:
    """
    A single neuronal avalanche detected as a connected component
    in the spatiotemporal graph.

    Attributes
    ----------
    avalanche_id : int
        Unique identifier within the catalog.
    size : int
        Total number of (node, time) activations — the "volume" of the
        avalanche in the spatiotemporal graph.
    duration : int
        Temporal span in time bins (t_end - t_start + 1).
    spatial_extent : int
        Number of unique spatial nodes involved.
    peak_size : int
        Maximum simultaneously active nodes in any single time bin.
    peak_time : int
        Time bin index of peak activity (relative to t_start).
    t_start, t_end : int
        First and last active time bins (absolute indices).
    node_ids : np.ndarray
        Unique spatial node indices involved.
    temporal_profile : np.ndarray
        (duration,) count of active nodes at each time bin.
    mean_activity : float
        Mean suprathreshold activity value within the avalanche.
    active_nodes_per_step : list of np.ndarray
        For each time step, which node indices were active. Needed for
        branching ratio and ATM computation.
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
    """
    Complete catalog of avalanches from one recording session.

    Provides vectorized access to avalanche statistics for efficient
    criticality analysis.
    """
    avalanches: list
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


# =========================================================================
# Spatial adjacency builders
# =========================================================================

def adjacency_from_sc(
    sc_matrix: np.ndarray,
    threshold: float = 0.0,
    binary: bool = True,
) -> sparse.csr_matrix:
    """
    Build spatial adjacency from structural connectivity matrix.

    This is the most neurobiologically principled definition: two regions
    are "adjacent" if white matter tracts connect them. Sorrentino et al.
    (2021) showed avalanche transition probabilities correlate with SC
    strengths (r = 0.37, p < 0.0001).

    Parameters
    ----------
    sc_matrix : (N, N) array
        Structural connectivity matrix (e.g. SIFT2-filtered).
    threshold : float
        Minimum SC weight to consider connected.
    binary : bool
        If True, adjacency is binary. If False, preserves SC weights.
    """
    sc = sc_matrix.copy().astype(float)
    np.fill_diagonal(sc, 0)
    if threshold > 0:
        sc[sc < threshold] = 0
    if binary:
        sc = (sc > 0).astype(float)
    sc = (sc + sc.T) / 2.0
    return sparse.csr_matrix(sc)


def adjacency_from_coordinates(
    coords: np.ndarray,
    radius: float,
) -> sparse.csr_matrix:
    """
    Build spatial adjacency from 3D coordinates using distance threshold.
    Uses k-d tree for O(N log N) efficiency.

    Parameters
    ----------
    coords : (N, 3) array of (x, y, z) coordinates.
    radius : float
        Maximum Euclidean distance for adjacency (in mm).
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")
    N = coords.shape[0]
    if len(pairs) == 0:
        return sparse.csr_matrix((N, N))
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows))
    return sparse.csr_matrix((data, (rows, cols)), shape=(N, N))


def adjacency_from_parcellation(
    label_volume: np.ndarray,
    connectivity: int = 6,
) -> sparse.csr_matrix:
    """
    Build parcel adjacency from a 3D label volume.
    Two parcels are adjacent if they have at least one pair of
    spatially neighboring voxels.

    Parameters
    ----------
    label_volume : 3D integer array (0 = background).
    connectivity : 6 (faces), 18 (faces+edges), 26 (all neighbors).
    """
    labels = np.unique(label_volume)
    labels = labels[labels > 0]
    n_parcels = len(labels)
    label_to_idx = {int(l): i for i, l in enumerate(labels)}

    if connectivity == 6:
        struct = ndimage.generate_binary_structure(3, 1)
    elif connectivity == 18:
        struct = ndimage.generate_binary_structure(3, 2)
    else:
        struct = ndimage.generate_binary_structure(3, 3)

    adj = np.zeros((n_parcels, n_parcels), dtype=float)

    for label_val in labels:
        mask = label_volume == label_val
        dilated = ndimage.binary_dilation(mask, structure=struct)
        boundary = dilated & ~mask
        neighbor_labels = np.unique(label_volume[boundary])
        neighbor_labels = neighbor_labels[neighbor_labels > 0]
        idx_i = label_to_idx[int(label_val)]
        for nl in neighbor_labels:
            if int(nl) in label_to_idx:
                idx_j = label_to_idx[int(nl)]
                adj[idx_i, idx_j] = 1.0
                adj[idx_j, idx_i] = 1.0

    return sparse.csr_matrix(adj)


def adjacency_full(n_nodes: int) -> sparse.csr_matrix:
    """
    Full connectivity: every node is adjacent to every other.
    Recovers the classic temporal-only method as a special case.
    """
    adj = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
    return sparse.csr_matrix(adj)


# =========================================================================
# Threshold computation
# =========================================================================

def compute_threshold(
    timeseries: np.ndarray,
    method: str = "zscore",
    value: float = 1.0,
    absolute: bool = False,
) -> Tuple[float, str]:
    """
    Compute activity threshold for binarization.

    Parameters
    ----------
    timeseries : (N, T) array
    method : 'zscore', 'percentile', 'fixed', 'median_absolute'
    value : Parameter for method.
    absolute : If True, threshold on |activity|.

    Returns
    -------
    threshold : float
    description : str
    """
    data = np.abs(timeseries) if absolute else timeseries

    if method == "zscore":
        ts_z = (timeseries - timeseries.mean(axis=1, keepdims=True)) / (
            timeseries.std(axis=1, keepdims=True) + 1e-10
        )
        desc = f"z > {value:.1f} SD"
        return value, desc
    elif method == "percentile":
        threshold = np.percentile(data, value)
        desc = f">{value:.0f}th percentile (={threshold:.3f})"
        return threshold, desc
    elif method == "fixed":
        desc = f"fixed = {value:.3f}"
        return value, desc
    elif method == "median_absolute":
        mad = np.median(np.abs(data - np.median(data)))
        threshold = np.median(data) + value * 1.4826 * mad
        desc = f"MAD × {value:.1f} (={threshold:.3f})"
        return threshold, desc
    else:
        raise ValueError(f"Unknown threshold method: {method}")


# =========================================================================
# Event detection (3 definitions from Xu et al. 2022)
# =========================================================================

def _detect_events(
    timeseries: np.ndarray,
    threshold: float,
    method: str,
    event_type: str = "above_threshold",
    absolute: bool = False,
) -> np.ndarray:
    """
    Compute binary event matrix using one of three definitions.

    Parameters
    ----------
    timeseries : (N, T) activity matrix (should be z-scored).
    threshold : float
    method : str (threshold method name for z-score handling)
    event_type : str
        'above_threshold': standard suprathreshold (Bocaccio et al. 2019)
        'threshold_crossing': upward crossings (Tagliazucchi 2012)
        'local_peak': suprathreshold local maxima (Xu et al. 2022)
    absolute : bool
        If True, threshold on absolute values.

    Returns
    -------
    binary : (N, T) boolean array
    """
    if method == "zscore":
        ts = (timeseries - timeseries.mean(axis=1, keepdims=True)) / (
            timeseries.std(axis=1, keepdims=True) + 1e-10
        )
    else:
        ts = timeseries

    data = np.abs(ts) if absolute else ts

    if event_type == "above_threshold":
        return data > threshold

    elif event_type == "threshold_crossing":
        above = data > threshold
        # Upward crossing: not above at t-1, above at t
        crossed = np.zeros_like(above)
        crossed[:, 1:] = above[:, 1:] & ~above[:, :-1]
        crossed[:, 0] = above[:, 0]
        return crossed

    elif event_type == "local_peak":
        above = data > threshold
        # Local peak: above threshold AND local maximum in time
        is_peak = np.zeros_like(above)
        for i in range(ts.shape[0]):
            for t in range(1, ts.shape[1] - 1):
                if above[i, t] and ts[i, t] >= ts[i, t - 1] and ts[i, t] >= ts[i, t + 1]:
                    is_peak[i, t] = True
            # Handle boundaries
            if above[i, 0] and ts.shape[1] > 1 and ts[i, 0] >= ts[i, 1]:
                is_peak[i, 0] = True
        return is_peak

    else:
        raise ValueError(f"Unknown event_type: {event_type}")


# =========================================================================
# Spatiotemporal graph construction
# =========================================================================

def build_spatiotemporal_graph(
    binary: np.ndarray,
    spatial_adjacency: sparse.csr_matrix,
    temporal_radius: int = 1,
) -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """
    Construct the spatiotemporal graph from binarized activity.

    Each suprathreshold (node, time) pair becomes a vertex. Edges connect
    vertices that are both spatially adjacent AND within temporal_radius.
    Self-connections in time (same node, consecutive frames) are included.

    Parameters
    ----------
    binary : (N, T) boolean array of active events.
    spatial_adjacency : (N, N) sparse adjacency matrix.
    temporal_radius : int
        Maximum temporal lag for connectivity (default 1 TR).

    Returns
    -------
    graph : sparse.csr_matrix
        (M, M) adjacency of the spatiotemporal graph (M = num active events).
    active_node_ids : (M,) spatial indices.
    active_time_ids : (M,) temporal indices.
    """
    active_node_ids, active_time_ids = np.where(binary)
    M = len(active_node_ids)

    if M == 0:
        return sparse.csr_matrix((0, 0)), np.array([]), np.array([])

    # Build lookup: for each time t, which graph-vertex indices are active
    time_to_vertices = {}
    for idx in range(M):
        t = active_time_ids[idx]
        if t not in time_to_vertices:
            time_to_vertices[t] = []
        time_to_vertices[t].append(idx)

    rows, cols = [], []

    all_times = sorted(time_to_vertices.keys())

    for ti, t in enumerate(all_times):
        verts_t = time_to_vertices[t]
        nodes_t = active_node_ids[verts_t]

        # Intra-frame spatial edges
        for i_local in range(len(verts_t)):
            for j_local in range(i_local + 1, len(verts_t)):
                ni, nj = nodes_t[i_local], nodes_t[j_local]
                if spatial_adjacency[ni, nj] != 0:
                    rows.extend([verts_t[i_local], verts_t[j_local]])
                    cols.extend([verts_t[j_local], verts_t[i_local]])

        # Cross-frame edges (within temporal_radius)
        for dt in range(1, temporal_radius + 1):
            t2 = t + dt
            if t2 not in time_to_vertices:
                continue
            verts_t2 = time_to_vertices[t2]
            nodes_t2 = active_node_ids[verts_t2]

            for i_local in range(len(verts_t)):
                ni = nodes_t[i_local]
                for j_local in range(len(verts_t2)):
                    nj = nodes_t2[j_local]
                    # Same node OR spatially adjacent
                    if ni == nj or spatial_adjacency[ni, nj] != 0:
                        rows.extend([verts_t[i_local], verts_t2[j_local]])
                        cols.extend([verts_t2[j_local], verts_t[i_local]])

    if len(rows) == 0:
        graph = sparse.csr_matrix((M, M))
    else:
        data = np.ones(len(rows))
        graph = sparse.csr_matrix((data, (rows, cols)), shape=(M, M))

    return graph, active_node_ids, active_time_ids


def extract_avalanches(
    graph: sparse.csr_matrix,
    active_node_ids: np.ndarray,
    active_time_ids: np.ndarray,
    activity_values: Optional[np.ndarray] = None,
    min_size: int = 2,
    min_duration: int = 1,
) -> List[Avalanche]:
    """
    Extract avalanches as connected components of the spatiotemporal graph.
    """
    M = graph.shape[0]
    if M == 0:
        return []

    n_components, labels = connected_components(graph, directed=False)

    avalanches = []
    for comp_id in range(n_components):
        member_mask = labels == comp_id
        member_indices = np.where(member_mask)[0]

        nodes = active_node_ids[member_indices]
        times = active_time_ids[member_indices]

        size = len(member_indices)
        t_start = int(times.min())
        t_end = int(times.max())
        duration = t_end - t_start + 1
        unique_nodes = np.unique(nodes)
        spatial_extent = len(unique_nodes)

        if size < min_size or duration < min_duration:
            continue

        # Temporal profile
        temporal_profile = np.zeros(duration, dtype=int)
        for t_val in times:
            temporal_profile[t_val - t_start] += 1

        peak_size = int(temporal_profile.max())
        peak_time = int(np.argmax(temporal_profile))

        # Active nodes per time step (for branching ratio & ATM)
        active_nodes_per_step = []
        for dt in range(duration):
            t_abs = t_start + dt
            mask_t = times == t_abs
            active_nodes_per_step.append(nodes[mask_t])

        mean_act = 0.0
        if activity_values is not None:
            mean_act = float(np.mean(activity_values[member_indices]))

        avalanches.append(Avalanche(
            avalanche_id=len(avalanches),
            size=size,
            duration=duration,
            spatial_extent=spatial_extent,
            peak_size=peak_size,
            peak_time=peak_time,
            t_start=t_start,
            t_end=t_end,
            node_ids=unique_nodes,
            temporal_profile=temporal_profile,
            mean_activity=mean_act,
            active_nodes_per_step=active_nodes_per_step,
        ))

    return avalanches


# =========================================================================
# Main detection API
# =========================================================================

def detect_avalanches(
    timeseries: np.ndarray,
    spatial_adjacency: Union[np.ndarray, sparse.csr_matrix],
    threshold_method: str = "zscore",
    threshold_value: float = 1.0,
    threshold_absolute: bool = False,
    event_type: str = "above_threshold",
    temporal_radius: int = 1,
    min_size: int = 2,
    min_duration: int = 1,
    verbose: bool = True,
) -> AvalancheCatalog:
    """
    Detect neuronal avalanches using spatiotemporal graph connected components.

    Parameters
    ----------
    timeseries : (N, T) array
        Activity matrix. Rows = spatial nodes, columns = time points.
    spatial_adjacency : (N, N) array or sparse matrix
        Spatial adjacency from any of the four builders.
    threshold_method : 'zscore', 'percentile', 'fixed', 'median_absolute'
    threshold_value : float
    threshold_absolute : bool
        If True, threshold on |activity|.
    event_type : str
        'above_threshold', 'threshold_crossing', or 'local_peak'.
    temporal_radius : int
        Max temporal lag for spatiotemporal edges (default 1 TR).
    min_size, min_duration : int
        Minimum avalanche size/duration to retain.
    verbose : bool

    Returns
    -------
    catalog : AvalancheCatalog
    """
    N, T = timeseries.shape

    if not sparse.issparse(spatial_adjacency):
        spatial_adjacency = sparse.csr_matrix(spatial_adjacency)

    threshold, desc = compute_threshold(
        timeseries, threshold_method, threshold_value, threshold_absolute
    )

    binary = _detect_events(
        timeseries, threshold, threshold_method,
        event_type=event_type, absolute=threshold_absolute
    )

    n_active = binary.sum()
    frac_active = n_active / (N * T)

    if verbose:
        print(f"  Threshold: {desc}")
        print(f"  Event type: {event_type}")
        print(f"  Active events: {n_active:,} / {N * T:,} ({frac_active * 100:.1f}%)")

    # Build spatiotemporal graph
    if verbose:
        print(f"  Building spatiotemporal graph (temporal_radius={temporal_radius})...")

    graph, active_node_ids, active_time_ids = build_spatiotemporal_graph(
        binary, spatial_adjacency, temporal_radius
    )

    if verbose:
        n_edges = graph.nnz // 2
        print(f"  Graph: {graph.shape[0]} vertices, {n_edges:,} edges")

    # Activity values for mean_activity computation
    if threshold_method == "zscore":
        ts_z = (timeseries - timeseries.mean(axis=1, keepdims=True)) / (
            timeseries.std(axis=1, keepdims=True) + 1e-10
        )
        if threshold_absolute:
            activity_vals = np.abs(ts_z[active_node_ids, active_time_ids])
        else:
            activity_vals = ts_z[active_node_ids, active_time_ids]
    else:
        if threshold_absolute:
            activity_vals = np.abs(timeseries[active_node_ids, active_time_ids])
        else:
            activity_vals = timeseries[active_node_ids, active_time_ids]

    avalanches = extract_avalanches(
        graph, active_node_ids, active_time_ids,
        activity_values=activity_vals if len(activity_vals) > 0 else None,
        min_size=min_size,
        min_duration=min_duration,
    )

    # Sort by size descending
    avalanches.sort(key=lambda a: a.size, reverse=True)
    for i, av in enumerate(avalanches):
        av.avalanche_id = i

    sizes = np.array([a.size for a in avalanches])
    durations = np.array([a.duration for a in avalanches])
    spatial_extents = np.array([a.spatial_extent for a in avalanches])

    if verbose:
        print(f"  Avalanches found: {len(avalanches)}")
        if len(avalanches) > 0:
            print(f"  Size range: [{sizes.min()}, {sizes.max()}]")
            print(f"  Duration range: [{durations.min()}, {durations.max()}] bins")

    return AvalancheCatalog(
        avalanches=avalanches,
        sizes=sizes,
        durations=durations,
        spatial_extents=spatial_extents,
        n_avalanches=len(avalanches),
        threshold=threshold,
        threshold_method=desc,
        event_type=event_type,
        n_nodes=N,
        n_timepoints=T,
        temporal_radius=temporal_radius,
    )


# =========================================================================
# Classic (temporal-only) detection for comparison
# =========================================================================

def detect_avalanches_classic(
    timeseries: np.ndarray,
    threshold_method: str = "zscore",
    threshold_value: float = 1.0,
    threshold_absolute: bool = False,
    event_type: str = "above_threshold",
    verbose: bool = True,
) -> AvalancheCatalog:
    """
    Classic (non-spatial) avalanche detection (Shriki 2013 / Tagliazucchi 2012).

    Defines avalanches as contiguous runs of time bins where at least one
    node is suprathreshold, separated by fully silent bins. Equivalent to
    graph-based detection with full spatial connectivity.
    """
    N, T = timeseries.shape

    threshold, desc = compute_threshold(
        timeseries, threshold_method, threshold_value, threshold_absolute
    )

    binary = _detect_events(
        timeseries, threshold, threshold_method,
        event_type=event_type, absolute=threshold_absolute
    )

    active_per_bin = binary.sum(axis=0)
    is_active_bin = active_per_bin > 0

    avalanches = []
    in_avalanche = False
    t_start = 0

    for t in range(T):
        if is_active_bin[t] and not in_avalanche:
            in_avalanche = True
            t_start = t
        elif not is_active_bin[t] and in_avalanche:
            in_avalanche = False
            _append_classic_avalanche(
                avalanches, binary, t_start, t - 1
            )

    if in_avalanche:
        _append_classic_avalanche(avalanches, binary, t_start, T - 1)

    sizes = np.array([a.size for a in avalanches]) if avalanches else np.array([])
    durations = np.array([a.duration for a in avalanches]) if avalanches else np.array([])
    spatial_extents = np.array([a.spatial_extent for a in avalanches]) if avalanches else np.array([])

    if verbose:
        print(f"  [Classic] Threshold: {desc}")
        print(f"  [Classic] Avalanches: {len(avalanches)}")
        if len(avalanches) > 0:
            print(f"  [Classic] Size range: [{sizes.min()}, {sizes.max()}]")

    return AvalancheCatalog(
        avalanches=avalanches,
        sizes=sizes,
        durations=durations,
        spatial_extents=spatial_extents,
        n_avalanches=len(avalanches),
        threshold=threshold,
        threshold_method=f"classic: {desc}",
        event_type=event_type,
        n_nodes=N,
        n_timepoints=T,
        temporal_radius=0,
    )


def _append_classic_avalanche(avalanches, binary, t_start, t_end):
    """Helper to extract a classic avalanche between t_start and t_end."""
    bin_slice = binary[:, t_start:t_end + 1]
    temporal_profile = bin_slice.sum(axis=0).astype(int)
    size = int(temporal_profile.sum())
    duration = t_end - t_start + 1
    nodes_involved = np.where(bin_slice.any(axis=1))[0]

    if size >= 2:
        active_nodes_per_step = []
        for dt in range(duration):
            active_nodes_per_step.append(
                np.where(bin_slice[:, dt])[0]
            )

        avalanches.append(Avalanche(
            avalanche_id=len(avalanches),
            size=size,
            duration=duration,
            spatial_extent=len(nodes_involved),
            peak_size=int(temporal_profile.max()),
            peak_time=int(np.argmax(temporal_profile)),
            t_start=t_start,
            t_end=t_end,
            node_ids=nodes_involved,
            temporal_profile=temporal_profile,
            active_nodes_per_step=active_nodes_per_step,
        ))
