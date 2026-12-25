import warnings

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

import graphavalanche as ga
from graphavalanche.detection import MergedAvalanchesWarning, _detect_events, zscore

PATH = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], float)      # 0-1, 2-3


def detect(events, adjacency, **kw):
    return ga.detect_avalanches(np.asarray(events, float), adjacency, "fixed", 0.5, **kw)


def test_simultaneous_events_of_unconnected_nodes_are_two_avalanches():
    x = np.zeros((4, 6))
    x[0, 1] = x[1, 2] = x[2, 1] = x[3, 2] = 1
    c = detect(x, PATH)
    assert c.n_avalanches == 2 and list(c.sizes) == [2, 2]
    assert sorted(tuple(a.node_ids) for a in c.avalanches) == [(0, 1), (2, 3)]
    assert detect(x, ga.adjacency_full(4)).n_avalanches == 1


def test_fields_of_one_avalanche():
    x = np.zeros((4, 8))
    x[0, 2:5] = 1
    x[1, 3] = 2
    a = detect(x, PATH).avalanches[0]
    assert (a.size, a.duration, a.spatial_extent, a.peak_size, a.peak_time) == (4, 3, 2, 2, 1)
    assert (a.t_start, a.t_end) == (2, 4)
    assert list(a.temporal_profile) == [1, 2, 1]
    assert [list(n) for n in a.active_nodes_per_step] == [[0], [0, 1], [0]]
    assert a.mean_activity == pytest.approx(5 / 4)


@pytest.mark.parametrize("radius", [1, 2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_components_match_a_brute_force_graph(seed, radius):
    rng = np.random.default_rng(seed)
    x = rng.random((12, 40)) < 0.18
    a = rng.random((12, 12)) < 0.2
    a = np.triu(a, 1) | np.triu(a, 1).T
    nodes, times = np.nonzero(x)
    near = np.abs(times[:, None] - times) <= radius
    link = near & (a[np.ix_(nodes, nodes)] | (nodes[:, None] == nodes))
    n, labels = connected_components(sparse.csr_matrix(link), directed=False)
    c = detect(x, a.astype(float), temporal_radius=radius, min_size=1)
    assert sorted(np.bincount(labels)) == sorted(c.sizes)


@pytest.mark.parametrize("event_type", ["above_threshold", "threshold_crossing", "local_peak"])
def test_classic_is_the_complete_graph(event_type):
    x = np.random.default_rng(3).standard_normal((6, 400))
    full = ga.detect_avalanches(x, ga.adjacency_full(6), threshold_value=1.6, event_type=event_type)
    classic = ga.detect_avalanches_classic(x, threshold_value=1.6, event_type=event_type)
    assert [(a.t_start, a.t_end, a.size) for a in full.avalanches] == \
           [(a.t_start, a.t_end, a.size) for a in classic.avalanches]
    np.testing.assert_array_equal(full.avalanches[0].node_ids, classic.avalanches[0].node_ids)


def test_every_event_is_in_the_catalog_or_dropped():
    x = np.random.default_rng(0).standard_normal((30, 200))
    c = ga.detect_avalanches(x, ga.adjacency_from_coordinates(np.arange(30)[:, None] * [1, 0, 0], 1.0),
                             min_size=3)
    dropped = sum(p.sum() for p, _ in c.metadata["dropped_profiles"])
    assert c.sizes.sum() + dropped == c.metadata["n_events"]
    assert c.sizes.min() >= 3 and list(c.sizes) == sorted(c.sizes, reverse=True)


def test_event_definitions():
    y = np.array([[0, 2, 3, 3, 2, 0, 2, 0, 4.0]])
    assert list(np.flatnonzero(_detect_events(y, 1, "above_threshold"))) == [1, 2, 3, 4, 6, 8]
    assert list(np.flatnonzero(_detect_events(y, 1, "threshold_crossing"))) == [1, 6, 8]
    peaks = np.flatnonzero(_detect_events(y, 1, "local_peak"))
    assert len(peaks) == 2 and peaks[0] in (2, 3) and peaks[1] == 6        # plateau once, no edge


def test_absolute_threshold_sees_negative_peaks():
    x = np.zeros((2, 30))
    x[:, 10] = -5
    adj = ga.adjacency_full(2)
    assert detect(x, adj).n_avalanches == 0
    for kind in ("above_threshold", "local_peak"):
        assert detect(x, adj, threshold_absolute=True, event_type=kind).n_avalanches == 1


def test_thresholds():
    x = np.random.default_rng(0).standard_normal((5, 1000)) * 3 + 10
    assert ga.compute_threshold(x, "percentile", 90)[0] == pytest.approx(np.percentile(x, 90))
    assert ga.compute_threshold(x, "median_absolute", 2)[0] == pytest.approx(16, abs=0.5)
    with pytest.raises(ValueError, match="threshold method"):
        ga.compute_threshold(x, "nonsense")


def test_flat_node_gives_no_events_and_a_warning():
    x = np.random.default_rng(0).standard_normal((3, 100))
    x[1] = 7.3
    with pytest.warns(UserWarning, match="never change"):
        z = zscore(x)
    assert (z[1] == 0).all()


def test_bad_input():
    x = np.zeros((4, 50))
    with pytest.raises(ValueError, match="transposed"):
        ga.detect_avalanches(x, ga.adjacency_full(50))
    x[2, 3] = np.nan
    with pytest.raises(ValueError, match="node 2"):
        ga.detect_avalanches(x, ga.adjacency_full(4))


def test_silence_gives_an_empty_catalog():
    c = detect(np.zeros((4, 50)), PATH)
    assert c.n_avalanches == 0 and len(c.sizes) == 0
    assert ga.analyze_criticality(c)["error"] == "insufficient_avalanches"


def test_adjacency_from_sc():
    sc = np.array([[5, 1.0, 0], [3, 0, 0.2], [0, 0, 0]])
    a = ga.adjacency_from_sc(sc).toarray()
    np.testing.assert_array_equal(a, [[0, 1, 0], [1, 0, 1], [0, 1, 0]])      # symmetric, 0 or 1
    np.testing.assert_array_equal(ga.adjacency_from_sc(sc, threshold=0.5).toarray()[1], [1, 0, 0])
    assert ga.adjacency_from_sc(sc, binary=False).toarray()[0, 1] == 2
    with pytest.raises(ValueError, match="negative"):
        ga.adjacency_from_sc(-sc)


def test_density_keeps_the_strongest_edges():
    w = np.random.default_rng(0).random((40, 40))
    w = w + w.T
    a = ga.adjacency_from_sc(w, density=0.1).toarray()
    i, j = np.triu_indices(40, 1)
    kept = a[i, j] > 0
    assert kept.sum() == round(0.1 * len(i))
    assert w[i, j][kept].min() >= w[i, j][~kept].max()
    with pytest.warns(UserWarning, match="less than the density"):
        ga.adjacency_from_sc(PATH, density=0.9)


def test_adjacency_from_parcellation():
    v = np.zeros((6, 6, 6), int)
    v[0:2, 0:2, 0:2], v[2:4, 0:2, 0:2], v[4:6, 2:4, 0:2] = 10, 20, 35
    np.testing.assert_array_equal(ga.adjacency_from_parcellation(v).toarray(),
                                  [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    assert ga.adjacency_from_parcellation(v, 18).toarray()[1, 2] == 1        # they share an edge


def test_merged_avalanches_are_announced():
    s = ga.example_subject(seed=0, n_nodes=100, n_timepoints=200)
    with pytest.warns(MergedAvalanchesWarning):
        ga.detect_avalanches(s["timeseries"], ga.adjacency_full(100), threshold_value=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ga.detect_avalanches(s["timeseries"], ga.adjacency_from_sc(s["sc"], density=0.02))
