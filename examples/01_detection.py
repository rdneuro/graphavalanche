"""Detect avalanches, and see what the spatial graph and the event definition change.

Runs on a synthetic subject. To use your own data, replace ``timeseries`` with a (nodes, time)
array and ``sc`` with your structural connectivity, in the same order of nodes.
"""
# %% Data
from pathlib import Path

import graphavalanche as ga
from graphavalanche import viz

OUT = Path(__file__).resolve().parent / "output"
subject = ga.example_subject(m=0.98, seed=1)
timeseries, sc = subject["timeseries"], subject["sc"]

# %% Spatial graph: keep the strongest 3% of the connections
graph = ga.adjacency_from_sc(sc, density=0.03)
catalog = ga.detect_avalanches(timeseries, graph, verbose=True)
viz.plot_avalanche_raster(timeseries, catalog, save_path=OUT / "01_raster.png")

# %% Other spatial graphs
near = ga.adjacency_from_coordinates(subject["coords"], radius=20)
for name, adjacency in (("strongest 3% of SC", graph), ("nodes within 20 mm", near),
                        ("strongest 10% of SC", ga.adjacency_from_sc(sc, density=0.10))):
    c = ga.detect_avalanches(timeseries, adjacency)
    print(f"{name:22s} {c.n_avalanches:4d} avalanches, "
          f"largest {c.sizes[0] / c.metadata['n_events']:.0%} of the events")

# %% Against the classic definition, which only looks at time
# At z > 1 some node is always active and the classic method sees almost one avalanche; it needs
# a higher threshold to separate them.
high = ga.detect_avalanches(timeseries, graph, threshold_value=2.2)
classic = ga.detect_avalanches_classic(timeseries, threshold_value=2.2)
viz.plot_method_comparison(high, classic, ga.analyze_criticality(high, timeseries),
                           ga.analyze_criticality(classic, timeseries),
                           save_path=OUT / "01_methods.png")

# %% Event definitions
for event_type in ("above_threshold", "threshold_crossing", "local_peak"):
    c = ga.detect_avalanches(timeseries, graph, event_type=event_type)
    print(f"{event_type:20s} {c.metadata['n_events']:6d} events {c.n_avalanches:5d} avalanches")
