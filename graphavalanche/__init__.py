"""
GraphAvalanche: Neuronal Avalanche Detection and Criticality Analysis for fMRI.

A reference-quality Python library implementing the complete pipeline for
detecting neuronal avalanches and assessing brain criticality from resting-state
fMRI data. Combines graph-based spatiotemporal avalanche detection with
rigorous statistical validation.

Modules
-------
detection : Spatiotemporal graph construction and avalanche extraction
powerlaw : Discrete power-law fitting (CSN 2009 + doubly-truncated MLE)
criticality : Branching ratio (conventional + MR estimator), exponent relations
shape_collapse : Automated shape collapse with gamma optimization
surrogates : Phase-shuffled, IAAFT, multivariate, circular-shift surrogates
atm : Avalanche Transition Matrices (Sorrentino et al. 2021)
sensitivity : Threshold sensitivity analysis
clinical : Per-subject pipeline and group-level comparison
viz : Publication-quality visualization

References
----------
Tagliazucchi et al. (2012) Front Physiol 3:15
Shriki et al. (2013) J Neurosci 33:7079-7090
Clauset, Shalizi & Newman (2009) SIAM Rev 51:661-703
Wilting & Priesemann (2018) Nat Commun 9:2325
Sorrentino et al. (2021) eLife 10:e67400
Friedman et al. (2012) Phys Rev Lett 108:208102
"""

__version__ = "0.1.0"
__author__ = "GraphAvalanche Contributors"

from .detection import (
    Avalanche,
    AvalancheCatalog,
    detect_avalanches,
    detect_avalanches_classic,
    adjacency_from_sc,
    adjacency_from_coordinates,
    adjacency_from_parcellation,
    adjacency_full,
)

from .powerlaw import (
    PowerLawFit,
    fit_powerlaw_discrete,
    fit_powerlaw_doubly_truncated,
    bootstrap_powerlaw_pvalue,
    compare_distributions,
    sensitivity_xmin,
)

from .criticality import (
    compute_branching_ratio,
    compute_branching_ratio_mr,
    compute_exponent_relation,
    compute_dcc,
    fit_size_duration_scaling,
    analyze_criticality,
)

from .shape_collapse import (
    compute_shape_collapse,
    optimize_gamma_collapse,
)

from .surrogates import (
    generate_phase_surrogates,
    generate_multivariate_phase_surrogates,
    generate_iaaft_surrogates,
    generate_circular_shift_surrogates,
    surrogate_criticality_test,
)

from .atm import (
    compute_atm,
    atm_sc_correlation,
)

from .sensitivity import (
    threshold_sensitivity_analysis,
)

from .clinical import (
    subject_criticality_profile,
    group_comparison,
)
