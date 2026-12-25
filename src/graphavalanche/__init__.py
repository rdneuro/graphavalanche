"""graphavalanche: neuronal avalanches as connected components of a spatiotemporal graph."""

__version__ = "0.2.0"

from .atm import atm_sc_correlation, compute_atm
from .clinical import group_comparison, subject_criticality_profile
from .criticality import (analyze_criticality, classify_regime, compute_branching_ratio,
                          compute_branching_ratio_mr, compute_dcc, compute_exponent_relation,
                          compute_functional_ei_ratio, compute_kappa, fit_size_duration_scaling,
                          summarize)
from .detection import (Avalanche, AvalancheCatalog, MergedAvalanchesWarning, adjacency_from_coordinates,
                        adjacency_from_parcellation, adjacency_from_sc, adjacency_full,
                        build_spatiotemporal_graph, compute_threshold, detect_avalanches,
                        detect_avalanches_classic, extract_avalanches)
from .powerlaw import (PowerLawFit, bootstrap_powerlaw_pvalue, compare_distributions,
                       fit_powerlaw_discrete, fit_powerlaw_doubly_truncated, sample_powerlaw,
                       sensitivity_xmin)
from .sensitivity import threshold_sensitivity_analysis
from .shape_collapse import compute_shape_collapse, optimize_gamma_collapse
from .surrogates import (generate_circular_shift_surrogates, generate_iaaft_surrogates,
                         generate_multivariate_phase_surrogates, generate_phase_surrogates,
                         surrogate_criticality_test)
from .synthetic import (bold_from_activity, branching_network, example_subject, galton_watson,
                        modular_connectome)

__all__ = [
    "Avalanche", "AvalancheCatalog", "MergedAvalanchesWarning", "PowerLawFit",
    "adjacency_from_coordinates", "adjacency_from_parcellation", "adjacency_from_sc",
    "adjacency_full", "analyze_criticality", "atm_sc_correlation", "bold_from_activity",
    "bootstrap_powerlaw_pvalue", "branching_network", "build_spatiotemporal_graph",
    "classify_regime", "compare_distributions", "compute_atm", "compute_branching_ratio",
    "compute_branching_ratio_mr", "compute_dcc", "compute_exponent_relation",
    "compute_functional_ei_ratio", "compute_kappa", "compute_shape_collapse", "compute_threshold",
    "detect_avalanches", "detect_avalanches_classic", "example_subject", "extract_avalanches",
    "fit_powerlaw_discrete", "fit_powerlaw_doubly_truncated", "fit_size_duration_scaling",
    "galton_watson", "generate_circular_shift_surrogates", "generate_iaaft_surrogates",
    "generate_multivariate_phase_surrogates", "generate_phase_surrogates", "group_comparison",
    "modular_connectome", "optimize_gamma_collapse", "sample_powerlaw", "sensitivity_xmin",
    "subject_criticality_profile", "summarize", "surrogate_criticality_test",
    "threshold_sensitivity_analysis",
]
