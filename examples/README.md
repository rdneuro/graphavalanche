# GraphAvalanche - Practical Examples

This directory contains 5 Python scripts demonstrating comprehensive usage of the GraphAvalanche library for neuronal avalanche detection and criticality analysis in resting-state fMRI data.

## Directory Structure

```
examples/
├── README.md                           # This file
├── 01_basic_avalanche_detection.py    # Basic detection, adjacency comparison
├── 02_full_criticality_analysis.py    # Full analysis, criticality profile
├── 03_group_comparison.py              # Statistical comparison between groups
├── 04_surrogate_testing.py             # Validation with surrogate data
├── 05_advanced_visualization.py        # Publication-quality visualizations
├── subjects/                            # Subject data (you populate this)
│   ├── sub-001/
│   │   ├── fmri/
│   │   │   ├── timeseries.npy               # (390, 200) - raw timeseries
│   │   │   ├── timeseries_zscored.npy       # (200, 390) - z-scored, transposed
│   │   │   ├── connectivity_correlation.npy  # (200, 200) - functional connectivity
│   │   │   └── labels.json                   # ROI labels metadata
│   │   └── dmri/
│   │       ├── connectivity_count.npy        # (200, 200) - raw streamline counts
│   │       └── connectivity_sift2.npy        # (200, 200) - SIFT2-filtered SC
│   ├── sub-002/
│   │   ├── fmri/...
│   │   └── dmri/...
│   ├── sub-003/
│   ├── sub-004/
│   ├── sub-005/
│   └── sub-006/
└── output/                              # Automatically generated outputs
```

## Data Format Specifications

### Parcellation
- **Atlas:** Schaefer-200 (7 networks, 200 ROIs)
- **Resolution:** 2mm MNI space
- All subjects use identical parcellation for consistency

### fMRI Timeseries

**timeseries.npy** (raw):
- Shape: `(390, 200)` → (n_timepoints, n_rois)
- Format: Raw BOLD timeseries extracted from parcellation
- Units: Arbitrary intensity units from fMRI
- **Not used in examples** (we use z-scored version)

**timeseries_zscored.npy** (preprocessed):
- Shape: `(200, 390)` → (n_rois, n_timepoints)
- Format: Z-scored per ROI, transposed for GraphAvalanche
- **This is the primary input for all examples**
- Z-scoring formula: `(x - mean) / std` per ROI timecourse

**connectivity_correlation.npy**:
- Shape: `(200, 200)` → (n_rois, n_rois)
- Format: Pearson correlation matrix (functional connectivity)
- Range: [-1, 1]
- **Not used in examples** (optional, for FC-SC coupling analysis)

**labels.json**:
- Format: JSON file with ROI metadata
- Contents: ROI names, network assignments, coordinates
- **Not used in examples** (optional, for visualization labels)

### dMRI Structural Connectivity

**connectivity_count.npy**:
- Shape: `(200, 200)` → (n_rois, n_rois)
- Format: Raw streamline counts from tractography
- **Not used in examples** (unfiltered, biased by length)

**connectivity_sift2.npy**:
- Shape: `(200, 200)` → (n_rois, n_rois)
- Format: SIFT2-filtered streamline weights
- Units: SIFT2-weighted streamline density
- **Primary structural adjacency input for all examples**
- SIFT2 corrects for length bias and fiber volume

## Loading Data in Scripts

All example scripts expect this exact structure:

```python
import numpy as np
from pathlib import Path

SUBJECTS_DIR = Path("subjects")
SUBJECT_ID = "sub-001"

# Load z-scored timeseries (200, 390)
ts_file = SUBJECTS_DIR / SUBJECT_ID / "fmri" / "timeseries_zscored.npy"
timeseries = np.load(ts_file)
# Shape: (200, 390) → (n_rois, n_timepoints)

# Load SIFT2 structural connectivity (200, 200)
sc_file = SUBJECTS_DIR / SUBJECT_ID / "dmri" / "connectivity_sift2.npy"
sc = np.load(sc_file)
# Shape: (200, 200) → (n_rois, n_rois)
```

**Note:** The example scripts as provided use placeholder filenames. Update the file paths in each script:
- Change `"timeseries_schaefer100.npy"` → `"timeseries_zscored.npy"`
- Change `"sc_schaefer100_sift2.npy"` → `"connectivity_sift2.npy"`
- Update `n_nodes = 100` → `n_nodes = 200`

## Example Scripts Overview

### 01_basic_avalanche_detection.py

**Objective:** Introduction to avalanche detection with different spatial adjacency methods.

**Key Concepts:**
- Avalanche detection as connected components in spatiotemporal graphs
- Comparison of adjacencies: structural, distance-based, full connectivity
- Exploration of `AvalancheCatalog` data structure
- Visualization of size and duration distributions

**Core Functions:**
- `detect_avalanches()`: core detection algorithm
- `adjacency_from_sc()`: structural connectivity adjacency
- `adjacency_full()`: full connectivity (classic method)

**Outputs:**
- Comparative table of methods
- Figure: P(S) and P(D) distributions for each method
- Catalog statistics

**Runtime:** ~30-60 seconds (200 ROIs vs 100 in original)

---

### 02_full_criticality_analysis.py

**Objective:** Complete pipeline to map a subject onto the subcritical-critical-supercritical spectrum.

**Key Concepts:**
- Power-law fitting (discrete MLE + doubly-truncated)
- Size-duration scaling: ⟨S⟩ ~ D^γ
- Branching ratio: conventional + MR estimator
- Exponent relation (crackling noise)
- Shape collapse
- Regime classification (subcritical/critical/supercritical)

**Core Functions:**
- `subject_criticality_profile()`: complete one-shot analysis
- `fit_powerlaw_discrete()`: MLE fitting
- `compute_branching_ratio_mr()`: MR estimator (robust for fMRI)
- `optimize_gamma_collapse()`: shape collapse optimization

**Outputs:**
- Criticality panel (6 subplots)
- Criticality spectrum
- Profile .npz file
- Regime classification with interpretation

**Runtime:** ~1-3 minutes (scales with n_avalanches)

---

### 03_group_comparison.py

**Objective:** Statistical comparison between clinical groups (e.g., controls vs patients).

**Key Concepts:**
- Per-subject analysis (superior to pooling)
- Non-parametric tests (Mann-Whitney U)
- Effect sizes (Cohen's d, rank-biserial)
- Bonferroni correction for multiple comparisons
- Group visualizations (violin plots, parameter space)

**Core Functions:**
- `group_comparison()`: statistical tests between groups
- `plot_group_comparison()`: official visualization

**Outputs:**
- Statistical comparison table (p-values, effect sizes)
- Violin plots of metrics by group
- Parameter space plot (σ vs τ)
- Individual .npz files and summary

**Runtime:** ~2-10 minutes (depends on n_subjects)

**Configuration:** Modify `GROUPS` dict at script start:
```python
GROUPS = {
    "Controls": ["sub-001", "sub-002", "sub-003"],  # Group 1
    "Patients": ["sub-004", "sub-005", "sub-006"],  # Group 2
}
```

---

### 04_surrogate_testing.py

**Objective:** Validate that criticality signatures are not statistical artifacts.

**Key Concepts:**
- 4 surrogate types (phase, multivariate phase, IAAFT, circular shift)
- Specific null hypotheses for each type
- Statistical tests (p-values, z-scores)
- Interpretation: σ_real >> σ_surrogates indicates genuine criticality

**Core Functions:**
- `generate_phase_surrogates()`: H₀: linear autocorrelation
- `generate_multivariate_phase_surrogates()`: H₀: linear multivariate dynamics
- `generate_iaaft_surrogates()`: H₀: Gaussian + static nonlinearity
- `generate_circular_shift_surrogates()`: H₀: no inter-regional synchrony
- `compare_with_surrogates()`: complete pipeline

**Outputs:**
- Histograms of surrogate distributions vs real
- Boxplots comparing surrogate types
- Table of p-values and z-scores
- Results .npz file

**Runtime:** ~5-45 minutes (depends on N_SURROGATES)

**Note:** Script uses N_SURROGATES=100 by default (demonstration). For publication, use ≥1000.

---

### 05_advanced_visualization.py

**Objective:** Publication-quality visualizations and parameter sensitivity analysis.

**Key Concepts:**
- Complete criticality panel (6 subplots)
- Avalanche raster plot (spatiotemporal)
- Threshold sensitivity landscape
- ATM (Avalanche Transition Matrix)
- Parameter robustness validation

**Core Functions:**
- `plot_criticality_panel()`: standard figure for papers
- `plot_avalanche_raster()`: spatiotemporal visualization
- `threshold_parameter_sweep()`: sensitivity analysis
- `compute_atm()`: avalanche transition matrix
- `plot_threshold_sensitivity()`: sensitivity landscape

**Outputs:**
- Complete criticality panel (300 DPI)
- Avalanche raster plot
- Threshold sensitivity plots (4 panels)
- ATM heatmap + SC correlation

**Runtime:** ~3-8 minutes (threshold sweep is slow)

---

## Recommended Workflow

### For a New Dataset:

**1. Initial Exploration:**
```bash
python 01_basic_avalanche_detection.py
```
- Understand differences between adjacency methods
- Verify data loads correctly
- Explore avalanche distributions

**2. Individual Analysis:**
```bash
python 02_full_criticality_analysis.py
```
- Obtain complete criticality profile
- Classify regime (subcritical/critical/supercritical)
- Validate exponent relation

**3. Advanced Visualizations:**
```bash
python 05_advanced_visualization.py
```
- Create publication-quality figures
- Analyze threshold sensitivity (**CRITICAL**)
- Validate with ATM-SC correlation

**4. Surrogate Validation:**
```bash
python 04_surrogate_testing.py
```
- Confirm criticality is not artifact
- Use multiple surrogate types
- Increase N_SURROGATES for publication

**5. Group Comparison:**
```bash
python 03_group_comparison.py
```
- Compare controls vs patients
- Calculate effect sizes
- Generate group visualizations

### For Publication:

1. Run threshold sensitivity (example 05) to choose optimal threshold
2. Use N_SURROGATES ≥ 1000 in example 04
3. Report all detection parameters
4. Include criticality panel (example 02 or 05)
5. Show ATM-SC correlation as anatomical validation

## Critical Parameters

### Avalanche Detection

```python
detect_avalanches(
    timeseries,                  # (200, 390) array, z-scored
    spatial_adjacency,           # (200, 200) adjacency matrix
    threshold_method="zscore",   # "zscore" or "absolute"
    threshold_value=1.0,         # 1.0 σ (typical: 0.5-2.0)
    event_type="above_threshold", # or "threshold_crossing", "local_peak"
    temporal_radius=1,           # TRs (typically 1)
)
```

**Recommendations:**
- `threshold_value`: 1.0 σ is standard, but test sensitivity ([0.5, 2.0])
- `event_type`: "above_threshold" most common
- `temporal_radius`: 1 TR for parcellated fMRI

### Spatial Adjacency

```python
# RECOMMENDED: Structural connectivity
adj = adjacency_from_sc(sc, threshold=0)  # Use all connections

# Alternative: Distance-based (if you have coordinates)
adj = adjacency_from_distance(coords, distance_threshold=40.0)  # mm

# Baseline: Full connectivity (classic method)
adj = adjacency_full(n_nodes)
```

**For Schaefer-200:**
- SC density typically: 5-15% (sparse)
- Distance threshold (if used): 30-50mm
- Full connectivity recovers Shriki et al. 2013 method

## Troubleshooting

### Error: "File not found"
- Verify directory structure matches `tree.txt`
- Confirm `.npy` files exist with exact names
- Check paths: `subjects/{sub}/fmri/timeseries_zscored.npy`

### Few Avalanches Detected (n < 100)
- Reduce threshold (e.g., 0.5 σ instead of 1.0 σ)
- Verify timeseries are z-scored (check std ≈ 1.0)
- Check SC matrix has connections (density > 0)
- For Schaefer-200: expect 2-5x more avalanches than Schaefer-100

### Inconsistent Exponents
- Normal for parcellated fMRI (finite-size effects)
- Use doubly-truncated fits (Deluca & Corral 2013)
- Check threshold sensitivity
- DCC (κ) > 0.2 indicates deviation from crackling relation

### Memory Issues (Schaefer-200)
- 200 ROIs × 390 TRs is larger than 100 ROIs examples
- Reduce N_SURROGATES if needed (100 for testing)
- Use fewer thresholds in sweep (e.g., step 0.2 instead of 0.1)
- Expected peak memory: ~2-4 GB per subject

### Performance Optimization
- Schaefer-200 is 4x slower than Schaefer-100 (200² vs 100²)
- Parallelize subjects in group analysis
- Use sparse matrices for SC (scipy.sparse.csr_matrix)
- Cache intermediate results (.npz profiles)

## Data Quality Checks

Before running examples, verify:

**Timeseries:**
```python
ts = np.load("subjects/sub-001/fmri/timeseries_zscored.npy")
print(f"Shape: {ts.shape}")  # Should be (200, 390)
print(f"Mean: {ts.mean(axis=1).mean():.3f}")  # Should be ~0.0
print(f"Std: {ts.std(axis=1).mean():.3f}")    # Should be ~1.0
```

**Structural Connectivity:**
```python
sc = np.load("subjects/sub-001/dmri/connectivity_sift2.npy")
print(f"Shape: {sc.shape}")  # Should be (200, 200)
print(f"Density: {(sc > 0).sum() / sc.size:.3f}")  # Typical: 0.05-0.15
print(f"Symmetric: {np.allclose(sc, sc.T)}")  # Should be True
```

## Expected Results (Schaefer-200)

Typical metrics for healthy resting-state fMRI:

- **n_avalanches:** 500-2000 (threshold dependent)
- **τ (size exponent):** 1.4-1.8
- **α (duration exponent):** 1.8-2.4
- **γ (scaling exponent):** 1.2-1.4
- **σ_MR (branching ratio):** 0.95-1.05 (critical range)
- **DCC (κ):** < 0.1 (consistent with crackling relation)
- **ATM-SC correlation:** > 0.3 (anatomically guided)

**Note:** Values vary with:
- Parcellation resolution (200 vs 100 ROIs)
- TR (repetition time)
- Preprocessing pipeline
- Clinical population

## Citations

If using these examples in publications:

```bibtex
@software{graphavalanche2025,
  title = {GraphAvalanche: Neuronal Avalanche Detection and Criticality Analysis},
  author = {...},
  year = {2025},
  url = {https://github.com/rdneuro/graphavalanche}
}
```

And cite relevant methodological references:
- Tagliazucchi et al. (2012) *Front Physiol* 3:15 — spatiotemporal avalanches
- Shriki et al. (2013) *J Neurosci* 33:7079-7090 — classic method
- Wilting & Priesemann (2018) *Nat Commun* 9:2325 — MR estimator
- Sorrentino et al. (2021) *eLife* 10:e67400 — ATM
- Xu et al. (2022) *Hum Brain Mapp* 43:2534-2553 — per-subject analysis
- Deluca & Corral (2013) *Acta Geophys* 61:1351-1394 — doubly-truncated fitting

## File Modifications Required

The provided example scripts use placeholder filenames. Update in each script:

**In all scripts, change:**
```python
# OLD (placeholder):
ts_file = sub_dir / "fmri" / "timeseries_schaefer100.npy"
sc_file = sub_dir / "dmri" / "sc_schaefer100_sift2.npy"

# NEW (actual structure):
ts_file = sub_dir / "fmri" / "timeseries_zscored.npy"
sc_file = sub_dir / "dmri" / "connectivity_sift2.npy"
```

**Verify timeseries shape:**
```python
# After loading:
timeseries = np.load(ts_file)
assert timeseries.shape == (200, 390), f"Expected (200, 390), got {timeseries.shape}"
```

## Support and Contact

For questions about the examples:
1. Check inline documentation in scripts (detailed comments)
2. Consult main repository README
3. Open issue at: https://github.com/rdneuro/graphavalanche/issues

## License

Examples distributed under MIT License with GraphAvalanche.

---

**Last Updated:** February 2025  
**GraphAvalanche Version:** 0.1.0  
**Python:** ≥3.8  
**Data:** Schaefer-200 parcellation, 390 TRs, 6 subjects
