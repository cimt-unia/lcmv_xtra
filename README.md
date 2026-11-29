# LCMV Source Reconstruction

Linearly Constrained Minimum Variance (LCMV) beamforming for high-density EEG source reconstruction. This library provides a fully automated pipeline optimized for the BEL 280-channel system, featuring atlas-constrained inverse modeling, physics-informed neural beamforming, subject-specific BEM/FEM forward models, and batch-ready tensor assembly.

<br>

#### Key Features

- **BEL 280 Coregistration**: Automated alignment using bundled `.gpsc` digitized electrode coordinates with ICP refinement and outlier rejection.
- **Three Forward Models**:
  - *fsaverage (`avg_`)*: Template-space BEM — fastest, group-level priors.
  - *Native T1 BEM (`bem_`)*: Subject-specific anatomy via FreeSurfer/MNE.
  - *SimNIBS FEM (`fem_`)*: Highest-fidelity volume conduction from FEM meshes.
- **Two Data Types**: `continuous` (raw FIF → single covariance) and `epochs` (pre-epoched FIF → per-epoch covariance windows).
- **Four ROI Strategies**:
  - *Posthoc*: Full volumetric LCMV → post-hoc CIMT 448-ROI extraction.
  - *Atlas-constrained*: Forward model reduced to 448 CIMT ROIs *before* inversion (prevents intra-ROI cancellation).
  - *Custom MNI*: User-defined MNI coordinates → sphere/single-voxel extraction.
  - *Custom→Atlas*: Custom coordinates mapped onto the nearest atlas ROIs.
- **Neural Beamformer (PyTorch)**: Physics-constrained autoencoder that refines analytical LCMV weights via reconstruction + variance loss (`[ml]` extra).
- **Batch Tensor Assembly**: Parallel multi-subject processing with automatic resampling into 3D `(S,R,T)` or 4D `(S,R,E,T)` `.npz` tensors.
- **Connectivity & Viz**: WPLI connectivity, CIMT motor-network metadata, MNI/ROI/PSD plotting.
- **Self-Contained**: CIMT atlas, channel montage, and fsaverage utilities bundled in the package.

> **Note**: Optimized for BEL 280-channel EEG, but adaptable to other high-density setups. The bundled atlas is **CIMT Unified (448 ROIs)** — the only atlas shipped in `data/`.

<br>

## Installation

### Core (Analytical Pipelines Only)
```bash
pip install git+https://github.com/cimt-unia/lcmv_xtra.git
```

### With Neural Beamformer Support
The neural beamformer requires PyTorch and is installed as an optional dependency:
```bash
pip install "git+https://github.com/cimt-unia/lcmv_xtra.git[ml]"
```

### Jupyter / Colab
```python
!pip install --user "git+https://github.com/cimt-unia/lcmv_xtra.git[ml]"
```

<br>

## Quick Start

### Step 1: One-Time Project Setup
```python
from lcmv_xtra import download_fsaverage

fs_dir = '/path/to/fsaverage'
download_fsaverage(fs_dir)  # Downloads anatomy, generates BEM + 5mm volume source space
```

### Step 2: Source Estimation

Choose the strategy that best fits your analysis:

#### Option A: Atlas-Constrained LCMV (Recommended for CIMT)
Reduces the forward model to 448 CIMT ROIs *before* computing beamformer weights. Output is directly `(448, T)` — no post-hoc extraction needed.
```python
from lcmv_xtra import execute_source_estimation_atlas

metadata = execute_source_estimation_atlas(
    project_base='/path/to/bids_root',
    subject_id='sub-01',
    task='move',
    ica_file_path='derivatives/ica/sub-01_task-move_ica.fif',
    fsaverage_dir=fs_dir,
)
# Output: source_estimate_LCMV.h5 with shape (448, n_times)
```

#### Option B: Neural Beamformer (PyTorch)
Refines analytical LCMV weights using a physics-constrained autoencoder. Requires `[ml]` install.
```python
from lcmv_xtra import execute_source_estimation_atlas_pytorch

metadata = execute_source_estimation_atlas_pytorch(
    project_base='/path/to/bids_root',
    subject_id='sub-01',
    task='move',
    ica_file_path='derivatives/ica/sub-01_task-move_ica.fif',
    fsaverage_dir=fs_dir,
    nn_epochs=20000,  # Early stopping enabled (patience=10)
)
# Saves both W_analytical.npy and W_neural_learned.npy for comparison
```

#### Option C: Standard LCMV + Post-Hoc CIMT Extraction
Full volumetric source estimation followed by atlas-based time course extraction.
```python
from lcmv_xtra import execute_source_estimation, cimt_extraction

metadata = execute_source_estimation(
    project_base='/path/to/bids_root',
    subject_id='sub-01',
    task='move',
    ica_file_path='derivatives/ica/sub-01_task-move_ica.fif',
    fsaverage_dir=fs_dir,
)

cimt_tc, cimt_labels = cimt_extraction(
    subject_output_dir=metadata['subject_output'],
    fsaverage_dir=metadata['fsaverage_dir'],
)
# cimt_tc: (448, n_times); cimt_labels: ROI metadata DataFrame
```

#### Option D: Subject-Specific Forward Models (BEM / FEM)
For epochs-based pipelines with native anatomy:
```python
from lcmv_xtra import (
    execute_source_estimation_epochs_native,      # subject T1 BEM
    execute_source_estimation_epochs_native_fem,  # SimNIBS FEM
)

meta_bem = execute_source_estimation_epochs_native(
    project_base=project_base,
    subject_id='sub-01',
    task='cue',
    epochs_file_path='epochs_0_1s/sub-01_cue_clean-epo.fif',
    subjects_dir=subjects_dir,   # per-subject T1 + coreg transforms
    reg=0.05, mindist=2.0,
    data_cov_tmin=0.0, data_cov_tmax=1.0,
    coregister=True,
)
```

### Step 3: Batch Tensor Assembly
Process multiple subjects in parallel and stack into a single tensor. The `data_index` DataFrame needs `subject_id` plus `fif_path` (continuous) **or** `epochs_path` (epochs) — paths relative to `project_base`.

```python
import lcmv_xtra as lx
import pandas as pd

# Continuous data → 3D tensor (S, R, T)
df = lx.scan_eeg_paths('/path/to/cleaned/', pattern="*_rest_cleaned.fif")
lx.assemble_atlas_tensor(df, fs_dir, output_dir, task_name="rest", n_jobs=-1)
# or posthoc:  lx.assemble_tensor(df, fs_dir, output_dir, task_name="rest", n_jobs=-1)
# or custom:   lx.assemble_custom_tensor(df, fs_dir, output_dir,
#                   roi_coordinates=DBS_ROIS, task_name="rest", mode="sphere")

# Epochs data → 4D tensor (S, R, E, T)
df_epo = pd.DataFrame({
    "epochs_path": ["epochs_0_1s/sub-01_cue_clean-epo.fif"],
    "subject_id":  ["sub-01"],
})
lx.assemble_custom_atlas_tensor_epochs(
    data_index=df_epo, fs_dir=fs_dir, output_dir=output_dir,
    roi_coordinates=DBS_ROIS, task_name="cue", project_base=project_base,
    reg=0.05, data_cov_tmin=0.0, data_cov_tmax=1.0,
)
# or posthoc: lx.assemble_tensor_epochs(...)
# or native:  lx.assemble_custom_tensor_epochs_native(
#                 ..., subjects_dir=subjects_dir, ...)   # BEM
#             lx.assemble_custom_tensor_epochs_native_fem(
#                 ..., subjects_dir=subjects_dir, simnibs_dir=simnibs_dir, ...)
```

### Step 4: Connectivity Analysis
```python
from lcmv_xtra import compute_cimt_full_connectivity, compute_cimt_motor_connectivity

# Full 448×448 connectivity matrix
full_conn = compute_cimt_full_connectivity(cimt_tc, band_name="beta")

# Reduced motor-basal-executive-STN network
motor_conn = compute_cimt_motor_connectivity(cimt_tc, band_name="beta")
```

#### Supported Frequency Bands
| Band | Range (Hz) |
|------|-----------|
| `theta` | 4–8 |
| `alpha` | 8–12 |
| `low_beta` | 13–20 |
| `high_beta` | 20–30 |
| `beta` | 13–30 |
| `low_gamma` | 30–60 |
| `high_gamma` | 60–120 |
| `gamma` | 30–100 |

<br>

## Package Organization

Pipeline modules are named `{forward_model}_{data_type}_{roi_strategy}.py` so the filename encodes the three orthogonal choices:

| Prefix | Forward model |
|---|---|
| `avg_` | fsaverage template BEM |
| `bem_` | Subject-specific T1 BEM |
| `fem_` | SimNIBS FEM |

<br>

| Token | Data type | ROI strategy |
|---|---|---|
| `continuous` / `epochs` | Raw FIF / pre-epoched FIF | `posthoc` full inverse + extract · `atlas` CIMT-before-inverse · `custom` MNI coords · `custom_atlas` coords→atlas · `_dl` PyTorch variant |

**Two-level API** — every pipeline exposes:
- `execute_source_estimation*` — one subject end-to-end, returns a metadata dict.
- `assemble_*` / `save_*` — batch over a `data_index` DataFrame (`n_jobs` parallel), resamples to `target_sfreq` (default 250 Hz), writes the study `.npz`.

**Tensor contract** — outputs are `.npz` with `data` `(S,R,T)` or `(S,R,E,T)`, `sfreq`, `roi_names` (unicode array), `subject_ids`. These feed directly into `lcmv_stats` (`sp_*` for custom tensors, `cimt_*` for atlas tensors). Save `roi_names` as `np.array(names)`, **not** `dtype=object`.

**Bundled data** (`lcmv_xtra/data/`): `cimt_atlas/` (448-ROI atlas + labels), `bel_280/` (GPSC electrode positions), `fsavg/T1.mgz` (orthoview plotting). Not bundled: fsaverage anatomy (`download_fsaverage`), subject T1s/`subjects_dir`, SimNIBS meshes.

<br>

## Methodology — Five Computational Stages

The source estimation stage transforms cleaned sensor-level EEG into anatomically localized brain activity, optimized for spatial fidelity of deep subcortical and limbic structures.

### 1. Sensor Space Preparation and Coordinate Normalization

- **Channel Renaming:** Raw EGI labels → E1–E280 so forward routines associate sensors with lead-field columns correctly.
- **Coordinate Centering:** Sensor positions recentered at origin to reduce floating-point error in high-dimensional matrix ops.
- **Unit Conversion:** mm → m (MNE forward solver is SI-only).
- **Fiducial Validation:** Nasion/LPA/RPA must be present — coregistration is undefined without them.
- **Reference Restoration:** Average reference re-applied if absent (zero-sum potential constraint).

### 2. Coregistration with Outlier-Robust ICP

- **Fiducial-based init** → **Stage 1 ICP** (6 iters, nasion weight 2.0) → **outlier rejection** (>5 mm excluded) → **Stage 2 ICP** (20 iters, nasion weight 10.0).
- **QC:** mean/median/max error logged; >5 mm mean triggers warning.

### 3. Volumetric Forward Solution

- **Source space:** 5 mm isotropic volume grid (`fsaverage-vol-5mm-src.fif`) covering basal ganglia, thalamus, brainstem, cerebellum.
- **BEM:** three-layer conductivity model (`fsaverage-5120-5120-5120-bem-sol.fif`).
- **mindist:** sources <5 mm from inner skull excluded (singular lead-field columns).

### 4. LCMV Beamformer Filter Construction

- **Condition-specific covariance:** computed separately per condition with OAS + `rank=None`. Mixing conditions causes quadratic signal cancellation ($\hat{\sigma}^2 = 1-\rho^2$) — see refs [1][2].
- **Regularization:** Tikhonov λ=0.05 stabilizes ill-conditioned post-ICA covariances.
- **Orientation:** `pick_ori='max-power'` for volumetric grids.
- **Normalization:** unit-noise-gain corrects beamformer depth bias.
- **`reduce_rank=True`** drops zero-variance subspace components.

### 5. Source Time Course Extraction and Atlas Projection

- Filters applied to continuous (or per-epoch) data at 250/500 Hz.
- **Posthoc:** voxel-wise STC → mean over voxels inside each of the 448 CIMT ROIs.
- **Atlas:** ROI-reduced leadfield → direct `(448, T)` output.
- **Custom:** MNI coordinates → nearest source points (`mode="sphere"` average or `"single"` voxel).
- JSON metadata per subject records all parameters for reproducibility.

<br>

## Tutorials

`notebooks/` contains runnable examples:

| Location | Content |
|---|---|
| `notebooks/README.md` | EEG preprocessing guide (xeeg_kit → FIF → epochs) that produces the inputs this library consumes |
| `notebooks/Tutorials/` | `cimt_atlas_tensor.py`, `mni_custom_tensor.py`, `coregistration_validation.py`, `visualize_params.py`, `generate_bem_T1.py` |
| `notebooks/scripts/01–03` | Synthetic-data tutorials: atlas/connectivity, tensor contract, group PSD viz |
| `notebooks/scripts/04–06` | Pipeline templates reproducing the real OCD atlas/BEM/FEM notebook workflows |
| `notebooks/usage_example.ipynb`, `viz_example.ipynb` | End-to-end CIMT extraction + visualization walkthroughs |

<br>

## References

1. Kuznetsova, A., Nurislamova, Y., & Ossadtchi, A. (2021). Modified covariance beamformer for solving MEG inverse problem in the environment with correlated sources. *NeuroImage*, 228, 117677. — Quadratic signal cancellation in LCMV with correlated sources.
2. Sekihara, K., & Nagarajan, S. S. (2008). *Adaptive Spatial Filters for Electromagnetic Brain Imaging*. Springer.
3. Brookes, M. J., et al. (2012). Optimising experimental design for MEG beamformer imaging. *NeuroImage*, 59(4), 3784–3796.
4. Hillebrand, A., & Barnes, G. R. (2005). Beamformer analysis of electromagnetic data. *NeuroImage*, 26(4), 1046–1058.
5. MNE-Python Contributors. `mne.compute_raw_covariance` — `rank=None` behavior post-ICA.
6. Engemann, D. A., & Gramfort, A. (2015). Automated model selection in covariance estimation. *NeuroImage*, 108, 328–342.
7. MNE-Python Contributors. Source reconstruction using an LCMV beamformer (official tutorial).
8. Van Veen, B. D., et al. (1997). Localization of brain electrical activity via LCMV spatial filtering. *IEEE TBME*, 44(9), 867–880.
9. Borgiotti, G. B., & Kaplan, J. D. (1979). Superresolution in array processing. *IEEE Trans. ASSP*, 27(5), 499–507.
10. Buschermöhle, M., et al. (2024). Comparing the performance of beamformer algorithms. *NeuroImage*, 288, 120519.
11. Hillebrand, A., & Barnes, G. R. (2002). Sensitivity of whole-head MEG to adult human cortex. *NeuroImage*, 16(3), 638–650.
