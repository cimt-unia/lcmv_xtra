# 04_pipeline_avg_fsaverage.py
#
# Tutorial 4 — the avg_* pipelines (fsaverage template forward model).
#
# These are the THREE ROI strategies on the fsaverage BEM forward:
#
#   posthoc : full voxel LCMV -> post-hoc CIMT 448-ROI extraction
#   atlas   : CIMT leadfield reduction BEFORE the inverse (448 cols)
#   custom  : user-defined MNI coordinates
#
# Two data types:
#   continuous : raw/continuous EEG -> one covariance -> (S, R, T) tensor
#   epochs     : pre-epoched EEG    -> per-epoch covariance -> (S, R, E, T)
#
# This script reproduces the REAL OCD notebook workflow
# (PSD/Source_recon/atlas/_source_rec_atlas.ipynb). It needs real data:
# a cleaned -epo.fif, an fsaverage dir, and a BIDS-like project tree.
# Fill in the paths and run.

from pathlib import Path

import mne
import numpy as np
import pandas as pd

import lcmv_xtra as lx

# ─── Paths (fill in yours) ───────────────────────────────────────────────────
FSAVERAGE_DIR = Path("/path/to/derivatives/_fsavg")
PROJECT_BASE  = Path("/path/to/derivatives/eeg/ocd/sub-dp02")
OUTPUT_DIR    = Path("/path/to/output/dir")

EPOCHS_FILE   = "epochs_0_1s/sub-dp02_task-computerbattle_run-01_cue_clean-epo.fif"
SUBJECT_ID    = "sub-DP02"

# ─── Covariance / beamformer settings (same values the notebooks use) ────────
TARGET_SFREQ    = 250.0
DATA_COV_TMIN   = 0.0      # data-covariance window = the epoch window
DATA_COV_TMAX   = 1.0
REG             = 0.05     # LCMV regularization

# Custom MNI ROI coordinates (group-level priors — atlas/custom strategies)
MNI_ROI_COORDINATES = {
    "R1": [11.0, 5.6, -4.9],     # Right Ventral Striatum
    "R2": [28.3, 24.1, -17.5],   # Right Orbitofrontal Cortex
    "L1": [-16.0, 6.1, 0.0],     # Left Ventral Striatum / ALIC
    "L2": [-14.7, -2.2, -0.9],   # Left Ventral Striatum / ALIC
}

# ═══════════════════════════════════════════════════════════════════════════
# PART A — EPOCHS pipeline (what the OCD notebooks actually run)
# ═══════════════════════════════════════════════════════════════════════════

def build_condition_tensor_epochs(condition: str, epochs: mne.Epochs) -> Path | None:
    """4D tensor for one condition via the chosen ROI strategy."""
    epochs_cond = epochs[condition]           # event-label selection
    if len(epochs_cond) == 0:
        return None

    # lcmv_xtra expects a FIF per row of data_index — save the condition
    tmp = PROJECT_BASE / "epochs_0_1s" / f"{SUBJECT_ID}_temp_{condition}_epo.fif"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    epochs_cond.save(str(tmp), overwrite=True)

    df = pd.DataFrame({
        "epochs_path": [f"epochs_0_1s/{tmp.name}"],   # RELATIVE to project_base
        "subject_id":  [SUBJECT_ID],
    })

    task_name = f"study_{condition}"

    # ── choose ONE strategy ──────────────────────────────────────────────

    # (a) CUSTOM MNI coordinates, atlas-before-inverse leadfield:
    result = lx.assemble_custom_atlas_tensor_epochs(
        data_index=df,
        fs_dir=FSAVERAGE_DIR,
        output_dir=OUTPUT_DIR,
        roi_coordinates=MNI_ROI_COORDINATES,
        task_name=task_name,
        project_base=PROJECT_BASE,
        target_sfreq=TARGET_SFREQ,
        n_jobs=4,
        verbose=True,
        search_radius_mm=5.0,     # atlas lookup radius for custom coords
        reg=REG,
        data_cov_tmin=DATA_COV_TMIN,
        data_cov_tmax=DATA_COV_TMAX,
        compute_noise_cov=False,
    )

    # (b) CUSTOM MNI on full voxel inverse (no atlas leadfield reduction):
    # result = lx.assemble_custom_tensor_epochs(
    #     data_index=df, fs_dir=FSAVERAGE_DIR, output_dir=OUTPUT_DIR,
    #     roi_coordinates=MNI_ROI_COORDINATES, task_name=task_name,
    #     project_base=PROJECT_BASE, target_sfreq=TARGET_SFREQ,
    #     radius_mm=5.0, mode="sphere", reg=REG, n_jobs=4, verbose=True,
    # )

    # (c) POSTHOC: full voxel LCMV -> post-hoc CIMT 448-ROI extraction:
    # result = lx.assemble_tensor_epochs(
    #     data_index=df, fs_dir=FSAVERAGE_DIR, output_dir=OUTPUT_DIR,
    #     task_name=task_name, project_base=PROJECT_BASE,
    #     target_sfreq=TARGET_SFREQ, n_jobs=4, verbose=True,
    # )

    # (d) ATLAS inverse + post-hoc 448-ROI assembly is NOT a single call
    #     for epochs — use execute_source_estimation_epochs_atlas per
    #     subject, or map coords with map_custom_coords_to_atlas().

    tmp.unlink(missing_ok=True)
    return result


def run_epochs_pipeline():
    full_epo = PROJECT_BASE / EPOCHS_FILE
    epochs = mne.read_epochs(str(full_epo), preload=True)

    for cond in ("gain", "loss"):
        out = build_condition_tensor_epochs(cond, epochs)
        print(cond, "->", out)


# ═══════════════════════════════════════════════════════════════════════════
# PART B — CONTINUOUS pipeline (3D study tensor)
# ═══════════════════════════════════════════════════════════════════════════

def run_continuous_pipeline():
    """Raw/continuous FIF -> (S, R, T) study tensor."""
    # data_index needs 'fif_path' (relative to project_base) + 'subject_id'
    df = pd.DataFrame({
        "fif_path":   ["preproc/sub-dp02_task-computerbattle_run-01_c_eeg_mkit_cleaned.fif"],
        "subject_id": [SUBJECT_ID],
    })

    # posthoc CIMT:  lx.assemble_tensor(df, FSAVERAGE_DIR, OUTPUT_DIR, ...)
    # custom MNI:   lx.assemble_custom_tensor(
    #     df, FSAVERAGE_DIR, OUTPUT_DIR,
    #     roi_coordinates=MNI_ROI_COORDINATES, task_name="rest", ...)
    # atlas 448:    lx.assemble_atlas_tensor(df, FSAVERAGE_DIR, OUTPUT_DIR, ...)
    pass


# ═══════════════════════════════════════════════════════════════════════════
# PART C — single-subject low-level entry points (no data_index)
# ═══════════════════════════════════════════════════════════════════════════

def run_single_subject():
    """execute_source_estimation* run ONE subject; assemble_* batch them."""
    # epochs + atlas inverse, single subject:
    # meta = lx.execute_source_estimation_epochs_atlas(
    #     project_base=PROJECT_BASE, subject_id=SUBJECT_ID, task="cue",
    #     epochs_file_path=EPOCHS_FILE, fsaverage_dir=FSAVERAGE_DIR,
    #     reg=REG, data_cov_tmin=0.0, data_cov_tmax=1.0,
    #     compute_noise_cov=False, verbose=True,
    # )
    # continuous + posthoc, single subject:
    # meta = lx.execute_source_estimation(
    #     project_base=PROJECT_BASE, subject_id=SUBJECT_ID, task="rest",
    #     ica_file_path="preproc/..._cleaned.fif",
    #     fsaverage_dir=FSAVERAGE_DIR, reg=REG, verbose=True,
    # )
    pass


if __name__ == "__main__":
    run_epochs_pipeline()
