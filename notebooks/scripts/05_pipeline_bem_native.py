# 05_pipeline_bem_native.py
#
# Tutorial 5 — the bem_* pipelines (subject-specific T1 BEM forward model).
#
# Native-space variant of the epochs+custom pipeline:
#   subject MRI (subjects_dir) -> coregistration -> individual BEM forward
#   -> per-epoch LCMV -> custom MNI ROI extraction -> 4D tensor.
#
#   bem_epochs_posthoc.py       execute_source_estimation_epochs_native
#   bem_epochs_custom_tensor.py assemble_custom_tensor_epochs_native
#
# Needs real data: a subjects_dir with T1/montage, cleaned -epo.fif files,
# and the BEL-280 GPSC (bundled in data/bel_280/).

from pathlib import Path

import pandas as pd

import lcmv_xtra as lx

# ─── Paths (fill in yours) ───────────────────────────────────────────────────
SUBJECTS_DIR = Path("/path/to/derivatives/mri")     # subject T1s + transforms
PROJECT_BASE = Path("/path/to/derivatives/eeg/ocd")
OUTPUT_DIR   = Path("/path/to/output/dir")

EPOCHS_GLOB  = "epochs_0_1s/*_cue_clean-epo.fif"    # one per subject
SUBJECTS     = ["sub-01", "sub-02", "sub-03"]

# ─── Settings (values used in the OCD BEM notebooks) ─────────────────────────
TARGET_SFREQ   = 250.0
MINDIST_MM     = 2.0      # min distance EEG->skull for forward (mm)
RADIUS_MM      = 5.0      # sphere radius for ROI extraction
MODE           = "sphere" # "sphere" | "single"
REG            = 0.05
DATA_COV_TMIN  = 0.0
DATA_COV_TMAX  = 1.0

MNI_ROI_COORDINATES = {
    "R1": [11.0, 5.6, -4.9],
    "R2": [28.3, 24.1, -17.5],
    "L1": [-16.0, 6.1, 0.0],
    "L2": [-14.7, -2.2, -0.9],
}

# ═══════════════════════════════════════════════════════════════════════════
# Batch path (what the notebooks call)
# ═══════════════════════════════════════════════════════════════════════════

def run_bem_batch():
    """All subjects -> one 4D tensor (S, R, E, T)."""
    # data_index: 'epochs_path' relative to project_base + 'subject_id'
    df = pd.DataFrame({
        "epochs_path": [f"epochs_0_1s/{s}_task-cue_clean-epo.fif" for s in SUBJECTS],
        "subject_id":  SUBJECTS,
    })

    tensor_path = lx.assemble_custom_tensor_epochs_native(
        data_index=df,
        subjects_dir=SUBJECTS_DIR,
        output_dir=OUTPUT_DIR,
        mni_roi_coordinates=MNI_ROI_COORDINATES,
        task_name="cue_bem",
        project_base=PROJECT_BASE,
        target_sfreq=TARGET_SFREQ,
        n_jobs=1,                    # BEM coregistration is heavy — serial
        verbose=True,
        radius_mm=RADIUS_MM,
        mode=MODE,
        reg=REG,
        mindist=MINDIST_MM,          # -> individual forward solution
        data_cov_tmin=DATA_COV_TMIN,
        data_cov_tmax=DATA_COV_TMAX,
        coregister=True,             # run/fetch subject coregistration
        compute_noise_cov=False,
    )
    print("tensor:", tensor_path)


# ═══════════════════════════════════════════════════════════════════════════
# Single-subject low-level path
# ═══════════════════════════════════════════════════════════════════════════

def run_bem_single_subject():
    """execute_source_estimation_epochs_native for ONE subject.

    Returns a metadata dict; the tensor assembly is a separate step.
    """
    meta = lx.execute_source_estimation_epochs_native(
        project_base=PROJECT_BASE,
        subject_id=SUBJECTS[0],
        task="cue",
        epochs_file_path="epochs_0_1s/sub-01_task-cue_clean-epo.fif",
        subjects_dir=SUBJECTS_DIR,
        reg=REG,
        mindist=MINDIST_MM,
        n_jobs=1,
        verbose=True,
        data_cov_tmin=DATA_COV_TMIN,
        data_cov_tmax=DATA_COV_TMAX,
        compute_noise_cov=False,
        coregister=True,
        # trans_file=Path("...")  # optional: reuse an existing coreg transform
    )
    print("subject_output:", meta["subject_output"])


if __name__ == "__main__":
    run_bem_batch()
