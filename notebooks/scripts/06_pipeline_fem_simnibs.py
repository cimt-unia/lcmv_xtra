# 06_pipeline_fem_simnibs.py
#
# Tutorial 6 — the fem_* pipelines (SimNIBS FEM forward model).
#
# Highest-fidelity variant: subject MRI -> SimNIBS FEM volume conduction
# -> per-epoch LCMV -> custom MNI ROI extraction -> 4D tensor.
#
#   fem_epochs_posthoc.py       execute_source_estimation_epochs_native_fem
#   fem_epochs_custom_tensor.py assemble_custom_tensor_epochs_native_fem
#
# Needs real data: subjects_dir (T1), simnibs_dir (FEM .msh volumes),
# optionally precomputed fwd/src FIFs, and cleaned -epo.fif files.

from pathlib import Path

import pandas as pd

import lcmv_xtra as lx

# ─── Paths (fill in yours) ───────────────────────────────────────────────────
SUBJECTS_DIR = Path("/path/to/derivatives/mri")
SIMNIBS_DIR  = Path("/path/to/simnibs")          # FEM volume files
PROJECT_BASE = Path("/path/to/derivatives/eeg/ocd")
OUTPUT_DIR   = Path("/path/to/output/dir")

SUBJECTS = ["sub-01", "sub-02"]

# ─── Settings ────────────────────────────────────────────────────────────────
TARGET_SFREQ  = 250.0
MINDIST_MM    = 2.0
RADIUS_MM     = 5.0
MODE          = "sphere"
REG           = 0.05
DATA_COV_TMIN = 0.0
DATA_COV_TMAX = 1.0

MNI_ROI_COORDINATES = {
    "R1": [11.0, 5.6, -4.9],
    "R2": [28.3, 24.1, -17.5],
    "L1": [-16.0, 6.1, 0.0],
    "L2": [-14.7, -2.2, -0.9],
}

# Optional: precomputed FEM forward/source spaces skip recomputation
FEM_FWD_PATH = None   # e.g. SUBJECTS_DIR / "sub-01" / "fem-fwd.fif"
FEM_SRC_PATH = None   # e.g. SUBJECTS_DIR / "sub-01" / "fem-src.fif"


def run_fem_batch():
    df = pd.DataFrame({
        "epochs_path": [f"epochs_0_1s/{s}_task-cue_clean-epo.fif" for s in SUBJECTS],
        "subject_id":  SUBJECTS,
    })

    tensor_path = lx.assemble_custom_tensor_epochs_native_fem(
        data_index=df,
        subjects_dir=SUBJECTS_DIR,
        simnibs_dir=SIMNIBS_DIR,
        output_dir=OUTPUT_DIR,
        mni_roi_coordinates=MNI_ROI_COORDINATES,
        task_name="cue_fem",
        project_base=PROJECT_BASE,
        target_sfreq=TARGET_SFREQ,
        n_jobs=1,
        verbose=True,
        radius_mm=RADIUS_MM,
        mode=MODE,
        reg=REG,
        mindist=MINDIST_MM,
        data_cov_tmin=DATA_COV_TMIN,
        data_cov_tmax=DATA_COV_TMAX,
        coregister=True,
        compute_noise_cov=False,
        fwd_path=FEM_FWD_PATH,      # None -> compute from simnibs_dir
        src_path=FEM_SRC_PATH,
    )
    print("tensor:", tensor_path)


def run_fem_single_subject():
    """execute_source_estimation_epochs_native_fem for ONE subject."""
    meta = lx.execute_source_estimation_epochs_native_fem(
        project_base=PROJECT_BASE,
        subject_id=SUBJECTS[0],
        task="cue",
        epochs_file_path="epochs_0_1s/sub-01_task-cue_clean-epo.fif",
        subjects_dir=SUBJECTS_DIR,
        simnibs_dir=SIMNIBS_DIR,
        reg=REG,
        mindist=MINDIST_MM,
        n_jobs=1,
        verbose=True,
        data_cov_tmin=DATA_COV_TMIN,
        data_cov_tmax=DATA_COV_TMAX,
        compute_noise_cov=False,
        coregister=True,
        fwd_path=FEM_FWD_PATH,
        src_path=FEM_SRC_PATH,
    )
    print("subject_output:", meta["subject_output"])


if __name__ == "__main__":
    run_fem_batch()
