# 02_tensor_contract.py
#
# Tutorial 2 — the tensor assembly layer and the .npz contract.
#
# The assemble_* / save_* functions are the LAST step of every pipeline:
# per-subject source estimates -> ROI time courses -> stacked .npz tensor.
#
#   continuous pipelines -> (n_subjects, n_rois, n_times)      [3D]
#   epoch pipelines      -> (n_subjects, n_rois, n_epochs, n_times_per_epoch) [4D]
#
# keys: data, subject_ids, roi_names, sfreq (+ extras)
# This is EXACTLY the contract lcmv_stats consumes (sp_*, cimt_*, tx_*).
#
# The save_* functions are array-level — fully demoable with synthetic data.
# The assemble_* functions need real FIF files (they run the beamformer).

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lcmv_xtra as lx
from lcmv_xtra import avg_continuous_posthoc_tensor as cont_tensor
from lcmv_xtra import avg_epochs_posthoc_tensor as epoched_tensor

OUT = Path(__file__).parent / "_demo_data"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(0)
SFREQ = 250.0
ROI_NAMES = [f"ROI_{i}" for i in range(8)]

# ---------------------------------------------------------------------------
# 1. What a "subject record" looks like before stacking
#    (in production this comes from _process_single_subject* after LCMV)
# ---------------------------------------------------------------------------
# continuous record:  {'subject_id', 'time_courses' (n_rois, T), 'sfreq'}
# epoch record:       {'subject_id', 'epoch_time_courses' (E, R, T), 'sfreq',
#                      'roi_names', 'n_epochs'}

subjects_cont = [
    {
        "subject_id": f"sub-{i:02d}",
        "time_courses": rng.standard_normal((len(ROI_NAMES), 2500)).astype(np.float32),
        "sfreq": SFREQ,
    }
    for i in range(4)
]
subjects_ep = [
    {
        "subject_id": f"sub-{i:02d}",
        "epoch_time_courses": rng.standard_normal((20, len(ROI_NAMES), 251)).astype(np.float32),
        "sfreq": SFREQ,
        "roi_names": ROI_NAMES,
        "n_epochs": 20,
    }
    for i in range(4)
]

# ---------------------------------------------------------------------------
# 2. save_study_tensor -> 3D (S, R, T) — the continuous-study format
# ---------------------------------------------------------------------------
path3d = cont_tensor.save_study_tensor(subjects_cont, "rest", OUT, target_sfreq=250.0)
with np.load(path3d, allow_pickle=False) as z:
    print("\n3D tensor:", z["data"].shape, "keys:", z.files)
    print("subject_ids:", z["subject_ids"], "sfreq:", float(z["sfreq"]))

# ---------------------------------------------------------------------------
# 3. save_study_tensor_epochs -> 4D (S, R, E, T) — the epoched format
# ---------------------------------------------------------------------------
path4d = epoched_tensor.save_study_tensor_epochs(subjects_ep, "cue", OUT, target_sfreq=250.0)
with np.load(path4d, allow_pickle=False) as z:
    print("\n4D tensor:", z["data"].shape, "keys:", z.files)
    print("subject_ids:", z["subject_ids"], "n_epochs:", z["n_epochs"])

# ---------------------------------------------------------------------------
# 4. These .npz files are EXACTLY what lcmv_stats loads:
#
#    from lcmv_stats import sp_load_tensor, tx_analysis, cimt_foundation
#    data, sfreq, roi_names = tx_analysis.load_tensor_batch(path4d)
#
#    roi_names here are positions — on CIMT pipelines they are the 448
#    atlas names, on custom pipelines they are your MNI coordinate labels.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 5. Path helpers used by every assemble_* entry point
# ---------------------------------------------------------------------------
df = cont_tensor.make_subject_list(["sub-01", "sub-02"], ids=["sub-01", "sub-02"])
print("\nmake_subject_list:")
print(df.to_string(index=False))

# scan_eeg_paths just globs FIF filenames — demo on fake paths
fake = OUT / "fake_eeg"
fake.mkdir(exist_ok=True)
for name in ["sub-01_task-rest_c_eeg_mkit_cleaned.fif",
             "sub-02_task-rest_c_eeg_mkit_cleaned.fif",
             "sub-01_task-cue_epochs-epo.fif"]:
    (fake / name).touch()
found = cont_tensor.scan_eeg_paths(fake, pattern="*_cleaned.fif")
print("\nscan_eeg_paths found:", len(found), "files")

print("\nDone. assemble_*() wraps the same save_*() calls around real")
print("beamforming — see module docstrings for the full parameter lists.")
