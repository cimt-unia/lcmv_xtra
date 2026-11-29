# 01_atlas_and_connectivity.py
#
# Tutorial 1 — bundled atlases + connectivity on synthetic epoch data.
#
# lcmv_xtra ships the CIMT Unified Atlas (448 ROIs) inside data/cimt_atlas/
# (labels CSV + NIfTI). This is the ONLY atlas the pipelines use.
#
# connectivity.py turns epoch tensors into WPLI connectivity matrices.
# The beamformer itself needs real EEG/MRI — everything here is synthetic.

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lcmv_xtra as lx
from lcmv_xtra import connectivity as conn

OUT = Path(__file__).parent / "_demo_data"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Explore the bundled atlases (real label files shipped with the package)
# ---------------------------------------------------------------------------
import lcmv_xtra
pkg = Path(lcmv_xtra.__file__).parent

cimt_labels = pd.read_csv(pkg / "data" / "cimt_atlas" / "cimt_atlas_labels.csv")
print("CIMT atlas:", cimt_labels.shape, "columns:", cimt_labels.columns.tolist())
print(cimt_labels.head(3).to_string(index=False))

# motor-network ROI metadata helpers (bundled, no computation needed)
motor_meta = conn.get_cimt_motor_network_metadata()
print("\nCIMT motor network ROIs:", len(motor_meta))
print(motor_meta.head())

# ---------------------------------------------------------------------------
# 2. Frequency bands used by every connectivity function
# ---------------------------------------------------------------------------
print("\nfrequency bands:", conn.get_frequency_bands())

# ---------------------------------------------------------------------------
# 3. Synthetic epoch data -> WPLI connectivity matrix
#
# compute_connectivity_matrix expects (n_epochs, n_channels, n_times)
# — the same epoch layout as lcmv_stats tensors, minus the subject/ROI axes.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)
SFREQ = 250.0
N_EPOCHS, N_ROIS, N_TIMES = 40, 24, 1000        # ~4 s epochs

# pick a subset of real CIMT ROI names so labels stay meaningful
roi_subset = cimt_labels["roi_name"].head(N_ROIS).tolist()

t = np.arange(N_TIMES) / SFREQ
kernel = np.exp(-t / 0.05)
kernel /= kernel.sum()

def smooth(r, n):
    return np.convolve(r.standard_normal(n), kernel, mode="same")

# two "hubs" share a beta rhythm -> strong WPLI edge between them
epochs = np.zeros((N_EPOCHS, N_ROIS, N_TIMES))
rhythm = np.sin(2 * np.pi * 20 * t)
for e in range(N_EPOCHS):
    for r in range(N_ROIS):
        x = smooth(rng, N_TIMES)
        if r in (0, 1):                       # coupled pair
            x = x + 0.8 * rhythm
        epochs[e, r] = x

# WPLI in the beta band (13-30 Hz) — same call the pipelines make
fmin, fmax = conn.get_frequency_bands()["beta"]
matrix = conn.compute_connectivity_matrix(
    epochs, fmin=fmin, fmax=fmax, sfreq=SFREQ, method="wpli2_debiased"
)
print("\nconnectivity matrix:", matrix.shape, " range:",
      f"[{matrix.min():.3f}, {matrix.max():.3f}]")

con_df = pd.DataFrame(matrix, index=roi_subset, columns=roi_subset)
print("strongest edge:", con_df.stack().idxmax())

fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(matrix, cmap="viridis")
ax.set_xticks(range(N_ROIS)); ax.set_yticks(range(N_ROIS))
ax.set_xticklabels(roi_subset, rotation=90, fontsize=6)
ax.set_yticklabels(roi_subset, fontsize=6)
ax.set_title(f"WPLI connectivity — beta {fmin}-{fmax} Hz (synthetic)")
plt.colorbar(im, ax=ax, label="WPLI")
plt.tight_layout()
plt.savefig(OUT / "connectivity_heatmap.png", dpi=120)
print("saved", OUT / "connectivity_heatmap.png")

# ---------------------------------------------------------------------------
# 4. Full-atlas helpers (run on real 448-ROI tensors — shown for reference)
# ---------------------------------------------------------------------------
# conn.compute_cimt_full_connectivity(epochs_448, band_name="beta", sfreq=250)
#   expects epochs_data.shape == (n_epochs, 448, n_times)
# conn.compute_cimt_motor_connectivity(...)          -> motor subset only

print("\nDone. Real usage: feed (n_epochs, n_rois, n_times) epoch tensors")
print("from your beamforming pipeline into these functions.")
