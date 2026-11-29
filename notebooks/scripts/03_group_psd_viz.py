# 03_group_psd_viz.py
#
# Tutorial 3 — group-level visualization on synthetic study tensors.
#
# viz.py consumes the SAME .npz tensors produced by the assemble_* layer
# (see 02_tensor_contract.py). Everything here is synthetic.
#
#   plot_group_psd_comparison — Welch PSD per ROI, delta-aligned,
#                               two conditions overlaid
#   plot_cimt_rois            — CIMT atlas ROI locations (bundled atlas)
#   plot_mni_orthoview        — MNI orthoview overlay (needs T1, bundled)

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lcmv_xtra as lx
from lcmv_xtra import viz

OUT = Path(__file__).parent / "_demo_data"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(0)
SFREQ = 250.0
N_SUBJ, N_ROIS, N_TIMES = 6, 6, 2500           # ~10 s continuous segments
ROI_NAMES = ["R1", "R2", "L1", "L2", "R3", "L3"]

t = np.arange(N_TIMES) / SFREQ
kernel = np.exp(-t / 0.05)
kernel /= kernel.sum()

def pink_noise(n, seed, alpha_amp=0.0):
    r = np.random.default_rng(seed)
    x = np.array([np.convolve(r.standard_normal(n), kernel, mode="same")
                  for _ in range(N_SUBJ)])
    if alpha_amp:
        x = x + alpha_amp * np.sin(2 * np.pi * 10 * t)[None, :]
    return x.astype(np.float32)

# two conditions: "gain" has an alpha rhythm, "loss" does not
def make_tensor(seed, alpha_amp, name):
    data = np.stack([pink_noise(N_TIMES, seed + s, alpha_amp)
                     for s in range(N_ROIS)])       # (R, S, T) -> need (S,R,T)
    data = np.transpose(data, (1, 0, 2))             # (S, R, T)
    path = OUT / f"{name}.npz"
    np.savez_compressed(path, data=data, sfreq=SFREQ,
                        roi_names=np.array(ROI_NAMES))
    return path

gain_path = make_tensor(10, alpha_amp=30e-6, name="demo_gain")
loss_path = make_tensor(20, alpha_amp=0.0,    name="demo_loss")
print("wrote", gain_path.name, loss_path.name)

# ---------------------------------------------------------------------------
# plot_group_psd_comparison — expects (subjects, ROIs, time) study tensors
# ---------------------------------------------------------------------------
figs = viz.plot_group_psd_comparison(
    str(gain_path), str(loss_path),
    roi_indices=[0, 1],
    label_one="Gain", label_two="Loss",
    roi_names=ROI_NAMES,
    freq_max=45.0,
    save_to=str(OUT / "psd"),
    show=False,
)
print("produced", len(figs), "figures ->", OUT / "psd_*.png")

# ---------------------------------------------------------------------------
# plot_cimt_rois — renders the bundled CIMT atlas ROI cloud
# ---------------------------------------------------------------------------
try:
    viz.plot_cimt_rois(indices=[0, 1, 2, 3], title="demo ROIs",
                       show=False, save_to=str(OUT / "cimt_rois.png"))
    print("plot_cimt_rois saved ->", OUT / "cimt_rois.png")
except Exception as e:
    print("plot_cimt_rois skipped:", type(e).__name__, e)

# ---------------------------------------------------------------------------
# Where the pipeline modules plug in (need real FIF/MRI — shown for reference)
# ---------------------------------------------------------------------------
# avg_*_posthoc.py        continuous raw EEG -> voxel LCMV -> post-hoc CIMT
# avg_*_atlas.py          continuous/epochs -> CIMT leadfield reduction -> LCMV
# avg_*_custom_tensor.py  -> user MNI coordinates instead of atlas ROIs
# bem_/fem_*              same but with subject-specific BEM/FEM forward models
# *_dl.py                 neural (PyTorch) beamformer variants
#
# All of them end in a save_*/assemble_* call producing the .npz contract
# shown here — which is what lcmv_stats then analyzes.

print("\nDone.")
