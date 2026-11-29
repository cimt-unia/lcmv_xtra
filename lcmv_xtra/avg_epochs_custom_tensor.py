# lcmv_xtra/avg_epochs_custom_tensor.py
"""
Custom MNI Voxel Epoch Tensor Assembly.
Extracts time courses from user-defined MNI coordinates per epoch,
producing a 4D tensor: (Subjects, ROIs, Epochs, Time_per_epoch).
Integrates with the refactored source_estimation_epochs.py (accepts pre-epoched data).
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import mne
from pathlib import Path
from scipy import signal
from scipy import signal as sp_signal
from typing import List, Dict, Optional, Tuple, Literal, Union
from concurrent.futures import ProcessPoolExecutor, as_completed

from .avg_epochs_posthoc import execute_source_estimation_epochs
from .avg_continuous_posthoc import (
    load_subject,
    validate_fsaverage,
    _run_coregistration,
    _setup_logger,
)
from .avg_continuous_custom_tensor import (
    extract_custom_roi_time_courses as _extract_custom_roi_time_courses,
)

logger = logging.getLogger(__name__)

METERS_TO_MILLIMETERS: float = 1000.0
DEFAULT_RADIUS_MM: float = 5.0
DEFAULT_TARGET_SFREQ: float = 250.0


def _get_mni_coordinates_from_src(
    stc: mne.SourceEstimate, 
    src: mne.SourceSpaces
) -> np.ndarray:
    """Convert active source space vertex coordinates to MNI space (mm)."""
    vertices = stc.vertices[0]
    src_rr = src[0]['rr'][vertices] * METERS_TO_MILLIMETERS
    
    # fsaverage vol src vertices are typically in MRI/head frame.
    # For fsaverage, this is effectively MNI-aligned.
    return src_rr


def extract_custom_roi_time_courses(
    stc: mne.SourceEstimate,
    src: mne.SourceSpaces,
    roi_coordinates: Dict[str, List[float]],
    radius_mm: float = DEFAULT_RADIUS_MM,
    mode: Literal["sphere", "single"] = "sphere",
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract time courses from user-defined MNI coordinates.
    
    Parameters
    ----------
    stc : SourceEstimate
        Single epoch source estimate.
    src : SourceSpaces
        Volumetric source space (must match forward solution).
    roi_coordinates : dict
        Mapping of ROI name -> [x, y, z] in MNI mm.
    radius_mm : float
        Search radius for sphere averaging.
    mode : 'sphere' | 'single'
        'sphere': average all vertices within radius_mm.
        'single': use only the nearest vertex.
        
    Returns
    -------
    time_courses : np.ndarray, shape (n_rois, n_times)
    roi_names : list of str
    """
    # Handle complex data (e.g., from Hilbert or frequency-domain beamforming)
    stc_data = np.abs(stc.data) if np.iscomplexobj(stc.data) else stc.data
    active_coords_mni = _get_mni_coordinates_from_src(stc, src)

    time_courses, roi_names = [], []

    for roi_name, target_mni in roi_coordinates.items():
        target = np.array(target_mni, dtype=np.float64)
        distances = np.linalg.norm(active_coords_mni - target, axis=1)

        if mode == "single":
            selected_indices = np.array([np.argmin(distances)])
        else:  # sphere
            selected_indices = np.where(distances <= radius_mm)[0]
            if selected_indices.size == 0:
                logger.warning(
                    f"No vertices within {radius_mm}mm of {roi_name} {target_mni}. "
                    f"Using nearest vertex at {distances.min():.2f}mm."
                )
                selected_indices = np.array([np.argmin(distances)])

        roi_data = stc_data[selected_indices, :].mean(axis=0).astype(np.float32)
        time_courses.append(roi_data)
        roi_names.append(roi_name)

    return np.vstack(time_courses), roi_names


def _process_single_subject_custom_epochs(args: Tuple) -> Dict:
    """Process one subject: epoch source estimation + per-epoch custom ROI extraction."""
    (
        sid, epochs_path, task_name, project_base, fs_dir,
        verbose, reg,
        noise_cov_method, baseline_tmin, baseline_tmax,
        data_cov_tmin, data_cov_tmax, compute_noise_cov,
        roi_coordinates, radius_mm, mode
    ) = args

    try:
        # 1. Run epoch-based source estimation
        metadata = execute_source_estimation_epochs(
            project_base=project_base,
            subject_id=sid,
            task=task_name,
            epochs_file_path=epochs_path,
            fsaverage_dir=fs_dir,
            reg=reg,
            verbose=verbose,
            noise_cov_method=noise_cov_method,
            baseline_tmin=baseline_tmin,
            baseline_tmax=baseline_tmax,
            data_cov_tmin=data_cov_tmin,
            data_cov_tmax=data_cov_tmax,
            compute_noise_cov=compute_noise_cov,
        )

        subject_output = Path(metadata['subject_output'])
        n_epochs = metadata['n_epochs']
        src_file = Path(fs_dir) / "fsaverage-vol-5mm-src.fif"
        src = mne.read_source_spaces(str(src_file))

        # 2. Extract custom ROI time courses PER EPOCH
        epoch_time_courses = []
        for i in range(n_epochs):
            stc_file = subject_output / f'source_estimate_LCMV_epoch_{i:03d}.h5'
            if not stc_file.exists():
                logger.warning(f"Missing epoch STC for {sid} epoch {i}, skipping")
                continue

            # MNE handles .h5 extensions natively in recent versions
            stc = mne.read_source_estimate(str(stc_file))
            tc, _ = extract_custom_roi_time_courses(
                stc=stc, src=src,
                roi_coordinates=roi_coordinates,
                radius_mm=radius_mm, mode=mode,
            )
            epoch_time_courses.append(tc)  # Shape: (n_rois, time_per_epoch)

        if not epoch_time_courses:
            raise RuntimeError(f"No valid epoch STCs found for {sid}")

        return {
            "subject_id": sid,
            "epoch_time_courses": np.stack(epoch_time_courses, axis=0),  # (n_epochs, n_rois, time)
            "roi_names": list(roi_coordinates.keys()),
            "sfreq": metadata['sfreq_hz'],
            "n_epochs": len(epoch_time_courses),
            "success": True,
        }
    except Exception as e:
        logger.error(f"Failed {sid}: {e}", exc_info=True)
        return {"subject_id": sid, "success": False}


def save_custom_tensor_epochs(
    all_subject_data: List[Dict],
    task_name: str,
    output_dir: Path,
    target_sfreq: float = DEFAULT_TARGET_SFREQ,
) -> Path:
    """Stack into 4D array: (Subjects, ROIs, Epochs, Time_per_epoch)."""
    if not all_subject_data:
        raise ValueError("No data to stack.")

    output_dir.mkdir(parents=True, exist_ok=True)

    resampled_data = []
    subject_ids = []

    for d in all_subject_data:
        etc = d['epoch_time_courses']  # (n_epochs, n_rois, time)
        current_sfreq = d['sfreq']

        if current_sfreq != target_sfreq:
            up = int(target_sfreq)
            down = int(current_sfreq)
            gcd = np.gcd(up, down)
            etc_resampled = signal.resample_poly(etc, up // gcd, down // gcd, axis=2)
            resampled_data.append(etc_resampled)
        else:
            resampled_data.append(etc)
        subject_ids.append(d['subject_id'])

    # Truncate to shortest common dimensions
    min_epochs = min(arr.shape[0] for arr in resampled_data)
    min_time = min(arr.shape[2] for arr in resampled_data)

    stacked = np.stack([
        arr[:min_epochs, :, :min_time] for arr in resampled_data
    ])  # (n_subjects, min_epochs, n_rois, min_time)

    # Reorder to (Subjects, ROIs, Epochs, Time)
    stacked = np.transpose(stacked, (0, 2, 1, 3))

    roi_names = all_subject_data[0]['roi_names']

    output_path = output_dir / f"tensor_{task_name}_custom_epochs.npz"
    np.savez_compressed(
        output_path,
        data=stacked,
        subject_ids=np.array(subject_ids),
        roi_names=np.array(roi_names),
        sfreq=target_sfreq,
        n_epochs=min_epochs,
        n_rois=stacked.shape[1],
    )

    logger.info(
        f"Saved 4D Custom Epoch Tensor {stacked.shape} "
        f"(Subjects, ROIs, Epochs, Time) at {target_sfreq} Hz to {output_path}"
    )
    return output_path


def assemble_custom_tensor_epochs(
    data_index: pd.DataFrame,
    fs_dir: Path,
    output_dir: Path,
    roi_coordinates: Dict[str, List[float]],
    task_name: str = "study",
    project_base: Optional[Path] = None,
    radius_mm: float = DEFAULT_RADIUS_MM,
    mode: Literal["sphere", "single"] = "sphere",
    n_jobs: int = -1,
    verbose: bool = False,
    target_sfreq: float = DEFAULT_TARGET_SFREQ,
    reg: float = 0.05,
    noise_cov_method: str = 'shrunk',
    baseline_tmin: Optional[float] = None,
    baseline_tmax: Optional[float] = 0.0,
    data_cov_tmin: Optional[float] = None,
    data_cov_tmax: Optional[float] = None,
    compute_noise_cov: bool = True,
) -> Optional[Path]:
    """
    Assemble a 4D custom ROI epoch tensor from pre-epoched EEG files.
    
    Parameters
    ----------
    data_index : pd.DataFrame
        Must contain 'subject_id' and 'epochs_path' columns. 
        'epochs_path' should be relative to project_base.
    roi_coordinates : dict
        Mapping of ROI name → [x, y, z] MNI coordinates (mm).
        Example: {"M1_L": [-38, -22, 54], "STN_R": [12.53, -13.97, -6.57]}
    baseline_tmax : float
        End of baseline window for noise covariance (seconds). Default 0.0.
    noise_cov_method : str
        Covariance estimator ('shrunk', 'oas', 'empirical'). Default 'shrunk'.
    data_cov_tmin : float | None
        Start of data covariance window. None defaults to epoch tmin.
    data_cov_tmax : float | None
        End of data covariance window. None defaults to epoch tmax.
    compute_noise_cov : bool
        If True, computes baseline noise covariance for whitening. Default True.
    """
    if data_index.empty:
        return None
    if project_base is None:
        project_base = Path.cwd()

    tasks = [
        (
            row['subject_id'], row['epochs_path'], task_name,
            project_base, fs_dir, verbose, reg,
            noise_cov_method, baseline_tmin, baseline_tmax,
            data_cov_tmin, data_cov_tmax, compute_noise_cov,
            roi_coordinates, radius_mm, mode,
        )
        for _, row in data_index.iterrows()
    ]

    all_subject_data = []
    if n_jobs == -1:
        n_jobs = os.cpu_count()

    logger.info(f"Processing {len(tasks)} subjects with {n_jobs} workers...")

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        future_to_sid = {
            executor.submit(_process_single_subject_custom_epochs, task): task[0]
            for task in tasks
        }
        for future in as_completed(future_to_sid):
            result = future.result()
            if result.get('success'):
                all_subject_data.append(result)

    if all_subject_data:
        return save_custom_tensor_epochs(
            all_subject_data, task_name, output_dir, target_sfreq=target_sfreq,
        )
    return None


# =============================================================================
# Epoched LCMV with per-epoch covariance (merged from tensor_variable.py)
#
# Splits raw EEG into fixed-duration segments, runs independent LCMV
# beamforming on each segment (per-epoch covariance at NATIVE sfreq),
# extracts time courses at user-specified MNI coordinates, downsamples
# the ROI time courses, and assembles an epoched tensor.
#
# This is distinct from:
#   - Fixed LCMV (one filter for entire recording)
#   - Post-hoc epoching (continuous LCMV then split time courses via lcmv_stats)
#
# Pipeline: raw (native) -> split -> per-epoch LCMV -> per-epoch STC ->
#           ROI extraction -> downsample -> tensor.
# =============================================================================
# ── Constants ────────────────────────────────────────────────────────────────
DEFAULT_EPOCH_SEC: float = 10.0
DEFAULT_OVERLAP_SEC: float = 0.0
DEFAULT_REG: float = 0.05
MIN_TN_RATIO: float = 8.0  # Warning threshold for BEL 280

def _split_raw_into_epochs(
    raw: mne.io.Raw,
    epoch_duration_sec: float,
    overlap_sec: float,
) -> List[mne.io.Raw]:
    """Split continuous Raw into fixed-duration segments."""
    sfreq = raw.info["sfreq"]
    n_times = raw.n_times
    epoch_samples = int(np.round(epoch_duration_sec * sfreq))
    step_samples = max(1, int(np.round((epoch_duration_sec - overlap_sec) * sfreq)))

    if epoch_samples > n_times:
        logger.warning(
            f"Epoch ({epoch_samples} samples) > data ({n_times} samples). "
            "Returning single epoch with all data."
        )
        return [raw.copy()]

    epochs: List[mne.io.Raw] = []
    start = 0
    while start + epoch_samples <= n_times:
        tmin = start / sfreq
        tmax = (start + epoch_samples) / sfreq
        # FIX: Use include_tmax instead of deprecated include_last
        segment = raw.copy().crop(tmin=tmin, tmax=tmax, include_tmax=True)
        epochs.append(segment)
        start += step_samples

    logger.info(
        f"Split into {len(epochs)} epochs "
        f"({epoch_duration_sec}s, overlap={overlap_sec}s, sfreq={sfreq}Hz)"
    )
    return epochs

def _compute_forward_once(
    raw: mne.io.Raw,
    ch_pos: Dict,
    fsaverage_dir: Path,
    output_dir: Path,
    n_jobs: int,
    log: logging.Logger,
) -> mne.Forward:
    """Compute coregistration and forward model ONCE for all epochs."""
    bem_file, src_file = validate_fsaverage(fsaverage_dir)

    log.info("Running coregistration (once for all epochs)...")
    trans_file = output_dir / "fsaverage-trans.fif"
    trans, _ = _run_coregistration(
        raw, ch_pos, "fsaverage", fsaverage_dir, trans_file, log
    )

    log.info("Computing forward solution (once)...")
    fwd_file = output_dir / "fsaverage-vol-eeg-fwd.fif"
    bem = mne.read_bem_solution(bem_file)
    fwd = mne.make_forward_solution(
        raw.info, trans=trans, src=mne.read_source_spaces(src_file),
        bem=bem, eeg=True, mindist=5.0, n_jobs=n_jobs,
    )
    mne.write_forward_solution(fwd_file, fwd, overwrite=True)
    return fwd


def _run_lcmv_single_epoch(
    epoch_raw: mne.io.Raw,
    fwd: mne.Forward,
    epoch_index: int,
    output_dir: Path,
    reg: float,
    save_stc: bool,
    n_jobs: int,
    log: logging.Logger,
) -> mne.SourceEstimate:
    """Compute covariance, LCMV filter, and STC for ONE epoch."""
    n_channels = len(mne.pick_types(epoch_raw.info, eeg=True, exclude="bads"))
    n_samples = epoch_raw.n_times
    tn_ratio = n_samples / max(n_channels, 1)

    if tn_ratio < MIN_TN_RATIO:
        log.warning(
            f"Epoch {epoch_index:03d}: T/N={tn_ratio:.1f} < {MIN_TN_RATIO}. "
            "Covariance may be unreliable."
        )

    cov = mne.compute_raw_covariance(
        epoch_raw, method="oas", picks="eeg", rank=None,
        n_jobs=n_jobs, verbose=False,
    )

    filters = mne.beamformer.make_lcmv(
        info=epoch_raw.info, forward=fwd, data_cov=cov, noise_cov=cov,
        reg=reg, pick_ori="max-power", weight_norm="unit-noise-gain",
        reduce_rank=True, rank=None, verbose=False,
    )

    stc = mne.beamformer.apply_lcmv_raw(raw=epoch_raw, filters=filters)

    # Optionally save per-epoch STC for debugging/inspection
    if save_stc:
        epoch_label = f"epoch{epoch_index:03d}"
        stc_file = output_dir / f"source_estimate_LCMV_{epoch_label}.h5"
        stc.save(stc_file, ftype="h5", overwrite=True, verbose=False)

    log.info(
        f"  Epoch {epoch_index:03d}: {stc.data.shape[0]} src × "
        f"{stc.data.shape[1]} samp (T/N={tn_ratio:.1f})"
    )
    return stc


def _downsample_roi_time_courses(
    epoch_time_courses: List[np.ndarray],
    native_sfreq: float,
    target_sfreq: float,
    log: logging.Logger,
) -> tuple[List[np.ndarray], float]:
    """
    Downsample ROI time courses from native to target sampling rate.
    Handles non-integer sampling rates gracefully.
    """
    if native_sfreq <= target_sfreq:
        return epoch_time_courses, native_sfreq

    log.info(
        f"Downsampling ROI time courses: {native_sfreq:.1f}Hz → {target_sfreq:.1f}Hz"
    )

    up = int(round(target_sfreq))
    down = int(round(native_sfreq))
    gcd = np.gcd(up, down)

    resampled = [
        sp_signal.resample_poly(tc, up // gcd, down // gcd, axis=1)
        for tc in epoch_time_courses
    ]
    return resampled, target_sfreq


def execute_variable_tensor(
    project_base: Union[Path, str],
    subject_id: str,
    task: str,
    ica_file_path: Union[str, Path],
    fsaverage_dir: Union[Path, str],
    roi_coordinates: Dict[str, List[float]],
    epoch_duration_sec: float = DEFAULT_EPOCH_SEC,
    overlap_sec: float = DEFAULT_OVERLAP_SEC,
    radius_mm: float = 5.0,
    mode: Literal["sphere", "single"] = "sphere",
    reg: float = DEFAULT_REG,
    target_sfreq: float = DEFAULT_TARGET_SFREQ,
    output_dir: Optional[Union[Path, str]] = None,
    save_epoch_stcs: bool = True,
    n_jobs: int = 1,
    verbose: bool = False,
) -> Path:
    """
    Run epoched LCMV source estimation for a single subject.

    Splits raw EEG into fixed-duration segments, runs independent LCMV
    beamforming on each segment AT NATIVE SAMPLING RATE, extracts time
    courses at user-specified MNI coordinates, downsamples the extracted
    ROI signals to target_sfreq, and assembles an epoched tensor.

    Parameters
    ----------
    project_base : Path or str
        Root directory of the BIDS-like project.
    subject_id : str
        Subject identifier.
    task : str
        Task/condition name.
    ica_file_path : str or Path
        Relative path to the cleaned FIF file from project_base.
    fsaverage_dir : Path or str
        Path to fsaverage resources.
    roi_coordinates : dict
        MNI coordinates for ROI extraction. Keys are ROI names,
        values are [x, y, z] in mm.
    epoch_duration_sec : float
        Duration of each epoch in seconds.
    overlap_sec : float
        Overlap between consecutive epochs in seconds.
    radius_mm : float
        Radius for sphere averaging.
    mode : str
        'sphere' or 'single' voxel extraction.
    reg : float
        LCMV regularization parameter.
    target_sfreq : float
        Target sampling frequency for the OUTPUT tensor.
        Source estimation runs at native sfreq; downsampling occurs
        after ROI extraction to preserve covariance stability.
    output_dir : Path, str, or None
        Custom output directory. If None, defaults to
        ``{project_base}/derivatives/lcmv/{subject_id}_{task}_epoched``.
    save_epoch_stcs : bool
        If True, save individual per-epoch STC .h5 files for inspection.
        Set to False for production runs to reduce disk usage.
    n_jobs : int
        Number of parallel jobs for forward solution and covariance.
    verbose : bool
        Enable console logging.

    Returns
    -------
    Path
        Path to the saved epoched tensor (.npz).
    """
    if not roi_coordinates:
        raise ValueError("roi_coordinates must contain at least one ROI.")

    project_base = Path(project_base)
    fsaverage_dir = Path(fsaverage_dir)
    ica_path = project_base / ica_file_path

    # Resolve output directory
    if output_dir is not None:
        output_dir = Path(output_dir)
    else:
        output_dir = project_base / "derivatives" / "lcmv" / f"{subject_id}_{task}_epoched"
    output_dir.mkdir(parents=True, exist_ok=True)

    log = _setup_logger(subject_id, f"{task}_epoched", output_dir, verbose)

    log.info("=" * 60)
    log.info(f"EPOCHED LCMV: {subject_id} - {task}")
    log.info(f"  Epoch: {epoch_duration_sec}s | Overlap: {overlap_sec}s")
    log.info(f"  ROIs: {list(roi_coordinates.keys())}")
    log.info(f"  Mode: {mode} | Radius: {radius_mm}mm")
    log.info(f"  Output sfreq: {target_sfreq}Hz (LCMV runs at native)")
    log.info(f"  Save epoch STCs: {save_epoch_stcs} | n_jobs: {n_jobs}")
    log.info(f"  Output dir: {output_dir}")
    log.info("=" * 60)

    # 1. Load subject (KEEP NATIVE SFREQ for covariance stability)
    import lcmv_xtra
    package_dir = Path(lcmv_xtra.__file__).parent
    gpsc_path = package_dir / "data" / "bel_280" / "ghw280_from_egig.gpsc"

    raw, ch_pos = load_subject(
        ica_file_path=ica_path,
        gpsc_file_path=gpsc_path,
        subject_id=subject_id,
        logger=log,
    )
    native_sfreq = raw.info["sfreq"]
    log.info(f"Native sampling rate: {native_sfreq:.1f}Hz (preserved for LCMV)")

    # 2. Forward model (computed once at NATIVE sfreq)
    fwd = _compute_forward_once(raw, ch_pos, fsaverage_dir, output_dir, n_jobs, log)

    _, src_file = validate_fsaverage(fsaverage_dir)
    src = mne.read_source_spaces(src_file)

    # 3. Split into epochs (at NATIVE sfreq)
    epochs_raw = _split_raw_into_epochs(raw, epoch_duration_sec, overlap_sec)

    # 4. LCMV per epoch + ROI extraction (at NATIVE sfreq)
    epoch_time_courses: List[np.ndarray] = []
    roi_names: Optional[List[str]] = None

    log.info(f"Processing {len(epochs_raw)} epochs at {native_sfreq:.1f}Hz...")
    for idx, epoch_raw in enumerate(epochs_raw):
        stc = _run_lcmv_single_epoch(
            epoch_raw, fwd, idx, output_dir, reg, save_epoch_stcs, n_jobs, log
        )

        tc, names = _extract_custom_roi_time_courses(
            stc=stc, src=src,
            roi_coordinates=roi_coordinates,
            radius_mm=radius_mm,
            mode=mode,
            log=log,
        )
        epoch_time_courses.append(tc)
        if roi_names is None:
            roi_names = names

    if not epoch_time_courses:
        raise RuntimeError("No epochs were successfully processed.")

    # 5. Downsample ROI time courses BEFORE tensor assembly
    resampled_courses, output_sfreq = _downsample_roi_time_courses(
        epoch_time_courses, native_sfreq, target_sfreq, log
    )

    # 6. Assemble tensor (at target_sfreq)
    min_samples = min(tc.shape[1] for tc in resampled_courses)
    truncated = [tc[:, :min_samples] for tc in resampled_courses]
    stacked = np.stack(truncated, axis=0)  # (n_epochs, n_rois, n_samples)

    tensor_file = output_dir / f"{subject_id}_{task}_epoched_tensor.npz"
    np.savez_compressed(
        tensor_file,
        data=stacked,
        roi_names=np.array(roi_names),
        sfreq=output_sfreq,
        native_sfreq=native_sfreq,
        epoch_duration_sec=epoch_duration_sec,
        overlap_sec=overlap_sec,
        n_epochs=len(epoch_time_courses),
        is_epoched=True,
    )
    log.info(
        f"Saved epoched tensor: {stacked.shape} @ {output_sfreq}Hz → {tensor_file}"
    )

    # 7. Save metadata (keys match execute_source_estimation conventions)
    metadata = {
        "subject_id": subject_id,
        "task": task,
        "strategy": "epoched_lcmv",
        "n_epochs": len(epochs_raw),
        "epoch_duration_sec": epoch_duration_sec,
        "overlap_sec": overlap_sec,
        "sfreq_hz": float(output_sfreq),
        "native_sfreq_hz": float(native_sfreq),
        "n_sources": int(stacked.shape[1]),
        "n_timepoints": int(stacked.shape[2]),
        "n_rois": len(roi_names),
        "roi_names": roi_names,
        "roi_coordinates": roi_coordinates,
        "radius_mm": radius_mm,
        "mode": mode,
        "regularization": reg,
        "save_epoch_stcs": save_epoch_stcs,
        "subject_output": str(output_dir),
        "fsaverage_dir": str(fsaverage_dir),
    }
    meta_path = output_dir / "pipeline_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    log.info(f"Metadata saved: {meta_path}")

    log.info("=" * 60)
    log.info("Epoched LCMV complete.")
    log.info("=" * 60)

    return tensor_file
