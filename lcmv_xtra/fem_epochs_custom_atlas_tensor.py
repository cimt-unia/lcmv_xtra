# lcmv_xtra/fem_epochs_custom_atlas_tensor.py
"""
Custom Atlas-Constrained Epoch Tensor Assembly (FEM Native Space).
=====================================================================
Extracts time courses from user-defined MNI coordinates per epoch,
producing a 4D tensor: (Subjects, ROIs, Epochs, Time_per_epoch).

Uses Atlas-Before-Inverse: The FEM forward model is reduced to 448 ROIs
via Talairach bridging prior to beamforming, allowing direct index extraction.
"""

import os
import logging
import numpy as np
import pandas as pd
import mne
from pathlib import Path
from scipy import signal
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

from .fem_epochs_atlas import execute_source_estimation_epochs_native_fem_atlas
from .avg_continuous_atlas import lookup_mni_coordinate

logger = logging.getLogger(__name__)

DEFAULT_RADIUS_MM: float = 5.0
DEFAULT_TARGET_SFREQ: float = 250.0
DEFAULT_MINDIST_MM: float = 2.0
N_CIMT_ROIS = 448


def map_custom_coords_to_atlas(
    roi_coordinates: Dict[str, List[float]], 
    radius_mm: float = DEFAULT_RADIUS_MM
) -> Tuple[List[int], List[str]]:
    """
    Maps user-defined MNI coordinates to the nearest CIMT atlas ROI indices.
    """
    roi_indices = []
    roi_names = []
    
    logger.info("")
    logger.info(f"{'ROI Name':<18} | {'Index':<6} | {'Dist (mm)':<10} | Atlas Region")
    logger.info("-" * 85)
    
    for roi_name, coord in roi_coordinates.items():
        res = lookup_mni_coordinate(coord, radius_mm=radius_mm)
        idx = res['roi_index']
        dist = res['distance_mm']
        region = res['region_full_name']
        
        logger.info(f"{roi_name:<18} | {idx:<6} | {dist:<10.2f} | {region}")
        
        roi_indices.append(idx)
        roi_names.append(roi_name)
        
    return roi_indices, roi_names


def _process_single_subject_custom_epochs_native_fem_atlas(args: Tuple) -> Dict:
    """Process one subject: FEM native epoch source estimation + direct extraction of mapped custom ROI indices."""
    (
        sid, epochs_path, task_name, project_base, subjects_dir, simnibs_dir,
        verbose, reg, mindist,
        noise_cov_method, baseline_tmin, baseline_tmax,
        data_cov_tmin, data_cov_tmax, compute_noise_cov,
        roi_indices, custom_roi_names, coregister,
        fwd_path, src_path,
    ) = args

    try:
        # 1. Run FEM NATIVE epoch-based source estimation (yields 448 ROIs via Talairach bridging)
        metadata = execute_source_estimation_epochs_native_fem_atlas(
            project_base=project_base,
            subject_id=sid,
            task=task_name,
            epochs_file_path=epochs_path,
            subjects_dir=subjects_dir,
            simnibs_dir=simnibs_dir,
            reg=reg,
            mindist=mindist,
            verbose=verbose,
            noise_cov_method=noise_cov_method,
            baseline_tmin=baseline_tmin,
            baseline_tmax=baseline_tmax,
            data_cov_tmin=data_cov_tmin,
            data_cov_tmax=data_cov_tmax,
            compute_noise_cov=compute_noise_cov,
            coregister=coregister,
            fwd_path=fwd_path,
            src_path=src_path,
        )

        subject_output = Path(metadata['subject_output'])
        n_epochs = metadata['n_epochs']

        stc_dir = subject_output / "native_stcs"
        stc_pattern = "source_estimate_LCMV_epoch_{i:03d}_native.h5"
        logger.info(f"[{sid}] Extracting from FEM NATIVE STCs using mapped atlas indices.")

        # 2. Extract custom ROI time courses PER EPOCH
        epoch_time_courses = []
        for i in range(n_epochs):
            stc_file = stc_dir / stc_pattern.format(i=i)
            if not stc_file.exists():
                logger.warning(f"Missing STC for {sid} epoch {i} at {stc_file}, skipping")
                continue

            stc = mne.read_source_estimate(str(stc_file))
            
            # Verify shape matches the atlas contract
            if stc.data.shape[0] != N_CIMT_ROIS:
                raise ValueError(f"Expected {N_CIMT_ROIS} ROIs, got {stc.data.shape[0]} for {sid} epoch {i}")
                
            # Extract ONLY the requested custom ROI indices directly from the 448-ROI STC
            tc = stc.data[roi_indices, :].astype(np.float32)  
            epoch_time_courses.append(tc)

        if not epoch_time_courses:
            raise RuntimeError(f"No valid STCs found for {sid}")

        return {
            "subject_id": sid,
            "epoch_time_courses": np.stack(epoch_time_courses, axis=0),
            "roi_names": custom_roi_names,
            "sfreq": metadata['sfreq_hz'],
            "n_epochs": len(epoch_time_courses),
            "success": True,
        }
    except Exception as e:
        logger.error(f"Failed {sid}: {e}", exc_info=True)
        return {"subject_id": sid, "success": False, "error": str(e)}


def save_custom_tensor_epochs_native_fem_atlas(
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
        etc = d['epoch_time_courses']
        current_sfreq = d['sfreq']

        if abs(current_sfreq - target_sfreq) > 0.5:
            up = int(target_sfreq)
            down = int(round(current_sfreq))
            gcd = np.gcd(up, down)
            etc_resampled = signal.resample_poly(etc, up // gcd, down // gcd, axis=2)
            resampled_data.append(etc_resampled)
        else:
            resampled_data.append(etc)
        subject_ids.append(d['subject_id'])

    min_epochs = min(arr.shape[0] for arr in resampled_data)
    min_time = min(arr.shape[2] for arr in resampled_data)

    stacked = np.stack([
        arr[:min_epochs, :, :min_time] for arr in resampled_data
    ])

    stacked = np.transpose(stacked, (0, 2, 1, 3))
    roi_names = all_subject_data[0]['roi_names']

    output_path = output_dir / f"tensor_{task_name}_custom_epochs_fem_native_atlas.npz"

    np.savez_compressed(
        output_path,
        data=stacked,
        subject_ids=np.array(subject_ids),
        roi_names=np.array(roi_names),
        sfreq=target_sfreq,
        n_epochs=min_epochs,
        n_rois=stacked.shape[1],
        atlas="CIMT_448_Mapped_Native_FEM_Talairach_Bridged"
    )

    logger.info(
        f"Saved 4D FEM Volumetric Native Custom Epoch Tensor {stacked.shape} "
        f"(Subjects, ROIs, Epochs, Time) at {target_sfreq} Hz to {output_path}"
    )
    return output_path


def assemble_custom_tensor_epochs_native_fem_atlas(
    data_index: pd.DataFrame,
    subjects_dir: Path,
    simnibs_dir: Path,
    output_dir: Path,
    mni_roi_coordinates: Dict[str, List[float]],
    task_name: str = "study",
    project_base: Optional[Path] = None,
    radius_mm: float = DEFAULT_RADIUS_MM,
    n_jobs: int = -1,
    verbose: bool = False,
    target_sfreq: float = DEFAULT_TARGET_SFREQ,
    reg: float = 0.05,
    mindist: float = DEFAULT_MINDIST_MM,
    noise_cov_method: str = 'shrunk',
    baseline_tmin: Optional[float] = None,
    baseline_tmax: Optional[float] = 0.0,
    data_cov_tmin: Optional[float] = None,
    data_cov_tmax: Optional[float] = None,
    compute_noise_cov: bool = True,
    coregister: bool = True,
    fwd_path: Optional[Path] = None,
    src_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    Assemble a 4D custom ROI epoch tensor using SimNIBS volumetric FEM forward models.
    Maps user-defined MNI coordinates to the nearest CIMT atlas ROIs prior to processing.
    """
    if data_index.empty:
        return None
    if project_base is None:
        project_base = Path.cwd()

    # Map coordinates to atlas ROIs ONCE in the main process before spinning up workers
    roi_indices, custom_roi_names = map_custom_coords_to_atlas(
        mni_roi_coordinates, radius_mm=radius_mm
    )

    tasks = [
        (
            row['subject_id'], row['epochs_path'], task_name,
            project_base, subjects_dir, simnibs_dir,
            verbose, reg, mindist,
            noise_cov_method, baseline_tmin, baseline_tmax,
            data_cov_tmin, data_cov_tmax, compute_noise_cov,
            roi_indices, custom_roi_names, coregister,
            fwd_path, src_path,
        )
        for _, row in data_index.iterrows()
    ]

    all_subject_data = []
    if n_jobs == -1:
        n_jobs = os.cpu_count()

    logger.info(f"Processing {len(tasks)} subjects with {n_jobs} workers (FEM Volumetric Native Forward Model - Atlas)...")
    logger.info(f"Backend: CIMT atlas-before-inverse mapped to {len(custom_roi_names)} custom ROIs via Talairach bridging")

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        future_to_sid = {
            executor.submit(_process_single_subject_custom_epochs_native_fem_atlas, task): task[0]
            for task in tasks
        }
        for future in as_completed(future_to_sid):
            result = future.result()
            if result.get('success'):
                all_subject_data.append(result)
                logger.info(
                    f"  ✅ {result['subject_id']}: "
                    f"{result['epoch_time_courses'].shape} @ {result['sfreq']}Hz"
                )
            else:
                logger.error(f"  ❌ {result['subject_id']}: {result.get('error', 'Unknown error')}")

    if all_subject_data:
        return save_custom_tensor_epochs_native_fem_atlas(
            all_subject_data, task_name, output_dir,
            target_sfreq=target_sfreq,
        )
        
    logger.error("All subjects failed. No tensor produced.")
    return None
