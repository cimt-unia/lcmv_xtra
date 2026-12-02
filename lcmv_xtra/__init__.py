# lcmv_xtra/__init__.py

from ._config import *  

# Main workflow functions 
from .avg_continuous_posthoc import execute_source_estimation
from .avg_epochs_posthoc import execute_source_estimation_epochs
from .utils import download_fsaverage  
from .atlas_extraction import gt_extraction, difumo_extraction
from .cimt_atlas import cimt_extraction

# Tensor / ML Aggregation (Standard - Atlas-based)
from .avg_continuous_posthoc_tensor import (
    make_subject_list,
    scan_eeg_paths,      
    save_study_tensor,
    assemble_tensor       
)

# Tensor / ML Aggregation (Epoch-based - 4D)
from .avg_epochs_posthoc_tensor import (
    assemble_tensor_epochs,
    save_study_tensor_epochs,
)

# Tensor / ML Aggregation (Custom - MNI coordinate-based)
from .avg_continuous_custom_tensor import (
    assemble_custom_tensor,
    extract_custom_roi_time_courses,
)
from .avg_epochs_custom_tensor import assemble_custom_tensor_epochs

# Native-Space Source Estimation & Tensor Assembly (Subject T1 BEM Forward Model)
from .bem_epochs_posthoc import execute_source_estimation_epochs_native
from .bem_epochs_custom_tensor import assemble_custom_tensor_epochs_native

# FEM Native-Space Source Estimation & Tensor Assembly (SimNIBS Forward Model)
from .fem_epochs_posthoc import execute_source_estimation_epochs_native_fem
from .fem_epochs_custom_tensor import assemble_custom_tensor_epochs_native_fem

# FEM Native-Space Atlas-Before-Inverse (SimNIBS Forward Model - Constrained)
from .fem_epochs_atlas import (
    execute_source_estimation_epochs_native_fem as execute_source_estimation_epochs_native_fem_atlas,
    lcmv_beamformer_epochs_native_fem as lcmv_beamformer_epochs_native_fem_atlas,
)
from .fem_epochs_custom_atlas_tensor import (
    assemble_custom_tensor_epochs_native_fem as assemble_custom_tensor_epochs_native_fem_atlas,
)

# Atlas-Constrained Source Estimation & Tensor Assembly (CIMT Before Inverse)
from .avg_continuous_atlas import (
    execute_source_estimation_atlas,
    lcmv_beamformer_cimt,
    reduce_leadfield_to_cimt,
    lookup_mni_coordinate,
    lookup_multiple_coordinates,
)
from .avg_continuous_atlas_tensor import assemble_atlas_tensor

# Atlas-Constrained Source Estimation & Tensor Assembly (Epochs - Analytical LCMV)
from .avg_epochs_atlas import (
    execute_source_estimation_epochs_atlas,
    lcmv_beamformer_epochs_atlas,
)


from .avg_epochs_custom_atlas_tensor import (
    assemble_custom_atlas_tensor_epochs,
    map_custom_coords_to_atlas,
    save_custom_atlas_tensor_epochs,
)

from .connectivity import (
    compute_gt_motor_connectivity,
    compute_gt_full_connectivity,
    get_motor_roi_metadata,
    compute_difumo_connectivity,
    compute_cimt_full_connectivity,
    compute_cimt_motor_connectivity,
    get_cimt_motor_network_metadata
)

from .viz import (
    plot_mni_orthoview,
    plot_cimt_rois,
    plot_group_psd_comparison,
)

from .coreg import plot_coregistration

from .avg_epochs_custom_tensor import execute_variable_tensor

# Deep Learning Neural Beamformer (Optional: requires PyTorch)
try:
    from .avg_continuous_atlas_dl import (
        execute_source_estimation_atlas_pytorch,
        lcmv_beamformer_cimt_pytorch,
    )
    from .avg_continuous_atlas_dl_tensor import assemble_dl_tensor_epochs
    from .avg_epochs_atlas_dl import (
        execute_source_estimation_epochs_atlas_dl,
        lcmv_beamformer_epochs_atlas_dl,
    )
    # Matches your GitHub filename exactly
    from .avg_epochs_custom_atlas_dl_tensor import (
        assemble_custom_atlas_tensor_epochs_dl,
        save_custom_atlas_tensor_epochs_dl,
    )
except ImportError:
    execute_source_estimation_atlas_pytorch = None
    lcmv_beamformer_cimt_pytorch = None
    assemble_dl_tensor_epochs = None
    execute_source_estimation_epochs_atlas_dl = None
    lcmv_beamformer_epochs_atlas_dl = None
    assemble_custom_atlas_tensor_epochs_dl = None
    save_custom_atlas_tensor_epochs_dl = None

__version__ = "0.1.0"

__all__ = [
    # Core Pipeline
    "execute_source_estimation",
    "execute_source_estimation_epochs",
    "download_fsaverage", 
    
    # Atlas Extractions
    "gt_extraction",
    "difumo_extraction",
    "cimt_extraction",  
    
    # Tensor / ML Aggregation (CIMT Atlas Standard)
    "make_subject_list",
    "scan_eeg_paths",      
    "save_study_tensor",
    "assemble_tensor",     
    
    # Tensor / ML Aggregation (Epoch-based 4D)
    "assemble_tensor_epochs",
    "save_study_tensor_epochs",
    
    # Tensor / ML Aggregation (Custom MNI Coordinates)
    "assemble_custom_tensor",
    "extract_custom_roi_time_courses",
    "assemble_custom_tensor_epochs",

    # Native-Space Source Estimation & Tensor Assembly (Subject T1 BEM Forward Model)
    "execute_source_estimation_epochs_native",
    "assemble_custom_tensor_epochs_native",

    # FEM Native-Space Source Estimation & Tensor Assembly (SimNIBS Forward Model)
    "execute_source_estimation_epochs_native_fem",
    "assemble_custom_tensor_epochs_native_fem",

    # FEM Native-Space Atlas-Before-Inverse (SimNIBS Forward Model - Constrained)
    "execute_source_estimation_epochs_native_fem_atlas",
    "lcmv_beamformer_epochs_native_fem_atlas",
    "assemble_custom_tensor_epochs_native_fem_atlas",

    # Trial Source Estimation
    "execute_variable_tensor",
    
    # Connectivity Analysis
    "compute_gt_motor_connectivity",
    "compute_gt_full_connectivity", 
    "get_motor_roi_metadata",
    "compute_difumo_connectivity",
    "compute_cimt_full_connectivity",      
    "compute_cimt_motor_connectivity",     
    "get_cimt_motor_network_metadata",     
    
    # Visualization
    "plot_mni_orthoview",
    "plot_cimt_rois",
    "plot_group_psd_comparison",
    "plot_coregistration",

    # Atlas-Constrained Source Estimation (CIMT Before Inverse)
    "execute_source_estimation_atlas",
    "lcmv_beamformer_cimt",
    "reduce_leadfield_to_cimt",
    "lookup_mni_coordinate",
    "lookup_multiple_coordinates",

    # Tensor / ML Aggregation (CIMT Atlas-Before-Inverse)
    "assemble_atlas_tensor",

    # Atlas-Constrained Source Estimation (Epochs - Analytical LCMV)
    "execute_source_estimation_epochs_atlas",
    "lcmv_beamformer_epochs_atlas",
    "assemble_custom_atlas_tensor_epochs",
    "map_custom_coords_to_atlas",
    "save_custom_atlas_tensor_epochs",

    # Deep Learning Neural Beamformer (requires PyTorch)
    "execute_source_estimation_atlas_pytorch",
    "lcmv_beamformer_cimt_pytorch",
    "assemble_dl_tensor_epochs",
    "execute_source_estimation_epochs_atlas_dl",
    "lcmv_beamformer_epochs_atlas_dl",
    "assemble_custom_atlas_tensor_epochs_dl",
    "save_custom_atlas_tensor_epochs_dl",
]
