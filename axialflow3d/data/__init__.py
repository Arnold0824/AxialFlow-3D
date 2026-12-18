"""Volumetric 3D fluorescence microscopy datasets and synthetic phantom generators."""

from axialflow3d.data.dataset_3d import (
    DATASET_PHYSICS,
    Microscopy3DDataset,
    SyntheticMicroscopy3DDataset,
    VolumeRecord,
    compute_z_coords,
    get_default_psf,
    get_voxel_size_nm,
    make_synthetic_fluorescence_phantom,
    pad_or_crop_3d,
    unpack_tar_shards,
)

__all__ = [
    "DATASET_PHYSICS",
    "VolumeRecord",
    "Microscopy3DDataset",
    "SyntheticMicroscopy3DDataset",
    "compute_z_coords",
    "pad_or_crop_3d",
    "unpack_tar_shards",
    "make_synthetic_fluorescence_phantom",
    "get_default_psf",
    "get_voxel_size_nm",
]
