"""3D fluorescence microscopy evaluation metrics suite."""

from axialflow3d.metrics.frc_3d import compute_frc_3d, frc_2d_stack_curve, frc_3d_curve
from axialflow3d.metrics.metrics_3d import (
    affine_psnr_3d,
    boundary_seam_mae_3d,
    compute_all_metrics_3d,
    depth_stratified_metrics_3d,
    ms_ssim_3d,
    nrmse_3d,
    orthogonal_ssim_3d,
    otf_reprojection_error_3d,
    pearson_3d,
    psnr_3d,
    ssim_3d,
    zero_collapse_flag_3d,
)
from axialflow3d.metrics.squirrel_3d import compute_squirrel_3d, compute_squirrel_binned_3d
from axialflow3d.metrics.uncertainty_3d import (
    combine_uncertainty_3d,
    compute_ause_3d,
    compute_error_interception_auroc,
    compute_gaussian_nll_3d,
    compute_unsupervised_uncertainty_3d,
    fit_uncertainty_weights,
)

__all__ = [
    "psnr_3d",
    "ssim_3d",
    "ms_ssim_3d",
    "nrmse_3d",
    "pearson_3d",
    "affine_psnr_3d",
    "zero_collapse_flag_3d",
    "depth_stratified_metrics_3d",
    "orthogonal_ssim_3d",
    "otf_reprojection_error_3d",
    "boundary_seam_mae_3d",
    "compute_all_metrics_3d",
    "frc_3d_curve",
    "frc_2d_stack_curve",
    "compute_frc_3d",
    "compute_squirrel_3d",
    "compute_squirrel_binned_3d",
    "compute_ause_3d",
    "compute_gaussian_nll_3d",
    "compute_error_interception_auroc",
    "fit_uncertainty_weights",
    "combine_uncertainty_3d",
    "compute_unsupervised_uncertainty_3d",
]
