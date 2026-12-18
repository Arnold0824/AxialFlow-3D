"""3D SQUIRREL (Super-resolution Quantitative Image Rating and Reporting of Error Locations).

Strictly unsupervised / ground-truth-free optical consistency metric
(Culley et al., Nature Methods 2018) extended to 3D fluorescence microscopy volumes:
1. Re-degrades the restored 3D volume ``pred`` through the 3D OTF/PSF: ``r = H_3D * pred``.
2. Fits optimal non-negative linear intensity rescaling ``(alpha, beta)`` minimizing
   ``||alpha * r + beta - obs||_2^2`` against the raw 3D observation ``obs``.
3. Reports ``rsp`` (Resolution-Scaled Pearson), ``rse`` (Resolution-Scaled RMSE),
   and voxel-wise ``error_map``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from axialflow3d.physics.otf_3d import fft_convolve_3d


def _autocast_device_type(tensor: torch.Tensor) -> str:
    dev_type = tensor.device.type
    return dev_type if dev_type in ("cpu", "cuda", "mps", "xpu") else "cpu"


def _ensure_5d(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    orig_ndim = x.ndim
    if orig_ndim == 5:
        return x, orig_ndim
    if orig_ndim == 4:
        return x.unsqueeze(0), orig_ndim
    if orig_ndim == 3:
        return x.unsqueeze(0).unsqueeze(0), orig_ndim
    raise ValueError(f"Expected 3D, 4D, or 5D volume tensor, got shape {tuple(x.shape)}")


def _restore_ndim(x: torch.Tensor, orig_ndim: int) -> torch.Tensor:
    if orig_ndim == 5:
        return x
    if orig_ndim == 4:
        return x.squeeze(0)
    if orig_ndim == 3:
        return x.squeeze(0).squeeze(0)
    return x


def _squirrel_fit_and_score(
    reproj: torch.Tensor,
    obs_f: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[float, float, float, float, torch.Tensor, torch.Tensor]:
    """Fit optimal non-negative linear rescaling ``(alpha, beta)`` and compute RSP/RSE in float32."""
    dims = (-3, -2, -1)
    mu_r = reproj.mean(dim=dims, keepdim=True)
    mu_o = obs_f.mean(dim=dims, keepdim=True)
    rc = reproj - mu_r
    oc = obs_f - mu_o

    cov = (rc * oc).sum(dim=dims, keepdim=True)
    var_r = (rc * rc).sum(dim=dims, keepdim=True)
    var_o = (oc * oc).sum(dim=dims, keepdim=True)

    alpha = torch.where(var_r > eps, cov / (var_r + eps), torch.zeros_like(cov))
    alpha = torch.clamp(alpha, min=0.0)
    beta = mu_o - alpha * mu_r

    rescaled = alpha * reproj + beta
    diff = rescaled - obs_f
    error_map = torch.abs(diff)
    rse_per_item = torch.sqrt(torch.clamp((diff * diff).mean(dim=dims), min=0.0))

    sc = rescaled - rescaled.mean(dim=dims, keepdim=True)
    var_s = (sc * sc).sum(dim=dims, keepdim=True)
    denom = torch.sqrt(torch.clamp(var_s * var_o, min=0.0))
    rsp_per_item = torch.where(
        denom > eps,
        (sc * oc).sum(dim=dims, keepdim=True) / (denom + eps),
        torch.where(rse_per_item.view_as(denom) <= eps, torch.ones_like(denom), torch.zeros_like(denom)),
    )
    rsp_per_item = torch.clamp(rsp_per_item, min=-1.0, max=1.0)

    return (
        float(rsp_per_item.mean().item()),
        float(rse_per_item.mean().item()),
        float(alpha.mean().item()),
        float(beta.mean().item()),
        error_map,
        rescaled,
    )


@torch.no_grad()
def compute_squirrel_3d(
    pred: torch.Tensor,
    obs: torch.Tensor,
    psf: torch.Tensor,
    boundary: str = "reflect",
    eps: float = 1e-8,
) -> dict[str, float | torch.Tensor]:
    """Compute 3D SQUIRREL RSP, RSE, optimal ``(alpha, beta)``, and 3D error volume."""
    p5, orig_ndim = _ensure_5d(pred)
    o5, _ = _ensure_5d(obs)
    if p5.shape != o5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match obs shape {tuple(o5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p_f = p5.float()
        o_f = o5.to(device=p_f.device, dtype=torch.float32)
        psf_f = psf.to(device=p_f.device, dtype=torch.float32)

        reproj = fft_convolve_3d(p_f, psf_f, boundary=boundary)
        rsp, rse, alpha, beta, error_map, rescaled = _squirrel_fit_and_score(reproj, o_f, eps=eps)

    return {
        "rsp": rsp,
        "rse": rse,
        "alpha": alpha,
        "beta": beta,
        "error_map": _restore_ndim(error_map, orig_ndim),
        "reprojected": _restore_ndim(rescaled, orig_ndim),
    }


@torch.no_grad()
def compute_squirrel_binned_3d(
    pred: torch.Tensor,
    obs: torch.Tensor,
    psf: torch.Tensor,
    bin_xy: int = 4,
    bin_z: int = 1,
    boundary: str = "reflect",
    eps: float = 1e-8,
) -> dict[str, float | torch.Tensor]:
    """Compute low-frequency spatially binned 3D SQUIRREL (ground-truth-free)."""
    bxy = int(bin_xy)
    bz = int(bin_z)
    if bxy < 1 or bz < 1:
        raise ValueError(f"bin_xy and bin_z must be >= 1, got bin_xy={bin_xy}, bin_z={bin_z}")

    p5, orig_ndim = _ensure_5d(pred)
    o5, _ = _ensure_5d(obs)
    if p5.shape != o5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match obs shape {tuple(o5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p_f = p5.float()
        o_f = o5.to(device=p_f.device, dtype=torch.float32)
        psf_f = psf.to(device=p_f.device, dtype=torch.float32)

        reproj = fft_convolve_3d(p_f, psf_f, boundary=boundary)

        Z, H, W = reproj.shape[-3:]
        kz = min(bz, Z)
        ky = min(bxy, H)
        kx = min(bxy, W)
        if kz > 1 or ky > 1 or kx > 1:
            reproj_b = F.avg_pool3d(reproj, kernel_size=(kz, ky, kx), stride=(kz, ky, kx))
            obs_b = F.avg_pool3d(o_f, kernel_size=(kz, ky, kx), stride=(kz, ky, kx))
        else:
            reproj_b = reproj
            obs_b = o_f

        rsp, rse, alpha, beta, error_map, rescaled = _squirrel_fit_and_score(reproj_b, obs_b, eps=eps)

    return {
        "rsp": rsp,
        "rse": rse,
        "rsp_bin4": rsp,
        "rse_bin4": rse,
        "alpha": alpha,
        "beta": beta,
        "error_map": _restore_ndim(error_map, orig_ndim),
        "reprojected": _restore_ndim(rescaled, orig_ndim),
    }
