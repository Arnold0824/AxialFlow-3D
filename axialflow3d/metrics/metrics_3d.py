"""Comprehensive 3D fluorescence microscopy evaluation metrics suite.

Covers:
1. Voxel fidelity: 3D PSNR, true 3D SSIM, 3D MS-SSIM, NRMSE, 3D Pearson, affine-normalized PSNR.
2. Depth stratification: shallow (Top 30%) / mid (Mid 40%) / deep (Bottom 30%) PSNR and 3D SSIM.
3. Orthogonal anisotropy and optical resolution: XY vs XZ/YZ separated SSIM + 3D/2D FRC (nm).
4. Physics consistency and anti-hallucination: 3D SQUIRREL (RSP/RSE), OTF reprojection RMSE,
   and tile Boundary Seam MAE.
5. 3D uncertainty calibration: 3D AUSE, Held-out Gaussian NLL, error-voxel interception AUROC.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from axialflow3d.metrics.frc_3d import compute_frc_3d
from axialflow3d.metrics.squirrel_3d import compute_squirrel_3d, compute_squirrel_binned_3d
from axialflow3d.metrics.uncertainty_3d import (
    compute_ause_3d,
    compute_error_interception_auroc,
    compute_gaussian_nll_3d,
)
from axialflow3d.physics.otf_3d import fft_convolve_3d


def _autocast_device_type(tensor: torch.Tensor) -> str:
    dev_type = tensor.device.type
    return dev_type if dev_type in ("cpu", "cuda", "mps", "xpu") else "cpu"


def _ensure_5d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 5:
        return x
    if x.ndim == 4:
        return x.unsqueeze(0)
    if x.ndim == 3:
        return x.unsqueeze(0).unsqueeze(0)
    raise ValueError(f"Expected 3D, 4D, or 5D volume tensor, got shape {tuple(x.shape)}")


def _resolve_data_range(target: torch.Tensor, data_range: float | None) -> float:
    if data_range is not None:
        dr = float(data_range)
        if dr <= 0.0:
            raise ValueError(f"data_range must be positive, got {data_range}")
        return dr
    t_min = float(target.min().item())
    t_max = float(target.max().item())
    if t_min >= -0.5 and t_max <= 1.5:
        return 1.0
    return max(t_max - t_min, 1e-6)


def _gaussian_1d(win_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(win_size, dtype=torch.float32, device=device) - float(win_size - 1) / 2.0
    g = torch.exp(-0.5 * (coords / max(float(sigma), 1e-6)) ** 2)
    return g / g.sum()


def _adaptive_odd_win(dim_len: int, max_win: int) -> int:
    w = min(int(dim_len), int(max_win))
    if w % 2 == 0:
        w = max(1, w - 1)
    return max(1, w)


@torch.no_grad()
def psnr_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float | None = None,
    eps: float = 1e-12,
) -> float:
    """Compute 3D Peak Signal-to-Noise Ratio (dB), averaged over ``(B, C)``."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dr = _resolve_data_range(t, data_range)
        mse = ((p - t) ** 2).mean(dim=(-3, -2, -1))
        psnr = 10.0 * torch.log10((dr * dr) / torch.clamp(mse, min=eps))
        return float(psnr.mean().item())


@torch.no_grad()
def nrmse_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Compute Euclidean Normalized RMSE ``||pred - target||_2 / (||target||_2 + eps)``."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        num = torch.sqrt(torch.clamp(((p - t) ** 2).sum(dim=(-3, -2, -1)), min=0.0))
        den = torch.sqrt(torch.clamp((t * t).sum(dim=(-3, -2, -1)), min=0.0)) + eps
        return float((num / den).mean().item())


@torch.no_grad()
def pearson_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Compute 3D Pearson correlation coefficient ``r`` in ``[-1, 1]``."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dims = (-3, -2, -1)
        pc = p - p.mean(dim=dims, keepdim=True)
        tc = t - t.mean(dim=dims, keepdim=True)
        var_p = (pc * pc).sum(dim=dims)
        var_t = (tc * tc).sum(dim=dims)
        denom = torch.sqrt(torch.clamp(var_p * var_t, min=0.0))
        mse = ((p - t) ** 2).mean(dim=dims)
        r = torch.where(
            denom > eps,
            (pc * tc).sum(dim=dims) / (denom + eps),
            torch.where(mse <= eps, torch.ones_like(denom), torch.zeros_like(denom)),
        )
        r = torch.clamp(r, min=-1.0, max=1.0)
        return float(r.mean().item())


@torch.no_grad()
def affine_psnr_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """CARE-style optimal affine-normalized 3D PSNR (Weigert et al., Nature Methods 2018)."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dims = (-3, -2, -1)
        mu_p = p.mean(dim=dims, keepdim=True)
        mu_t = t.mean(dim=dims, keepdim=True)
        pc = p - mu_p
        tc = t - mu_t
        var_p = (pc * pc).sum(dim=dims, keepdim=True)
        cov = (pc * tc).sum(dim=dims, keepdim=True)
        a = torch.where(var_p > eps, cov / (var_p + eps), torch.zeros_like(cov))
        a = torch.clamp(a, min=0.0)
        b = mu_t - a * mu_p
        pred_aff = a * p + b

        mse = ((pred_aff - t) ** 2).mean(dim=dims)
        t_max = t.amax(dim=dims)
        t_min = t.amin(dim=dims)
        dr = torch.clamp(t_max - t_min, min=1e-6)
        psnr = 10.0 * torch.log10((dr * dr) / torch.clamp(mse, min=eps))
        return float(psnr.mean().item())


@torch.no_grad()
def zero_collapse_flag_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    std_ratio_threshold: float = 0.1,
    eps: float = 1e-12,
) -> float:
    """Flag variance-collapsed predictions where ``pred.std() < std_ratio_threshold * target.std()``."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dims = (-3, -2, -1)
        std_p = p.std(dim=dims, unbiased=False)
        std_t = t.std(dim=dims, unbiased=False)
        collapsed = (std_t > eps) & (std_p < float(std_ratio_threshold) * std_t)
        return float(collapsed.float().mean().item())


def _ssim_3d_components(
    p: torch.Tensor,
    t: torch.Tensor,
    data_range: float,
    win_size: int = 7,
    sigma: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute true 3D SSIM, luminance ``l``, and contrast-structure ``cs`` maps via 3D Gaussian conv."""
    B, C, Z, H, W = p.shape
    wz = _adaptive_odd_win(Z, win_size)
    wy = _adaptive_odd_win(H, win_size)
    wx = _adaptive_odd_win(W, win_size)

    gz = _gaussian_1d(wz, sigma, p.device)
    gy = _gaussian_1d(wy, sigma, p.device)
    gx = _gaussian_1d(wx, sigma, p.device)
    k3d = (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).view(1, 1, wz, wy, wx)
    k3d = k3d.expand(C, 1, wz, wy, wx).contiguous()

    def _smooth(x: torch.Tensor) -> torch.Tensor:
        return F.conv3d(x, k3d, padding=0, groups=C)

    mu_p = _smooth(p)
    mu_t = _smooth(t)
    mu_p2 = mu_p * mu_p
    mu_t2 = mu_t * mu_t
    mu_pt = mu_p * mu_t

    sig_p2 = torch.clamp(_smooth(p * p) - mu_p2, min=0.0)
    sig_t2 = torch.clamp(_smooth(t * t) - mu_t2, min=0.0)
    sig_pt = _smooth(p * t) - mu_pt

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    lum = (2.0 * mu_pt + c1) / (mu_p2 + mu_t2 + c1)
    cs = (2.0 * sig_pt + c2) / (sig_p2 + sig_t2 + c2)
    ssim_map = lum * cs
    return ssim_map, lum, cs


@torch.no_grad()
def ssim_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float | None = None,
    win_size: int = 7,
    sigma: float = 1.5,
) -> float:
    """Compute true 3D Structural Similarity (SSIM) using a 3D Gaussian window."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dr = _resolve_data_range(t, data_range)
        ssim_map, _, _ = _ssim_3d_components(p, t, dr, win_size=win_size, sigma=sigma)
        return float(ssim_map.mean().item())


@torch.no_grad()
def ms_ssim_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float | None = None,
    win_size: int = 7,
    sigma: float = 1.5,
    weights: Sequence[float] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
) -> float:
    """Compute true 3D Multi-Scale SSIM, adapting to anisotropic or compact 3D volumes."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dr = _resolve_data_range(t, data_range)

        cs_list: list[torch.Tensor] = []
        lum_last: torch.Tensor | None = None
        max_scales = len(weights)

        cur_p, cur_t = p, t
        for s_idx in range(max_scales):
            _, lum, cs = _ssim_3d_components(cur_p, cur_t, dr, win_size=win_size, sigma=sigma)
            cs_val = torch.clamp(cs.mean(dim=(-3, -2, -1)), min=1e-6)
            lum_val = torch.clamp(lum.mean(dim=(-3, -2, -1)), min=1e-6)
            cs_list.append(cs_val)
            lum_last = lum_val

            Z, H, W = cur_p.shape[-3:]
            kz = 2 if Z >= 6 else 1
            ky = 2 if H >= 6 else 1
            kx = 2 if W >= 6 else 1
            if kz == 1 and ky == 1 and kx == 1:
                break
            if s_idx + 1 < max_scales:
                cur_p = F.avg_pool3d(cur_p, kernel_size=(kz, ky, kx), stride=(kz, ky, kx))
                cur_t = F.avg_pool3d(cur_t, kernel_size=(kz, ky, kx), stride=(kz, ky, kx))

        n_used = len(cs_list)
        w_t = torch.tensor(weights[:n_used], dtype=torch.float32, device=p.device)
        w_t = w_t / w_t.sum()

        log_score = torch.zeros_like(cs_list[0])
        for j in range(n_used - 1):
            log_score = log_score + w_t[j] * torch.log(cs_list[j])
        assert lum_last is not None
        log_score = log_score + w_t[-1] * torch.log(torch.clamp(lum_last * cs_list[-1], min=1e-6))
        return float(torch.exp(log_score).mean().item())


def _ssim_2d_batch(
    p2d: torch.Tensor,
    t2d: torch.Tensor,
    data_range: float,
    win_size: int = 7,
    sigma: float = 1.5,
) -> float:
    """Compute mean 2D SSIM over a batch of 2D planes ``(N, 1, H, W)``."""
    H, W = p2d.shape[-2:]
    wy = _adaptive_odd_win(H, win_size)
    wx = _adaptive_odd_win(W, win_size)
    gy = _gaussian_1d(wy, sigma, p2d.device)
    gx = _gaussian_1d(wx, sigma, p2d.device)
    k2d = (gy[:, None] * gx[None, :]).view(1, 1, wy, wx).contiguous()

    mu_p = F.conv2d(p2d, k2d, padding=0)
    mu_t = F.conv2d(t2d, k2d, padding=0)
    mu_p2 = mu_p * mu_p
    mu_t2 = mu_t * mu_t
    mu_pt = mu_p * mu_t

    sig_p2 = torch.clamp(F.conv2d(p2d * p2d, k2d, padding=0) - mu_p2, min=0.0)
    sig_t2 = torch.clamp(F.conv2d(t2d * t2d, k2d, padding=0) - mu_t2, min=0.0)
    sig_pt = F.conv2d(p2d * t2d, k2d, padding=0) - mu_pt

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2.0 * mu_pt + c1) * (2.0 * sig_pt + c2)) / (
        (mu_p2 + mu_t2 + c1) * (sig_p2 + sig_t2 + c2)
    )
    return float(ssim_map.mean().item())


@torch.no_grad()
def orthogonal_ssim_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float | None = None,
    win_size: int = 7,
    sigma: float = 1.5,
) -> dict[str, float]:
    """Compute separated lateral (XY) and axial (XZ, YZ) 2D SSIM across all orthogonal planes."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dr = _resolve_data_range(t, data_range)
        B, C, Z, H, W = p.shape

        p_xy = p.reshape(B * C * Z, 1, H, W)
        t_xy = t.reshape(B * C * Z, 1, H, W)
        ssim_xy = _ssim_2d_batch(p_xy, t_xy, dr, win_size=win_size, sigma=sigma)

        p_xz = p.permute(0, 1, 3, 2, 4).reshape(B * C * H, 1, Z, W)
        t_xz = t.permute(0, 1, 3, 2, 4).reshape(B * C * H, 1, Z, W)
        ssim_xz = _ssim_2d_batch(p_xz, t_xz, dr, win_size=win_size, sigma=sigma)

        p_yz = p.permute(0, 1, 4, 2, 3).reshape(B * C * W, 1, Z, H)
        t_yz = t.permute(0, 1, 4, 2, 3).reshape(B * C * W, 1, Z, H)
        ssim_yz = _ssim_2d_batch(p_yz, t_yz, dr, win_size=win_size, sigma=sigma)

    return {
        "ssim_xy": ssim_xy,
        "ssim_xz": ssim_xz,
        "ssim_yz": ssim_yz,
        "ssim_axial": 0.5 * (ssim_xz + ssim_yz),
    }


@torch.no_grad()
def depth_stratified_metrics_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float | None = None,
) -> dict[str, float]:
    """Compute shallow (Top 30%) / mid (Mid 40%) / deep (Bottom 30%) Z-stratified PSNR and 3D SSIM."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dr = _resolve_data_range(t, data_range)
        Z = p.shape[-3]

        if Z < 3:
            slices = {"shallow": (0, Z), "mid": (0, Z), "deep": (0, Z)}
        else:
            n_edge = max(1, int(round(0.30 * Z)))
            if 2 * n_edge >= Z:
                n_edge = max(1, Z // 3)
            z_top = n_edge
            z_bot_start = Z - n_edge
            slices = {
                "shallow": (0, z_top),
                "mid": (z_top, z_bot_start),
                "deep": (z_bot_start, Z),
            }

        out: dict[str, float] = {}
        for name, (s0, s1) in slices.items():
            ps = p[:, :, s0:s1]
            ts = t[:, :, s0:s1]
            out[f"psnr_{name}"] = psnr_3d(ps, ts, data_range=dr)
            out[f"ssim_{name}"] = ssim_3d(ps, ts, data_range=dr)

        out["psnr_depth_drop"] = out["psnr_shallow"] - out["psnr_deep"]
        return out


@torch.no_grad()
def otf_reprojection_error_3d(
    pred: torch.Tensor,
    obs: torch.Tensor,
    psf: torch.Tensor,
    boundary: str = "reflect",
) -> float:
    """Compute 3D OTF forward reprojection RMSE ``sqrt(mean((H_3D * pred - obs)^2))``."""
    p5 = _ensure_5d(pred)
    o5 = _ensure_5d(obs)
    if p5.shape != o5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match obs shape {tuple(o5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        o = o5.to(device=p.device, dtype=torch.float32)
        reproj = fft_convolve_3d(p, psf, boundary=boundary)
        return float(torch.sqrt(torch.clamp(((reproj - o) ** 2).mean(), min=0.0)).item())


def _resolve_tile_triple(val: int | Sequence[int], name: str, allow_zero: bool = False) -> tuple[int, int, int]:
    if isinstance(val, int):
        triple = (val, val, val)
    elif len(val) == 3:
        triple = (int(val[0]), int(val[1]), int(val[2]))
    else:
        raise ValueError(f"{name} must be an int or 3-tuple (tz, ty, tx), got {val}")
    min_ok = 0 if allow_zero else 1
    if any(v < min_ok for v in triple):
        raise ValueError(f"{name} entries must be >= {min_ok}, got {val}")
    return triple


def _tile_seam_boundaries(length: int, patch: int, overlap: int) -> list[int]:
    """Compute exact 1D internal tile boundary indices for tiled inference."""
    if overlap >= patch:
        raise ValueError(f"tile_overlap ({overlap}) must be strictly less than tile_size ({patch})")
    if length <= patch:
        return []
    if overlap == 0:
        return list(range(patch, length, patch))

    stride = patch - overlap
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)

    hi_bound = max(1, length - 2)
    planes = sorted(
        {
            (starts[i + 1] + (starts[i] + patch)) // 2
            for i in range(len(starts) - 1)
            if 1 <= (starts[i + 1] + (starts[i] + patch)) // 2 <= hi_bound
        }
    )
    return planes


@torch.no_grad()
def boundary_seam_mae_3d(
    pred: torch.Tensor,
    tile_size: int | Sequence[int],
    target: torch.Tensor | None = None,
    tile_overlap: int | Sequence[int] | None = None,
    *,
    overlap: int | Sequence[int] | None = None,
) -> dict[str, float]:
    """Quantify tile boundary seam discontinuities given ``tile_size = (tz, ty, tx)``."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target) if target is not None else None
    if t5 is not None and t5.shape != p5.shape:
        raise ValueError(f"target shape {tuple(t5.shape)} must match pred shape {tuple(p5.shape)}")

    patches = _resolve_tile_triple(tile_size, "tile_size", allow_zero=False)
    if tile_overlap is not None and overlap is not None:
        o_a = _resolve_tile_triple(tile_overlap, "tile_overlap", allow_zero=True)
        o_b = _resolve_tile_triple(overlap, "overlap", allow_zero=True)
        if o_a != o_b:
            raise ValueError(f"Conflicting tile_overlap={o_a} and overlap={o_b}")
        overlaps = o_a
    elif tile_overlap is not None:
        overlaps = _resolve_tile_triple(tile_overlap, "tile_overlap", allow_zero=True)
    elif overlap is not None:
        overlaps = _resolve_tile_triple(overlap, "overlap", allow_zero=True)
    else:
        overlaps = (0, 0, 0)

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32) if t5 is not None else None

        axis_names = ("z", "y", "x")
        axis_dims = (2, 3, 4)
        axis_excess: dict[str, float] = {}
        all_excess: list[float] = []
        all_raw: list[float] = []
        all_ref: list[float] = []
        num_boundaries = 0

        for name, dim, patch, ov in zip(axis_names, axis_dims, patches, overlaps):
            length = p.shape[dim]
            boundaries = _tile_seam_boundaries(length, patch, ov)
            if not boundaries:
                axis_excess[name] = 0.0
                continue

            bdry_jumps = []
            int_jumps = []
            ref_jumps = []
            for b in boundaries:
                num_boundaries += 1
                s_curr = torch.select(p, dim, b)
                s_prev = torch.select(p, dim, b - 1)
                j_b = torch.abs(s_curr - s_prev).mean()
                bdry_jumps.append(float(j_b.item()))

                local_int = []
                if b >= 2:
                    s_prev2 = torch.select(p, dim, b - 2)
                    local_int.append(float(torch.abs(s_prev - s_prev2).mean().item()))
                if b + 1 < length:
                    s_next = torch.select(p, dim, b + 1)
                    local_int.append(float(torch.abs(s_next - s_curr).mean().item()))
                int_jumps.append(sum(local_int) / len(local_int) if local_int else 0.0)

                if t is not None:
                    gt_diff = torch.select(t, dim, b) - torch.select(t, dim, b - 1)
                    pred_diff = s_curr - s_prev
                    ref_jumps.append(float(torch.abs(pred_diff - gt_diff).mean().item()))

            mean_bdry = sum(bdry_jumps) / len(bdry_jumps)
            mean_int = sum(int_jumps) / len(int_jumps)
            excess = max(0.0, mean_bdry - mean_int)
            axis_excess[name] = excess
            all_excess.append(excess)
            all_raw.append(mean_bdry)
            if ref_jumps:
                all_ref.append(sum(ref_jumps) / len(ref_jumps))

    out: dict[str, float] = {
        "boundary_seam_mae": (sum(all_excess) / len(all_excess)) if all_excess else 0.0,
        "boundary_seam_mae_z": axis_excess["z"],
        "boundary_seam_mae_y": axis_excess["y"],
        "boundary_seam_mae_x": axis_excess["x"],
        "raw_boundary_jump_mae": (sum(all_raw) / len(all_raw)) if all_raw else 0.0,
        "num_boundaries": float(num_boundaries),
    }
    if t is not None:
        out["boundary_seam_mae_ref"] = (sum(all_ref) / len(all_ref)) if all_ref else 0.0
    return out


@torch.no_grad()
def compute_all_metrics_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    obs: torch.Tensor | None = None,
    psf: torch.Tensor | None = None,
    uncertainty: torch.Tensor | None = None,
    voxel_size_nm: tuple[float, float, float] = (100.0, 100.0, 300.0),
    tile_size: int | Sequence[int] | None = None,
    tile_overlap: int | Sequence[int] | None = None,
    data_range: float | None = None,
    boundary: str = "reflect",
    overlap: int | Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute the full unified 3D fluorescence microscopy evaluation metric dictionary."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")

    dev_type = _autocast_device_type(p5)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = p5.float()
        t = t5.to(device=p.device, dtype=torch.float32)
        dr = _resolve_data_range(t, data_range)

        results: dict[str, float] = {}

        results["psnr_3d"] = psnr_3d(p, t, data_range=dr)
        results["ssim_3d"] = ssim_3d(p, t, data_range=dr)
        results["ms_ssim_3d"] = ms_ssim_3d(p, t, data_range=dr)
        results["nrmse_3d"] = nrmse_3d(p, t)
        results["pearson_3d"] = pearson_3d(p, t)
        results["affine_psnr_3d"] = affine_psnr_3d(p, t)
        results["zero_collapse_flag"] = zero_collapse_flag_3d(p, t)

        results.update(depth_stratified_metrics_3d(p, t, data_range=dr))
        results.update(orthogonal_ssim_3d(p, t, data_range=dr))
        results.update(compute_frc_3d(p, t, voxel_size_nm=voxel_size_nm))

        if obs is not None and psf is not None:
            o5 = _ensure_5d(obs).to(device=p.device, dtype=torch.float32)
            sq = compute_squirrel_3d(p, o5, psf, boundary=boundary)
            results["squirrel_rsp"] = float(sq["rsp"])
            results["squirrel_rse"] = float(sq["rse"])
            sq_b4 = compute_squirrel_binned_3d(p, o5, psf, bin_xy=4, bin_z=1, boundary=boundary)
            results["squirrel_rsp_bin4"] = float(sq_b4["rsp"])
            results["squirrel_rse_bin4"] = float(sq_b4["rse"])
            results["otf_reprojection_rmse"] = otf_reprojection_error_3d(p, o5, psf, boundary=boundary)

        if tile_size is not None:
            seams = boundary_seam_mae_3d(
                p,
                tile_size=tile_size,
                target=t,
                tile_overlap=tile_overlap,
                overlap=overlap,
            )
            results["boundary_seam_mae"] = float(seams["boundary_seam_mae"])
            results["boundary_seam_mae_z"] = float(seams["boundary_seam_mae_z"])
            results["boundary_seam_mae_y"] = float(seams["boundary_seam_mae_y"])
            results["boundary_seam_mae_x"] = float(seams["boundary_seam_mae_x"])
            results["boundary_seam_mae_ref"] = float(seams["boundary_seam_mae_ref"])

        if uncertainty is not None:
            u5 = _ensure_5d(uncertainty).to(device=p.device, dtype=torch.float32)
            ause_res = compute_ause_3d(p, t, u5)
            results["ause_3d"] = float(ause_res["ause"])
            results["nll_3d"] = compute_gaussian_nll_3d(p, t, u5, is_variance=True)
            results["error_interception_auroc"] = compute_error_interception_auroc(p, t, u5)

    for k, v in results.items():
        if not math.isfinite(float(v)):
            raise FloatingPointError(f"Non-finite metric '{k}': {v}")
    return results
