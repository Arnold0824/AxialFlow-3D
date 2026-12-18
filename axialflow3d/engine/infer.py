"""Full-FOV and sliding-window 3D inference utilities for AxialFlow-3D."""

from __future__ import annotations

from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from axialflow3d.metrics.uncertainty_3d import combine_uncertainty_3d, fit_uncertainty_weights
from axialflow3d.models.axialflow3d import AxialFlow3D


def _tile_starts(length: int, patch: int, overlap: int) -> list[int]:
    if patch <= 0:
        raise ValueError(f"patch size must be > 0, got {patch}")
    if overlap < 0 or overlap >= patch:
        raise ValueError(f"overlap must satisfy 0 <= overlap < patch, got overlap={overlap}, patch={patch}")
    if length <= patch:
        return [0]
    stride = patch - overlap
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def _make_hann_window_3d(
    patch_size: tuple[int, int, int],
    device: torch.device,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Separable 3D Hann window ``(1, 1, pz, py, px)`` in float32 with positive floor."""
    pz, py, px = patch_size
    wz = torch.hann_window(pz, periodic=False, dtype=torch.float32, device=device) if pz > 1 else torch.ones(1, device=device)
    wy = torch.hann_window(py, periodic=False, dtype=torch.float32, device=device) if py > 1 else torch.ones(1, device=device)
    wx = torch.hann_window(px, periodic=False, dtype=torch.float32, device=device) if px > 1 else torch.ones(1, device=device)
    w3d = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    w3d = torch.clamp(w3d, min=eps)
    return w3d[None, None]


def _hard_cut_bounds(starts: list[int], idx: int, patch: int) -> tuple[int, int]:
    """Compute non-overlapping Voronoi ownership slice ``[lo, hi)`` inside tile ``idx``."""
    s = starts[idx]
    if idx == 0:
        lo = 0
    else:
        prev_end = starts[idx - 1] + patch
        mid = (s + prev_end) // 2
        lo = max(0, mid - s)

    if idx == len(starts) - 1:
        hi = patch
    else:
        next_start = starts[idx + 1]
        cur_end = s + patch
        mid = (next_start + cur_end) // 2
        hi = min(patch, mid - s)
    return lo, hi


@torch.no_grad()
def tiled_infer_3d(
    model: Callable[..., torch.Tensor],
    vol: torch.Tensor,
    patch_size: tuple[int, int, int] = (64, 256, 256),
    overlap: tuple[int, int, int] = (0, 32, 32),
    blend: Literal["hann", "none"] = "hann",
    batch_size: int = 1,
    pad_mode: Literal["reflect", "replicate"] = "reflect",
    **model_kwargs: Any,
) -> torch.Tensor:
    """Run 3D sliding-window tiled inference on ``(B, C, Z, H, W)`` volumes.

    Supports both smooth 3D raised-cosine Hann overlap-add blending (``blend="hann"``)
    and unblended Voronoi stitching (``blend="none"``). Setting ``patch_size=(Z, H_tile, W_tile)``
    with ``overlap=(0, ov_y, ov_x)`` performs zero-Z-seam lateral tiling while keeping the
    entire axial stack intact.
    """
    if vol.ndim != 5:
        raise ValueError(f"Expected 5D volume (B, C, Z, H, W), got {tuple(vol.shape)}")
    if blend not in ("hann", "none"):
        raise ValueError(f"blend must be 'hann' or 'none', got {blend!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    b, _, z_orig, h_orig, w_orig = vol.shape
    pz, py, px = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    oz, oy, ox = (int(overlap[0]), int(overlap[1]), int(overlap[2]))
    orig_dtype = vol.dtype
    device = vol.device
    dev_type = device.type if device.type in ("cpu", "cuda", "mps", "xpu") else "cpu"

    pad_z = max(pz - z_orig, 0)
    pad_h = max(py - h_orig, 0)
    pad_w = max(px - w_orig, 0)
    if pad_z > 0 or pad_h > 0 or pad_w > 0:
        actual_pad_mode = (
            pad_mode
            if (pad_mode == "reflect" and pad_z < z_orig and pad_h < h_orig and pad_w < w_orig)
            else "replicate"
        )
        vol_work = F.pad(vol, (0, pad_w, 0, pad_h, 0, pad_z), mode=actual_pad_mode)
    else:
        vol_work = vol

    _, _, z_len, h_len, w_len = vol_work.shape
    z_starts = _tile_starts(z_len, pz, oz)
    y_starts = _tile_starts(h_len, py, oy)
    x_starts = _tile_starts(w_len, px, ox)

    coords: list[tuple[int, int, int, int, int, int]] = []
    for iz, zs in enumerate(z_starts):
        for iy, ys in enumerate(y_starts):
            for ix, xs in enumerate(x_starts):
                coords.append((iz, iy, ix, zs, ys, xs))

    out_acc: torch.Tensor | None = None
    weight_acc: torch.Tensor | None = None
    hann_w = _make_hann_window_3d((pz, py, px), device=device) if blend == "hann" else None

    for start_idx in range(0, len(coords), batch_size):
        chunk = coords[start_idx : start_idx + batch_size]
        patches = [
            vol_work[:, :, zs : zs + pz, ys : ys + py, xs : xs + px]
            for (_, _, _, zs, ys, xs) in chunk
        ]
        batch_in = torch.cat(patches, dim=0)
        batch_out = model(batch_in, **model_kwargs)
        c_out = batch_out.shape[1]

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            batch_out_f = batch_out.float()
            if out_acc is None:
                out_acc = torch.zeros((b, c_out, z_len, h_len, w_len), dtype=torch.float32, device=device)
                weight_acc = torch.zeros((1, 1, z_len, h_len, w_len), dtype=torch.float32, device=device)

            assert weight_acc is not None
            for idx_in_chunk, (iz, iy, ix, zs, ys, xs) in enumerate(chunk):
                tile_pred = batch_out_f[idx_in_chunk * b : (idx_in_chunk + 1) * b]
                if blend == "hann":
                    assert hann_w is not None
                    out_acc[:, :, zs : zs + pz, ys : ys + py, xs : xs + px] += tile_pred * hann_w
                    weight_acc[:, :, zs : zs + pz, ys : ys + py, xs : xs + px] += hann_w
                else:
                    zlo, zhi = _hard_cut_bounds(z_starts, iz, pz)
                    ylo, yhi = _hard_cut_bounds(y_starts, iy, py)
                    xlo, xhi = _hard_cut_bounds(x_starts, ix, px)
                    out_acc[
                        :,
                        :,
                        zs + zlo : zs + zhi,
                        ys + ylo : ys + yhi,
                        xs + xlo : xs + xhi,
                    ] = tile_pred[:, :, zlo:zhi, ylo:yhi, xlo:xhi]
                    weight_acc[
                        :,
                        :,
                        zs + zlo : zs + zhi,
                        ys + ylo : ys + yhi,
                        xs + xlo : xs + xhi,
                    ] = 1.0

    assert out_acc is not None and weight_acc is not None
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        stitched = out_acc / torch.clamp(weight_acc, min=1e-6)
        stitched = stitched[:, :, :z_orig, :h_orig, :w_orig]
    return stitched.to(dtype=orig_dtype)


@torch.inference_mode()
def infer_volume_3d(
    model: AxialFlow3D,
    y: torch.Tensor,
    psf: torch.Tensor | None = None,
    num_steps: int = 4,
    num_trajectories: int = 8,
    otf_lam: float = 0.2,
    poisson_gate: bool = True,
    z_coords: torch.Tensor | None = None,
    external_prior: torch.Tensor | None = None,
    uq_weights: tuple[float, float, float] | None = None,
    traj_batch_size: int = 1,
    amp_dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Run full-FOV 3D physics-guided residual flow inference and voxel-wise UQ."""
    model.eval()
    device = next(model.parameters()).device
    y_dev = y.to(device=device)
    psf_dev = psf.to(device=device) if psf is not None else None
    zc_dev = z_coords.to(device=device) if z_coords is not None else None
    prior_dev = external_prior.to(device=device) if external_prior is not None else None

    use_autocast = amp_dtype is not None and (
        (device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16))
        or (device.type == "cpu" and amp_dtype == torch.bfloat16)
    )
    dt = amp_dtype if amp_dtype is not None else torch.float32
    with torch.amp.autocast(device_type=device.type, dtype=dt, enabled=use_autocast):
        out = model.sample(
            y_dev,
            psf=psf_dev,
            num_steps=num_steps,
            num_trajectories=num_trajectories,
            otf_lam=otf_lam,
            poisson_gate=poisson_gate,
            z_coords=zc_dev,
            external_prior=prior_dev,
            uq_weights=uq_weights,
            traj_batch_size=traj_batch_size,
            generator=generator,
        )
    return out


def calibrate_uncertainty_weights(
    sample_outputs: dict[str, torch.Tensor],
    target: torch.Tensor,
    objective: str = "nll",
    seed: int = 0,
) -> dict[str, Any]:
    """Fit non-negative physical UQ weights ``(lambda_1, lambda_2, lambda_3)`` on held-out validation data."""
    pred = sample_outputs["x_hat"].float().cpu()
    tgt = target.float().cpu()
    sq_err = (pred - tgt) ** 2
    cal = fit_uncertainty_weights(
        var_k=sample_outputs["traj_var"].float().cpu(),
        otf_res=sample_outputs["otf_residual"].float().cpu(),
        pg_sigma=sample_outputs["pg_sigma"].float().cpu(),
        sq_error=sq_err,
        objective=objective,
        seed=seed,
    )
    calibrated_map = combine_uncertainty_3d(
        sample_outputs["traj_var"],
        sample_outputs["otf_residual"],
        sample_outputs["pg_sigma"],
        cal["weights"],
    )
    return {**cal, "uncertainty": calibrated_map}
