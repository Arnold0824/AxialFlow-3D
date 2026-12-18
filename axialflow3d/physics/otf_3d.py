"""3D Optical Transfer Function (OTF), PSF generators, FFT convolution, and proximal consistency operators.

Conventions:
- 3D volumes: PyTorch tensors of shape ``(B, C, Z, H, W)`` (default ``C=1``).
- 3D PSF tensors: ``(kz, ky, kx)`` or ``(1, 1, kz, ky, kx)`` (or depth-varying bank
  ``(num_depths, kz, ky, kx)``), float32, non-negative, normalized to sum 1.
- All 3D FFT (``rfftn`` / ``irfftn``) operations are mixed-precision safe: explicitly
  executed in ``float32`` with ``torch.amp.autocast(device_type=..., enabled=False)``.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def _autocast_device_type(tensor: torch.Tensor) -> str:
    dev_type = tensor.device.type
    return dev_type if dev_type in ("cpu", "cuda", "mps", "xpu") else "cpu"


def _ensure_5d_volume(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Promote 3D ``(Z, H, W)`` or 4D ``(C, Z, H, W)`` volume to 5D ``(B, C, Z, H, W)``."""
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


def _extract_psf_3d(psf: torch.Tensor) -> torch.Tensor:
    """Validate PSF tensor rank (3D, 4D depth bank, or 5D batched kernel)."""
    if psf.ndim in (3, 4, 5):
        return psf
    raise ValueError(
        f"Expected PSF of shape (kz, ky, kx), (num_depths, kz, ky, kx), or (B, C, kz, ky, kx), "
        f"got {tuple(psf.shape)}"
    )


def normalize_psf_3d(psf: torch.Tensor) -> torch.Tensor:
    """Clamp a 3D PSF (or bank of 3D PSFs) to be non-negative and normalize energy to sum 1.

    Supports ``(kz, ky, kx)``, ``(num_depths, kz, ky, kx)``, and ``(B, C, kz, ky, kx)``.
    Returns a float32 tensor (or float64 if input is float64) of the same shape.
    """
    if psf.ndim < 3:
        raise ValueError(f"PSF must have at least 3 dimensions, got {tuple(psf.shape)}")
    out_dtype = torch.float64 if psf.dtype == torch.float64 else torch.float32
    psf_f = torch.clamp(psf.to(dtype=out_dtype), min=0.0)
    total = psf_f.sum(dim=(-3, -2, -1), keepdim=True)
    if torch.any(total <= 0.0):
        raise ValueError("PSF must have strictly positive total energy.")
    return psf_f / total


def make_gaussian_psf_3d(
    shape: Sequence[int] = (15, 15, 15),
    sigma_z: float = 2.5,
    sigma_xy: float = 1.2,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Construct a normalized 3D anisotropic Gaussian PSF of shape ``(kz, ky, kx)``.

    Args:
        shape: Kernel size ``(kz, ky, kx)``.
        sigma_z: Axial standard deviation in voxels (> 0).
        sigma_xy: Lateral standard deviation in voxels (> 0), or ``(sigma_y, sigma_x)``.
        device: Target torch device.
    """
    if len(shape) != 3:
        raise ValueError(f"shape must have 3 elements (kz, ky, kx), got {shape}")
    kz, ky, kx = (int(shape[0]), int(shape[1]), int(shape[2]))
    if kz <= 0 or ky <= 0 or kx <= 0:
        raise ValueError(f"PSF dimensions must be positive, got {shape}")

    if isinstance(sigma_xy, (tuple, list)):
        sigma_y, sigma_x = float(sigma_xy[0]), float(sigma_xy[1])
    else:
        sigma_y = sigma_x = float(sigma_xy)
    sigma_z = float(sigma_z)
    if sigma_z <= 0.0 or sigma_y <= 0.0 or sigma_x <= 0.0:
        raise ValueError("sigma_z and sigma_xy must be strictly positive.")

    cz, cy, cx = kz // 2, ky // 2, kx // 2
    zz = torch.arange(kz, dtype=torch.float32, device=device) - float(cz)
    yy = torch.arange(ky, dtype=torch.float32, device=device) - float(cy)
    xx = torch.arange(kx, dtype=torch.float32, device=device) - float(cx)

    gz = torch.exp(-0.5 * (zz / sigma_z) ** 2)
    gy = torch.exp(-0.5 * (yy / sigma_y) ** 2)
    gx = torch.exp(-0.5 * (xx / sigma_x) ** 2)

    psf = gz[:, None, None] * gy[None, :, None] * gx[None, None, :]
    return normalize_psf_3d(psf)


def make_depth_varying_psf_bank(
    num_depths: int,
    shape: Sequence[int] = (15, 15, 15),
    sigma_z_top: float = 2.0,
    sigma_z_bottom: float = 4.5,
    sigma_xy: float = 1.2,
    device: torch.device | str | None = None,
    sigma_xy_bottom: float | None = None,
) -> torch.Tensor:
    """Construct a bank of depth-broadened 3D PSFs of shape ``(num_depths, kz, ky, kx)``.

    Models spherical aberration and tissue scattering broadening along axial depth ``z``,
    interpolating smoothly from ``sigma_z_top`` at shallow depth ``z = 0`` to
    ``sigma_z_bottom`` at deep depth ``z = num_depths - 1``.
    """
    num_depths = int(num_depths)
    if num_depths <= 0:
        raise ValueError(f"num_depths must be positive, got {num_depths}")
    s_xy_bot = float(sigma_xy) if sigma_xy_bottom is None else float(sigma_xy_bottom)

    psfs = []
    denom = max(num_depths - 1, 1)
    for idx in range(num_depths):
        frac = float(idx) / float(denom)
        sz = float(sigma_z_top) + frac * (float(sigma_z_bottom) - float(sigma_z_top))
        sxy = float(sigma_xy) + frac * (s_xy_bot - float(sigma_xy))
        psfs.append(make_gaussian_psf_3d(shape=shape, sigma_z=sz, sigma_xy=sxy, device=device))
    return torch.stack(psfs, dim=0)


def psf_to_otf_3d(
    psf: torch.Tensor,
    vol_shape: tuple[int, int, int],
) -> torch.Tensor:
    """Convert a 3D PSF into its 3D real-input Optical Transfer Function (OTF).

    Centers the PSF origin ``(kz // 2, ky // 2, kx // 2)`` at index ``(0, 0, 0)`` via
    circular shift (zero-phase alignment) and computes ``torch.fft.rfftn`` in float32
    with ``autocast(enabled=False)`` for mixed-precision safety.

    Args:
        psf: PSF tensor of shape ``(kz, ky, kx)``, ``(1, 1, kz, ky, kx)``, or ``(*lead, kz, ky, kx)``.
        vol_shape: Target spatial volume shape ``(Z, H, W)``.

    Returns:
        Complex64 OTF tensor of shape ``(*lead, Z, H, W // 2 + 1)``.
    """
    if len(vol_shape) != 3:
        raise ValueError(f"vol_shape must be (Z, H, W), got {vol_shape}")
    Z, H, W = (int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2]))
    if Z <= 0 or H <= 0 or W <= 0:
        raise ValueError(f"vol_shape entries must be positive, got {vol_shape}")
    if psf.ndim < 3:
        raise ValueError(f"psf must have at least 3 dims, got {tuple(psf.shape)}")

    dev_type = _autocast_device_type(psf)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        psf_f = psf.float()
        lead_shape = psf_f.shape[:-3]
        kz, ky, kx = psf_f.shape[-3:]
        cz, cy, cx = kz // 2, ky // 2, kx // 2

        padded = torch.zeros((*lead_shape, Z, H, W), dtype=torch.float32, device=psf_f.device)
        if kz <= Z and ky <= H and kx <= W:
            padded[..., :kz, :ky, :kx] = psf_f
            shifted = torch.roll(padded, shifts=(-cz, -cy, -cx), dims=(-3, -2, -1))
        else:
            # Periodic wrap-accumulation preserves exact PSF energy when kernel > volume
            iz = (torch.arange(kz, device=psf_f.device) - cz) % Z
            iy = (torch.arange(ky, device=psf_f.device) - cy) % H
            ix = (torch.arange(kx, device=psf_f.device) - cx) % W
            flat_lead = padded.reshape(-1, Z * H * W)
            flat_psf = psf_f.reshape(-1, kz * ky * kx)
            lin_idx = (
                iz[:, None, None] * (H * W) + iy[None, :, None] * W + ix[None, None, :]
            ).reshape(-1)
            flat_lead.index_add_(1, lin_idx, flat_psf)
            shifted = flat_lead.reshape(*lead_shape, Z, H, W)

        return torch.fft.rfftn(shifted, dim=(-3, -2, -1))


def _pad_3d_safe(
    x: torch.Tensor,
    pad_spec: tuple[int, int, int, int, int, int],
    mode: str,
) -> torch.Tensor:
    """Apply 3D padding cleanly, handling reflect bounds if pad >= dim_size."""
    px_l, px_r, py_l, py_r, pz_l, pz_r = pad_spec
    if mode == "reflect":
        Z, H, W = x.shape[-3:]
        if pz_l < Z and pz_r < Z and py_l < H and py_r < H and px_l < W and px_r < W:
            return F.pad(x, pad_spec, mode="reflect")
        out = x
        for dim_idx, (pl, pr) in enumerate([(px_l, px_r), (py_l, py_r), (pz_l, pz_r)]):
            rem_l, rem_r = pl, pr
            while rem_l > 0 or rem_r > 0:
                cur_len = out.shape[-1 - dim_idx]
                if cur_len <= 1:
                    step_pad = [0, 0, 0, 0, 0, 0]
                    step_pad[2 * dim_idx] = rem_l
                    step_pad[2 * dim_idx + 1] = rem_r
                    out = F.pad(out, tuple(step_pad), mode="replicate")
                    break
                sl = min(rem_l, cur_len - 1)
                sr = min(rem_r, cur_len - 1)
                step_pad = [0, 0, 0, 0, 0, 0]
                step_pad[2 * dim_idx] = sl
                step_pad[2 * dim_idx + 1] = sr
                out = F.pad(out, tuple(step_pad), mode="reflect")
                rem_l -= sl
                rem_r -= sr
        return out
    return F.pad(x, pad_spec, mode=mode)


def _fft_convolve_single_psf(
    x_5d: torch.Tensor,
    psf_f: torch.Tensor,
    boundary: str,
) -> torch.Tensor:
    """Float32 FFT convolution of 5D volume ``x_5d`` with a single (or batched 5D) PSF."""
    Z, H, W = x_5d.shape[-3:]
    kz, ky, kx = psf_f.shape[-3:]
    cz, cy, cx = kz // 2, ky // 2, kx // 2

    if boundary == "circular":
        otf = psf_to_otf_3d(psf_f, (Z, H, W))
        if otf.ndim == 3:
            otf = otf.unsqueeze(0).unsqueeze(0)
        x_fft = torch.fft.rfftn(x_5d, dim=(-3, -2, -1))
        return torch.fft.irfftn(x_fft * otf, s=(Z, H, W), dim=(-3, -2, -1))

    if boundary in ("reflect", "replicate", "constant"):
        pz_l, pz_r = kz - 1 - cz, cz
        py_l, py_r = ky - 1 - cy, cy
        px_l, px_r = kx - 1 - cx, cx
        x_pad = _pad_3d_safe(x_5d, (px_l, px_r, py_l, py_r, pz_l, pz_r), mode=boundary)
        Zp, Hp, Wp = x_pad.shape[-3:]
        otf = psf_to_otf_3d(psf_f, (Zp, Hp, Wp))
        if otf.ndim == 3:
            otf = otf.unsqueeze(0).unsqueeze(0)
        x_fft = torch.fft.rfftn(x_pad, dim=(-3, -2, -1))
        conv_pad = torch.fft.irfftn(x_fft * otf, s=(Zp, Hp, Wp), dim=(-3, -2, -1))
        return conv_pad[..., pz_l : pz_l + Z, py_l : py_l + H, px_l : px_l + W]

    raise ValueError(f"Unsupported boundary mode '{boundary}'. Expected 'circular' or 'reflect'.")


def fft_convolve_3d(
    x: torch.Tensor,
    psf: torch.Tensor,
    boundary: str = "circular",
) -> torch.Tensor:
    """Convolve a 3D volume with a 3D PSF (or depth-varying PSF bank) via 3D FFT-OTF.

    Exact match (``< 1e-5``) to spatial ``F.conv3d`` with flipped kernel and matching boundary.
    Fully mixed-precision safe: runs FFTs in float32 under ``autocast(enabled=False)`` and casts
    back to ``x.dtype``.

    Args:
        x: Volume tensor of shape ``(B, C, Z, H, W)`` (also accepts 3D/4D).
        psf: PSF tensor of shape ``(kz, ky, kx)``, ``(1, 1, kz, ky, kx)``, or a depth-varying
            PSF bank of shape ``(num_depths, kz, ky, kx)``.
        boundary: ``"circular"`` (default) or ``"reflect"`` (also supports ``"replicate"``).
    """
    orig_dtype = x.dtype
    x_5d, orig_ndim = _ensure_5d_volume(x)
    psf_checked = _extract_psf_3d(psf)

    dev_type = _autocast_device_type(x_5d)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        x_f = x_5d.float()
        psf_f = psf_checked.to(device=x_f.device, dtype=torch.float32)

        if psf_f.ndim == 4:
            M, kz, ky, kx = psf_f.shape
            Z = x_f.shape[-3]
            if M == 1:
                out_f = _fft_convolve_single_psf(x_f, psf_f[0], boundary=boundary)
            elif M <= 8:
                out_f = torch.zeros_like(x_f)
                z_pos = torch.linspace(0.0, float(M - 1), Z, device=x_f.device, dtype=torch.float32)
                for m in range(M):
                    w_m = torch.clamp(1.0 - torch.abs(z_pos - float(m)), min=0.0)
                    if torch.any(w_m > 0.0):
                        conv_m = _fft_convolve_single_psf(x_f, psf_f[m], boundary=boundary)
                        out_f = out_f + conv_m * w_m.view(1, 1, Z, 1, 1)
            else:
                mat = psf_f.reshape(M, kz * ky * kx)
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
                energy = torch.cumsum(s**2, dim=0) / torch.clamp((s**2).sum(), min=1e-12)
                rank = int(torch.searchsorted(energy, torch.tensor(0.999999, device=x_f.device)).item()) + 1
                rank = min(rank, M, 8)
                coeffs = u[:, :rank] * s[:rank]
                if M != Z:
                    coeffs = F.interpolate(
                        coeffs.T.unsqueeze(0), size=Z, mode="linear", align_corners=True
                    ).squeeze(0).T
                basis = vh[:rank].reshape(rank, kz, ky, kx)
                out_f = torch.zeros_like(x_f)
                for r in range(rank):
                    conv_r = _fft_convolve_single_psf(x_f, basis[r], boundary=boundary)
                    out_f = out_f + conv_r * coeffs[:, r].view(1, 1, Z, 1, 1)
        else:
            out_f = _fft_convolve_single_psf(x_f, psf_f, boundary=boundary)

    out = _restore_ndim(out_f, orig_ndim)
    return out.to(dtype=orig_dtype)


def _format_depth_weight(
    depth_weight: torch.Tensor,
    x_shape: tuple[int, int, int, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Broadcast ``depth_weight`` to match ``(B, C, Z, H, W)``."""
    B, C, Z, H, W = x_shape
    w = torch.clamp(depth_weight.to(device=device, dtype=torch.float32), min=0.0)
    if w.ndim == 1 and w.shape[0] == Z:
        return w.view(1, 1, Z, 1, 1)
    if w.ndim == 2 and w.shape == (B, Z):
        return w.view(B, 1, Z, 1, 1)
    if w.ndim == 3 and w.shape == (Z, H, W):
        return w.view(1, 1, Z, H, W)
    if w.ndim == 5:
        return w
    raise ValueError(
        f"depth_weight of shape {tuple(depth_weight.shape)} cannot broadcast to volume shape {x_shape}"
    )


def proximal_otf_step_3d(
    x: torch.Tensor,
    y: torch.Tensor,
    psf: torch.Tensor,
    lam: float = 0.2,
    depth_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Closed-form 3D Fourier proximal OTF consistency step.

    Solves:
        ``argmin_u 0.5 * ||u - x||_2^2 + 0.5 * lam * ||H_3D * u - y||_2^2``

    When ``depth_weight`` ``W >= 0`` is supplied, performs the preconditioned proximal
    majorization-minimization step for the depth-weighted data fidelity term
    ``0.5 * lam * ||sqrt(W) * (H_3D * u - y)||_2^2``, reducing identically to the exact
    closed-form Fourier step when ``W`` is constant and strictly decreasing the weighted
    forward residual for any non-negative ``W``.
    """
    lam_f = float(lam)
    if lam_f < 0.0:
        raise ValueError(f"lam must be non-negative, got {lam}")
    if lam_f == 0.0:
        return x

    orig_dtype = x.dtype
    x_5d, orig_ndim = _ensure_5d_volume(x)
    y_5d, _ = _ensure_5d_volume(y)
    if x_5d.shape != y_5d.shape:
        raise ValueError(f"x shape {tuple(x_5d.shape)} must match y shape {tuple(y_5d.shape)}")

    dev_type = _autocast_device_type(x_5d)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        x_f = x_5d.float()
        y_f = y_5d.to(device=x_f.device, dtype=torch.float32)
        psf_f = psf.to(device=x_f.device, dtype=torch.float32)
        if psf_f.ndim == 4:
            psf_f = normalize_psf_3d(psf_f.mean(dim=0))

        Z, H, W = x_f.shape[-3:]
        otf = psf_to_otf_3d(psf_f, (Z, H, W))
        if otf.ndim == 3:
            otf = otf.unsqueeze(0).unsqueeze(0)

        x_fft = torch.fft.rfftn(x_f, dim=(-3, -2, -1))
        otf_conj = torch.conj(otf)
        otf_abs2 = (otf.real * otf.real) + (otf.imag * otf.imag)

        if depth_weight is None:
            y_fft = torch.fft.rfftn(y_f, dim=(-3, -2, -1))
            u_fft = (x_fft + lam_f * otf_conj * y_fft) / (1.0 + lam_f * otf_abs2)
            u_f = torch.fft.irfftn(u_fft, s=(Z, H, W), dim=(-3, -2, -1))
        else:
            w = _format_depth_weight(depth_weight, tuple(x_f.shape), x_f.device)
            w_max = float(w.max().item())
            if w_max <= 0.0:
                u_f = x_f
            else:
                w_norm = w / w_max
                lam_eff = lam_f * w_max
                hx = torch.fft.irfftn(otf * x_fft, s=(Z, H, W), dim=(-3, -2, -1))
                y_tilde = hx + w_norm * (y_f - hx)
                y_tilde_fft = torch.fft.rfftn(y_tilde, dim=(-3, -2, -1))
                u_fft = (x_fft + lam_eff * otf_conj * y_tilde_fft) / (1.0 + lam_eff * otf_abs2)
                u_f = torch.fft.irfftn(u_fft, s=(Z, H, W), dim=(-3, -2, -1))

    out = _restore_ndim(u_f, orig_ndim)
    return out.to(dtype=orig_dtype)
