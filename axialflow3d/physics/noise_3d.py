"""Depth-dependent non-stationary Poisson-Gaussian noise forward model and variance estimator.

Models the physical 3D fluorescence microscopy acquisition process:
    y(z, y, x) = Poisson(photon_scale * alpha(z) * (clean_blur + bg)) / (photon_scale * alpha(z))
                 + N(0, read_sigma^2)
where ``alpha(z)`` captures Beer-Lambert depth photon transmission decaying with imaging depth ``z``.
"""

from __future__ import annotations

import torch


def _autocast_device_type(tensor: torch.Tensor) -> str:
    dev_type = tensor.device.type
    return dev_type if dev_type in ("cpu", "cuda", "mps", "xpu") else "cpu"


def _broadcast_alpha_z(
    alpha_z: torch.Tensor | None,
    ref: torch.Tensor,
) -> torch.Tensor:
    """Broadcast ``alpha_z`` to match a 3D/4D/5D reference volume along the Z axis."""
    if alpha_z is None:
        return torch.ones(1, dtype=torch.float32, device=ref.device)
    a = alpha_z.to(device=ref.device, dtype=torch.float32)
    z_len = ref.shape[-3]
    if a.ndim == 1 and a.shape[0] == z_len:
        if ref.ndim == 5:
            return a.view(1, 1, z_len, 1, 1)
        if ref.ndim == 4:
            return a.view(1, z_len, 1, 1)
        return a.view(z_len, 1, 1)
    if a.ndim == 5 and ref.ndim == 3:
        return a.squeeze(0).squeeze(0)
    if a.ndim == 5 and ref.ndim == 4:
        return a.squeeze(0)
    return a


def depth_attenuation_profile(
    z_len: int,
    alpha_top: float = 1.0,
    alpha_bottom: float = 0.25,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a smooth Beer-Lambert depth photon attenuation profile of shape ``(1, 1, Z, 1, 1)``.

    Args:
        z_len: Number of axial slices ``Z``.
        alpha_top: Effective transmission at shallow top slice ``z = 0``.
        alpha_bottom: Effective transmission at deep bottom slice ``z = Z - 1``.
        device: Target torch device.
    """
    z_len = int(z_len)
    if z_len <= 0:
        raise ValueError(f"z_len must be positive, got {z_len}")
    a_top = float(alpha_top)
    a_bot = float(alpha_bottom)
    if a_top <= 0.0 or a_bot <= 0.0:
        raise ValueError("alpha_top and alpha_bottom must be strictly positive.")

    if z_len == 1:
        prof = torch.tensor([a_top], dtype=torch.float32, device=device)
    else:
        u = torch.linspace(0.0, 1.0, z_len, dtype=torch.float32, device=device)
        prof = a_top * torch.exp(u * torch.log(torch.tensor(a_bot / a_top, dtype=torch.float32, device=device)))
    return prof.view(1, 1, z_len, 1, 1)


def estimate_poisson_gaussian_sigma(
    y: torch.Tensor,
    alpha_z: torch.Tensor | None = None,
    photon_scale: float = 100.0,
    read_sigma: float = 0.01,
    bg: float = 0.0,
) -> torch.Tensor:
    """Estimate voxel-wise Poisson-Gaussian noise standard deviation ``sigma_PG(z, y, x)``.

    Under the forward acquisition model
        ``Var(y) = (signal + bg) / (photon_scale * alpha(z)) + read_sigma^2``,
    estimates the local noise std purely from the noisy observation ``y`` without ground truth.
    """
    p_scale = float(photon_scale)
    r_sig = float(read_sigma)
    if p_scale <= 0.0:
        raise ValueError(f"photon_scale must be strictly positive, got {photon_scale}")
    if r_sig < 0.0:
        raise ValueError(f"read_sigma must be non-negative, got {read_sigma}")

    orig_dtype = y.dtype
    dev_type = _autocast_device_type(y)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        y_f = y.float()
        alpha_f = torch.clamp(_broadcast_alpha_z(alpha_z, y_f), min=1e-6)
        eff_scale = p_scale * alpha_f
        bg_t = torch.as_tensor(bg, dtype=torch.float32, device=y_f.device)
        bg_pos = torch.clamp(bg_t, min=0.0)
        expected_intensity = torch.clamp(y_f - bg_t, min=0.0) + bg_pos
        variance = expected_intensity / eff_scale + (r_sig * r_sig)
        sigma = torch.sqrt(torch.clamp(variance, min=1e-12))

    return sigma.to(dtype=orig_dtype)


def simulate_depth_poisson_gaussian(
    clean_blur: torch.Tensor,
    alpha_z: torch.Tensor | None = None,
    photon_scale: float = 100.0,
    read_sigma: float = 0.01,
    bg: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Simulate depth-dependent non-stationary Poisson-Gaussian microscopy noise.

    Args:
        clean_blur: Blurred clean 3D signal ``H_3D * x`` of shape ``(B, C, Z, H, W)`` (or 3D/4D).
        alpha_z: Depth photon transmission profile ``(1, 1, Z, 1, 1)`` (defaults to 1.0).
        photon_scale: Reference peak photon budget at ``alpha_z = 1.0``.
        read_sigma: Additive Gaussian camera read-noise standard deviation.
        bg: Background fluorescence / dark offset level.
        generator: Optional ``torch.Generator`` for deterministic sampling.
    """
    p_scale = float(photon_scale)
    r_sig = float(read_sigma)
    if p_scale <= 0.0:
        raise ValueError(f"photon_scale must be strictly positive, got {photon_scale}")
    if r_sig < 0.0:
        raise ValueError(f"read_sigma must be non-negative, got {read_sigma}")

    orig_dtype = clean_blur.dtype
    dev_type = _autocast_device_type(clean_blur)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        clean_f = clean_blur.float()
        alpha_f = torch.clamp(_broadcast_alpha_z(alpha_z, clean_f), min=1e-6)
        eff_scale = p_scale * alpha_f
        bg_t = torch.as_tensor(bg, dtype=torch.float32, device=clean_f.device)

        rate = torch.clamp(clean_f + bg_t, min=0.0) * eff_scale
        counts = torch.poisson(rate, generator=generator)
        shot_noisy = counts / eff_scale

        if r_sig > 0.0:
            read_noise = torch.randn(
                clean_f.shape,
                dtype=torch.float32,
                device=clean_f.device,
                generator=generator,
            ) * r_sig
            noisy = shot_noisy + read_noise
        else:
            noisy = shot_noisy

    return noisy.to(dtype=orig_dtype)
