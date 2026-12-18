"""3D Fourier Shell Correlation (3D FRC) and orthogonal XY/XZ/YZ 2D FRC resolution metrics.

Voxel spacing convention:
    ``voxel_size_nm = (dx, dy, dz)`` in nanometers (default ``(100.0, 100.0, 300.0)``),
    corresponding to volume axes ``(W, H, Z)`` of PyTorch tensors ``(B, C, Z, H, W)``.

Supports both canonical microscopy resolution criteria:
- Fixed ``1/7`` (``0.143``) threshold (Nieuwenhuizen et al., Nature Methods 2013).
- Half-bit information threshold (van Heel & Schatz, JSB 2005).
"""

from __future__ import annotations

import math

import torch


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


def _tukey_1d(length: int, alpha: float = 0.25, device: torch.device | None = None) -> torch.Tensor:
    """1D cosine-tapered Tukey window for edge apodization."""
    if length <= 4 or alpha <= 0.0:
        return torch.ones(length, dtype=torch.float32, device=device)
    n = torch.arange(length, dtype=torch.float32, device=device)
    width = alpha * float(length - 1) / 2.0
    if width <= 0.0:
        return torch.ones(length, dtype=torch.float32, device=device)
    w = torch.ones(length, dtype=torch.float32, device=device)
    left = n < width
    right = n > (float(length - 1) - width)
    w[left] = 0.5 * (1.0 + torch.cos(math.pi * (n[left] / width - 1.0)))
    w[right] = 0.5 * (
        1.0 + torch.cos(math.pi * ((n[right] - (float(length - 1) - width)) / width))
    )
    return w


def _rfft_hermitian_weights(orig_last_len: int, device: torch.device) -> torch.Tensor:
    """Multiplicity weights so ``rfftn`` shells match full ``fftn`` shells identically."""
    rlen = orig_last_len // 2 + 1
    w = torch.full((rlen,), 2.0, dtype=torch.float32, device=device)
    w[0] = 1.0
    if orig_last_len % 2 == 0 and rlen > 1:
        w[-1] = 1.0
    return w


def _halfbit_threshold(counts: torch.Tensor) -> torch.Tensor:
    """van Heel & Schatz (2005) half-bit FRC/FSC threshold curve."""
    n = torch.clamp(counts, min=1.0)
    sqrt_n = torch.sqrt(n)
    return (0.2071 + 1.9102 / sqrt_n) / (1.2071 + 0.9102 / sqrt_n)


def _extract_resolution_nm(
    freqs: torch.Tensor,
    frc: torch.Tensor,
    threshold: torch.Tensor,
) -> float:
    """Find first sub-bin threshold crossing and return resolution ``1 / f_cut`` in nm."""
    if freqs.numel() < 2:
        return float("inf") if freqs.numel() == 0 else float(1.0 / max(float(freqs[-1].item()), 1e-12))

    f_pos = freqs[1:]
    c_pos = frc[1:]
    t_pos = threshold[1:]

    below = torch.nonzero(c_pos < t_pos, as_tuple=False)
    if below.numel() == 0:
        f_cut = float(f_pos[-1].item())
        return float(1.0 / max(f_cut, 1e-12))

    first_idx = int(below[0].item())
    if first_idx == 0:
        f1 = float(f_pos[0].item())
        t1 = float(t_pos[0].item())
        c1 = float(c_pos[0].item())
        d0 = max(1.0 - t1, 1e-6)
        d1 = c1 - t1
        frac = d0 / max(d0 - d1, 1e-12)
        f_cut = max(frac * f1, 0.25 * f1)
        return float(1.0 / max(f_cut, 1e-12))

    f0 = float(f_pos[first_idx - 1].item())
    f1 = float(f_pos[first_idx].item())
    d0 = float((c_pos[first_idx - 1] - t_pos[first_idx - 1]).item())
    d1 = float((c_pos[first_idx] - t_pos[first_idx]).item())
    frac = d0 / max(d0 - d1, 1e-12)
    f_cut = f0 + frac * (f1 - f0)
    return float(1.0 / max(f_cut, 1e-12))


def _compute_auc_normalized(freqs: torch.Tensor, frc: torch.Tensor) -> float:
    """Normalized area under the positive-frequency FRC curve in ``[0, 1]``."""
    if freqs.numel() < 2:
        return 0.0
    f_pos = freqs[1:]
    c_pos = torch.clamp(frc[1:], min=0.0, max=1.0)
    span = float((f_pos[-1] - f_pos[0]).item())
    if span <= 1e-12:
        return float(c_pos.mean().item())
    area = float(torch.trapezoid(c_pos, f_pos).item())
    return float(max(0.0, min(1.0, area / span)))


def _bin_radial_frc(
    cross: torch.Tensor,
    pow1: torch.Tensor,
    pow2: torch.Tensor,
    radius: torch.Tensor,
    weights: torch.Tensor,
    f_max: float,
    df: float,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Accumulate weighted Fourier shell/ring correlation over radial frequency bins."""
    n_bins = max(2, int(math.floor(f_max / max(df, 1e-12))))
    bin_idx = torch.clamp(torch.round(radius / max(df, 1e-12)).long(), min=0, max=n_bins)
    mask = radius <= (f_max + 1e-12)

    idx_m = bin_idx[mask]
    w_m = weights[mask]
    c_m = cross[mask] * w_m
    p1_m = pow1[mask] * w_m
    p2_m = pow2[mask] * w_m
    r_m = radius[mask] * w_m

    # Move bincount to CPU when running on MPS (weighted bincount is unsupported on some MPS builds)
    if idx_m.device.type == "mps":
        idx_c = idx_m.cpu()
        w_c, c_c, p1_c, p2_c, r_c = w_m.cpu(), c_m.cpu(), p1_m.cpu(), p2_m.cpu(), r_m.cpu()
        minlen = n_bins + 1
        num = torch.bincount(idx_c, weights=c_c, minlength=minlen).float()
        den1 = torch.bincount(idx_c, weights=p1_c, minlength=minlen).float()
        den2 = torch.bincount(idx_c, weights=p2_c, minlength=minlen).float()
        counts = torch.bincount(idx_c, weights=w_c, minlength=minlen).float()
        freq_sum = torch.bincount(idx_c, weights=r_c, minlength=minlen).float()
    else:
        minlen = n_bins + 1
        num = torch.bincount(idx_m, weights=c_m, minlength=minlen).float()
        den1 = torch.bincount(idx_m, weights=p1_m, minlength=minlen).float()
        den2 = torch.bincount(idx_m, weights=p2_m, minlength=minlen).float()
        counts = torch.bincount(idx_m, weights=w_m, minlength=minlen).float()
        freq_sum = torch.bincount(idx_m, weights=r_m, minlength=minlen).float()

    valid = counts > 0.0
    counts_v = counts[valid]
    freqs_v = freq_sum[valid] / counts_v
    denom_v = torch.sqrt(torch.clamp(den1[valid] * den2[valid], min=0.0))

    frc_v = torch.where(denom_v > eps, num[valid] / (denom_v + eps), torch.zeros_like(denom_v))
    frc_v = torch.clamp(frc_v, min=-1.0, max=1.0)
    if freqs_v.numel() > 0:
        freqs_v[0] = 0.0
    return freqs_v, frc_v, counts_v


def frc_3d_curve(
    vol1: torch.Tensor,
    vol2: torch.Tensor,
    voxel_size_nm: tuple[float, float, float] = (100.0, 100.0, 300.0),
    apply_window: bool = True,
) -> dict[str, torch.Tensor | float]:
    """Compute the 3D Fourier Shell Correlation curve and resolution cutoffs for a 3D volume ``(Z, H, W)``."""
    if vol1.ndim != 3 or vol2.ndim != 3 or vol1.shape != vol2.shape:
        raise ValueError(f"Expected matching 3D (Z, H, W) volumes, got {vol1.shape} and {vol2.shape}")
    dx, dy, dz = (float(voxel_size_nm[0]), float(voxel_size_nm[1]), float(voxel_size_nm[2]))
    if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError(f"voxel_size_nm must be strictly positive, got {voxel_size_nm}")

    dev_type = _autocast_device_type(vol1)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        v1 = vol1.float()
        v2 = vol2.to(device=v1.device, dtype=torch.float32)
        Z, H, W = v1.shape

        v1 = v1 - v1.mean()
        v2 = v2 - v2.mean()
        if apply_window:
            wz = _tukey_1d(Z, 0.25, v1.device)
            wy = _tukey_1d(H, 0.25, v1.device)
            wx = _tukey_1d(W, 0.25, v1.device)
            win = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
            v1 = v1 * win
            v2 = v2 * win

        f1 = torch.fft.rfftn(v1, dim=(-3, -2, -1))
        f2 = torch.fft.rfftn(v2, dim=(-3, -2, -1))

        cross = f1.real * f2.real + f1.imag * f2.imag
        pow1 = f1.real * f1.real + f1.imag * f1.imag
        pow2 = f2.real * f2.real + f2.imag * f2.imag

        fz = torch.fft.fftfreq(Z, d=dz, device=v1.device)
        fy = torch.fft.fftfreq(H, d=dy, device=v1.device)
        fx = torch.fft.rfftfreq(W, d=dx, device=v1.device)
        radius = torch.sqrt(fz[:, None, None] ** 2 + fy[None, :, None] ** 2 + fx[None, None, :] ** 2)

        w_x = _rfft_hermitian_weights(W, v1.device)
        weights = w_x.view(1, 1, -1).expand(Z, H, fx.numel())

        f_max = max(0.5 / dx, 0.5 / dy, 0.5 / dz)
        df = max(1.0 / (H * dy), 1.0 / (W * dx))
        freqs, frc, counts = _bin_radial_frc(cross, pow1, pow2, radius, weights, f_max=f_max, df=df)

        thr_1_7 = torch.full_like(frc, 1.0 / 7.0)
        thr_hb = _halfbit_threshold(counts)

        if float(pow1.sum().item()) <= 1e-12 or float(pow2.sum().item()) <= 1e-12:
            fallback = float(1.0 / max(float(freqs[1].item()), 1e-12)) if freqs.numel() > 1 else 0.0
            return {
                "freqs_nm_inv": freqs,
                "frc": frc,
                "halfbit_threshold": thr_hb,
                "res_1_7_nm": fallback,
                "res_halfbit_nm": fallback,
                "auc": 0.0,
            }

        res_1_7 = _extract_resolution_nm(freqs, frc, thr_1_7)
        res_hb = _extract_resolution_nm(freqs, frc, thr_hb)
        auc = _compute_auc_normalized(freqs, frc)
        return {
            "freqs_nm_inv": freqs,
            "frc": frc,
            "halfbit_threshold": thr_hb,
            "res_1_7_nm": res_1_7,
            "res_halfbit_nm": res_hb,
            "auc": auc,
        }


def frc_2d_stack_curve(
    stack1: torch.Tensor,
    stack2: torch.Tensor,
    spacing_nm: tuple[float, float],
    apply_window: bool = True,
) -> dict[str, torch.Tensor | float]:
    """Compute pooled ensemble 2D FRC over a stack of 2D planes ``(S, M, N)`` with spacing ``(dM, dN)``."""
    if stack1.ndim != 3 or stack2.ndim != 3 or stack1.shape != stack2.shape:
        raise ValueError(f"Expected matching 3D plane stacks (S, M, N), got {stack1.shape} and {stack2.shape}")
    dm, dn = float(spacing_nm[0]), float(spacing_nm[1])
    if dm <= 0.0 or dn <= 0.0:
        raise ValueError(f"spacing_nm must be strictly positive, got {spacing_nm}")

    dev_type = _autocast_device_type(stack1)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        s1 = stack1.float()
        s2 = stack2.to(device=s1.device, dtype=torch.float32)
        _, M, N = s1.shape

        s1 = s1 - s1.mean(dim=(-2, -1), keepdim=True)
        s2 = s2 - s2.mean(dim=(-2, -1), keepdim=True)
        if apply_window:
            wm = _tukey_1d(M, 0.25, s1.device)
            wn = _tukey_1d(N, 0.25, s1.device)
            win = wm[None, :, None] * wn[None, None, :]
            s1 = s1 * win
            s2 = s2 * win

        f1 = torch.fft.rfft2(s1, dim=(-2, -1))
        f2 = torch.fft.rfft2(s2, dim=(-2, -1))

        cross = (f1.real * f2.real + f1.imag * f2.imag).sum(dim=0)
        pow1 = (f1.real * f1.real + f1.imag * f1.imag).sum(dim=0)
        pow2 = (f2.real * f2.real + f2.imag * f2.imag).sum(dim=0)

        fm = torch.fft.fftfreq(M, d=dm, device=s1.device)
        fn = torch.fft.rfftfreq(N, d=dn, device=s1.device)
        radius = torch.sqrt(fm[:, None] ** 2 + fn[None, :] ** 2)

        w_n = _rfft_hermitian_weights(N, s1.device)
        weights = w_n.view(1, -1).expand(M, fn.numel())

        f_max = min(0.5 / dm, 0.5 / dn)
        df = max(1.0 / (M * dm), 1.0 / (N * dn))
        freqs, frc, counts = _bin_radial_frc(cross, pow1, pow2, radius, weights, f_max=f_max, df=df)

        thr_1_7 = torch.full_like(frc, 1.0 / 7.0)
        thr_hb = _halfbit_threshold(counts)

        if float(pow1.sum().item()) <= 1e-12 or float(pow2.sum().item()) <= 1e-12:
            fallback = float(1.0 / max(float(freqs[1].item()), 1e-12)) if freqs.numel() > 1 else 0.0
            return {
                "freqs_nm_inv": freqs,
                "frc": frc,
                "halfbit_threshold": thr_hb,
                "res_1_7_nm": fallback,
                "res_halfbit_nm": fallback,
                "auc": 0.0,
            }

        res_1_7 = _extract_resolution_nm(freqs, frc, thr_1_7)
        res_hb = _extract_resolution_nm(freqs, frc, thr_hb)
        auc = _compute_auc_normalized(freqs, frc)
        return {
            "freqs_nm_inv": freqs,
            "frc": frc,
            "halfbit_threshold": thr_hb,
            "res_1_7_nm": res_1_7,
            "res_halfbit_nm": res_hb,
            "auc": auc,
        }


@torch.no_grad()
def compute_frc_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    voxel_size_nm: tuple[float, float, float] = (100.0, 100.0, 300.0),
    apply_window: bool = True,
) -> dict[str, float]:
    """Compute 3D FSC and orthogonal XY, XZ, YZ spatial resolution (in nm)."""
    p5 = _ensure_5d(pred)
    t5 = _ensure_5d(target)
    if p5.shape != t5.shape:
        raise ValueError(f"pred shape {tuple(p5.shape)} must match target shape {tuple(t5.shape)}")
    dx, dy, dz = (float(voxel_size_nm[0]), float(voxel_size_nm[1]), float(voxel_size_nm[2]))

    keys = (
        "frc_3d_res_1_7_nm",
        "frc_3d_res_halfbit_nm",
        "frc_xy_res_1_7_nm",
        "frc_xy_res_halfbit_nm",
        "frc_xz_res_1_7_nm",
        "frc_xz_res_halfbit_nm",
        "frc_yz_res_1_7_nm",
        "frc_yz_res_halfbit_nm",
        "frc_axial_res_1_7_nm",
        "frc_axial_res_halfbit_nm",
        "frc_3d_auc",
    )
    accum = {k: 0.0 for k in keys}
    B, C = p5.shape[:2]
    total = float(B * C)

    for b in range(B):
        for c in range(C):
            v1 = p5[b, c]
            v2 = t5[b, c]
            c3d = frc_3d_curve(v1, v2, voxel_size_nm=(dx, dy, dz), apply_window=apply_window)
            cxy = frc_2d_stack_curve(v1, v2, spacing_nm=(dy, dx), apply_window=apply_window)
            cxz = frc_2d_stack_curve(
                v1.permute(1, 0, 2), v2.permute(1, 0, 2), spacing_nm=(dz, dx), apply_window=apply_window
            )
            cyz = frc_2d_stack_curve(
                v1.permute(2, 0, 1), v2.permute(2, 0, 1), spacing_nm=(dz, dy), apply_window=apply_window
            )

            accum["frc_3d_res_1_7_nm"] += float(c3d["res_1_7_nm"])
            accum["frc_3d_res_halfbit_nm"] += float(c3d["res_halfbit_nm"])
            accum["frc_xy_res_1_7_nm"] += float(cxy["res_1_7_nm"])
            accum["frc_xy_res_halfbit_nm"] += float(cxy["res_halfbit_nm"])
            accum["frc_xz_res_1_7_nm"] += float(cxz["res_1_7_nm"])
            accum["frc_xz_res_halfbit_nm"] += float(cxz["res_halfbit_nm"])
            accum["frc_yz_res_1_7_nm"] += float(cyz["res_1_7_nm"])
            accum["frc_yz_res_halfbit_nm"] += float(cyz["res_halfbit_nm"])
            accum["frc_axial_res_1_7_nm"] += 0.5 * (float(cxz["res_1_7_nm"]) + float(cyz["res_1_7_nm"]))
            accum["frc_axial_res_halfbit_nm"] += 0.5 * (
                float(cxz["res_halfbit_nm"]) + float(cyz["res_halfbit_nm"])
            )
            accum["frc_3d_auc"] += float(c3d["auc"])

    return {k: v / total for k, v in accum.items()}
