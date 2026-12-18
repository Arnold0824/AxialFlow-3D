"""AxialFlow-3D: Depth-Aware Full-Axial 3D Physics-Guided Residual Flow Matching.

Core architecture for volumetric fluorescence microscopy restoration and
hallucination-bounded 3D voxel uncertainty quantification.

Tensor conventions:
    - 3D volumes: ``(B, C, Z, H, W)``, default ``C = 1``.
    - 3D PSF: ``(kz, ky, kx)`` or ``(1, 1, kz, ky, kx)``, float32 normalized to sum 1.
    - Normalized depth coordinates: ``z_coords`` in ``[0, 1]``, shape ``(Z,)`` or ``(B, Z)``.

All 3D FFT (``rfftn`` / ``irfftn``) operations are explicitly wrapped in
``torch.amp.autocast(device_type=..., enabled=False)`` using float32 for
strict mixed-precision safety.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from axialflow3d.physics import (
    estimate_poisson_gaussian_sigma,
    fft_convolve_3d,
    proximal_otf_step_3d,
)


def _autocast_device_type(tensor: torch.Tensor) -> str:
    dev_type = tensor.device.type
    return dev_type if dev_type in ("cpu", "cuda", "mps", "xpu") else "cpu"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AxialFlow3DConfig:
    """Configuration for AxialFlow-3D full-axial restoration and residual flow matching."""

    # I/O channels
    in_channels: int = 1
    out_channels: int = 1

    # Backbone channel hierarchy and depth
    base_channels: int = 32
    channel_mults: tuple[int, ...] = (1, 2, 4)
    encoder_blocks: tuple[int, ...] = (2, 2, 2)
    decoder_blocks: tuple[int, ...] = (2, 2)
    bottleneck_blocks: int = 2
    # Lateral-only downsampling preserves full axial Z resolution throughout the U-Net
    axial_downsample_stages: tuple[bool, ...] = (False, False)

    # Core architectural modules
    use_z_film: bool = True
    use_axial_attn: bool = True
    use_axial_ms_conv: bool = True
    use_fno_3d: bool = True
    use_residual_flow: bool = True
    use_otf_projection: bool = True

    # Memory scaling switches (preserve full Z while compressing lateral VRAM footprint)
    spatial_fold: bool = False
    grad_checkpointing: bool = False

    # Conditioning and global operator hyperparameters
    z_embed_dim: int = 64
    time_embed_dim: int = 64
    axial_attn_heads: int = 4
    axial_attn_chunk_size: int = 4096
    fno_modes_z: int = 8
    fno_modes_xy: int = 8

    # Residual Conditional Flow Matching velocity network
    flow_channels: int = 24
    flow_channel_mults: tuple[int, ...] = (1, 2, 4)
    flow_blocks_per_level: int = 1

    # Depth-aware external 2D/2.5D foundation-prior fusion head
    foundation_prior_fusion: bool = True

    # Training loss weights
    loss_det_weight: float = 1.0
    loss_grad_weight: float = 0.02
    loss_fft_weight: float = 0.01
    loss_flow_weight: float = 0.5
    loss_otf_weight: float = 0.05
    charbonnier_eps: float = 1e-3
    residual_scale: float = 0.08
    residual_clip: float = 2.0
    sigma_min: float = 1e-4

    # Stationary endpoint residual flow matching and foreground Poisson gating
    flow_prior_std: float = 0.35
    flow_prediction_type: str = "r1"  # "r1" (clean endpoint prediction) or "v" (velocity)
    flow_fg_threshold: float = 0.15
    flow_fg_sharpness: float = 6.0

    # Default ODE sampling and physics-calibrated uncertainty parameters
    default_num_steps: int = 4
    default_num_trajectories: int = 8
    default_otf_lam: float = 0.2
    default_poisson_gate: bool = True
    default_uq_weights: tuple[float, float, float] = (1.0, 1.0, 0.5)
    pg_photon_scale: float = 100.0
    pg_read_sigma: float = 0.01
    pg_alpha_top: float = 1.0
    pg_alpha_bottom: float = 0.25

    def __post_init__(self) -> None:
        if float(self.residual_scale) <= 0.0:
            raise ValueError(f"residual_scale must be strictly positive, got {self.residual_scale}")
        if float(self.flow_prior_std) <= 0.0:
            raise ValueError(f"flow_prior_std must be strictly positive, got {self.flow_prior_std}")
        if self.flow_prediction_type not in ("r1", "v"):
            raise ValueError(
                f"flow_prediction_type must be 'r1' or 'v', got {self.flow_prediction_type!r}"
            )
        n_levels = len(self.channel_mults)
        if n_levels < 2:
            raise ValueError("channel_mults must have at least 2 levels.")
        if len(self.encoder_blocks) != n_levels:
            raise ValueError(
                f"encoder_blocks length ({len(self.encoder_blocks)}) must match "
                f"channel_mults length ({n_levels})."
            )
        if len(self.decoder_blocks) != n_levels - 1:
            raise ValueError(
                f"decoder_blocks length ({len(self.decoder_blocks)}) must be "
                f"len(channel_mults) - 1 ({n_levels - 1})."
            )
        if len(self.axial_downsample_stages) != n_levels - 1:
            raise ValueError(
                f"axial_downsample_stages length ({len(self.axial_downsample_stages)}) "
                f"must be len(channel_mults) - 1 ({n_levels - 1})."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers and Low-Level Building Blocks
# ---------------------------------------------------------------------------

def _sinusoidal_encoding(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for arbitrary-shape float coordinates in [0, 1]."""
    half = dim // 2
    device = values.device
    v = values.float().unsqueeze(-1)
    if half == 0:
        return v
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angles = v * freqs * math.pi
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _canonicalize_z_coords(
    z_coords: torch.Tensor | None,
    batch_size: int,
    z_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Return normalized depth coordinates of shape ``(B, Z)`` in float32."""
    if z_coords is None:
        if z_len <= 1:
            z = torch.zeros((1, 1), device=device, dtype=torch.float32)
        else:
            z = torch.linspace(0.0, 1.0, steps=z_len, device=device, dtype=torch.float32).unsqueeze(0)
        return z.expand(batch_size, z_len).contiguous()

    z = z_coords.to(device=device, dtype=torch.float32)
    if z.ndim == 1:
        z = z.unsqueeze(0).expand(batch_size, -1)
    elif z.ndim == 2:
        if z.shape[0] == 1 and batch_size > 1:
            z = z.expand(batch_size, -1)
    elif z.ndim == 5:
        z = z[:, 0, :, 0, 0]
        if z.shape[0] == 1 and batch_size > 1:
            z = z.expand(batch_size, -1)
    else:
        raise ValueError(f"Unsupported z_coords shape {tuple(z_coords.shape)}")

    if z.shape[-1] != z_len:
        z = F.interpolate(z.unsqueeze(1), size=z_len, mode="linear", align_corners=False).squeeze(1)
    return z.contiguous()


def _pearson_3d_batch(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable per-(B, C) 3D Pearson correlation in ``[-1, 1]``."""
    with torch.amp.autocast(device_type=_autocast_device_type(a), enabled=False):
        a_f = a.float()
        b_f = b.float()
        dims = (-3, -2, -1)
        ac = a_f - a_f.mean(dim=dims, keepdim=True)
        bc = b_f - b_f.mean(dim=dims, keepdim=True)
        cov = (ac * bc).mean(dim=dims)
        var_a = (ac * ac).mean(dim=dims).clamp_min(0.0)
        var_b = (bc * bc).mean(dim=dims).clamp_min(0.0)
        denom = torch.sqrt(var_a * var_b + eps * eps)
        return (cov / denom).clamp(-1.0, 1.0)


def _affine_align_y_to_ref(
    y: torch.Tensor,
    ref: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unsupervised scalar least-squares affine calibration matching observation y to ref = H*x0_hat.

    Solves ``min_{a >= 0, b} ||a * y + b - ref||_2^2`` per-(B, C) in float32 so multi-laser-power
    fluorescence microscopy stacks map cleanly into target intensity scale without ground truth.

    Returns ``(y_cal, corr, a_scale)`` where ``corr`` and ``a_scale`` have shape ``(B, C, 1, 1, 1)``.
    """
    with torch.amp.autocast(device_type=_autocast_device_type(y), enabled=False):
        y_f = y.float()
        r_f = ref.detach().float()
        dims = (-3, -2, -1)
        mu_y = y_f.mean(dim=dims, keepdim=True)
        mu_r = r_f.mean(dim=dims, keepdim=True)
        yc = y_f - mu_y
        rc = r_f - mu_r
        var_y = (yc * yc).mean(dim=dims, keepdim=True).clamp_min(0.0)
        var_r = (rc * rc).mean(dim=dims, keepdim=True).clamp_min(0.0)
        cov = (yc * rc).mean(dim=dims, keepdim=True)
        a = torch.clamp(cov / (var_y + eps), min=0.0)
        b = mu_r - a * mu_y
        y_cal = a * y_f + b
        corr = torch.clamp(
            cov / torch.sqrt(var_y * var_r + eps * eps),
            min=0.0,
            max=1.0,
        )
    return y_cal.to(y.dtype), corr, a


def _randn_with_generator(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if generator is None:
        return torch.randn(shape, device=device, dtype=dtype)
    gen_device = getattr(generator, "device", torch.device("cpu"))
    if gen_device == device:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)
    return torch.randn(shape, device=gen_device, dtype=torch.float32, generator=generator).to(
        device=device, dtype=dtype
    )


class SinusoidalMLP(nn.Module):
    """Maps scalar coordinates (axial depth z or flow time t) to a conditioning embedding."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        enc = _sinusoidal_encoding(coords, self.embed_dim)
        enc = enc.to(dtype=self.net[0].weight.dtype)
        return self.net(enc)


class DepthFiLM3D(nn.Module):
    """Depth-Position Feature-wise Linear Modulation (z-FiLM) conditioning features along Z."""

    def __init__(self, channels: int, z_embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(z_embed_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, z_emb: torch.Tensor | None) -> torch.Tensor:
        if z_emb is None:
            return h
        z_feat = h.shape[2]
        ze = z_emb
        if ze.shape[1] != z_feat:
            with torch.amp.autocast(device_type=_autocast_device_type(h), enabled=False):
                ze_t = ze.float().transpose(1, 2)
                ze_t = F.interpolate(ze_t, size=z_feat, mode="linear", align_corners=False)
                ze = ze_t.transpose(1, 2)
        ze = ze.to(dtype=self.proj.weight.dtype)
        gamma_beta = self.proj(ze)
        gamma_beta = gamma_beta.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
        scale, shift = gamma_beta.chunk(2, dim=1)
        return h * (1.0 + scale.to(h.dtype)) + shift.to(h.dtype)


class TimeFiLM3D(nn.Module):
    """Flow-time FiLM conditioning on t in [0, 1]."""

    def __init__(self, channels: int, time_embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(time_embed_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor | None) -> torch.Tensor:
        if t_emb is None:
            return h
        te = t_emb.to(dtype=self.proj.weight.dtype)
        scale, shift = self.proj(te).chunk(2, dim=1)
        scale = scale.view(h.shape[0], -1, 1, 1, 1).to(h.dtype)
        shift = shift.view(h.shape[0], -1, 1, 1, 1).to(h.dtype)
        return h * (1.0 + scale) + shift


class SpatialFoldXY3D(nn.Module):
    """Lateral 2x2 PixelUnshuffle spatial folding preserving all axial Z slices intact."""

    def __init__(self, factor: int = 2) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, z, h, w = x.shape
        r = self.factor
        x = x.view(b, c, z, h // r, r, w // r, r)
        x = x.permute(0, 1, 4, 6, 2, 3, 5).contiguous()
        return x.view(b, c * r * r, z, h // r, w // r)


class SpatialUnfoldXY3D(nn.Module):
    """Inverse lateral 2x2 PixelShuffle unfolding preserving all axial Z slices intact."""

    def __init__(self, factor: int = 2) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c_in, z, h, w = x.shape
        r = self.factor
        c = c_in // (r * r)
        x = x.view(b, c, r, r, z, h, w)
        x = x.permute(0, 1, 4, 5, 2, 6, 3).contiguous()
        return x.view(b, c, z, h * r, w * r)


class LayerNorm3d(nn.Module):
    """Voxel-wise Channel LayerNorm over dim=1 (C) preserving Z-depth intensity profiles."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_autocast_device_type(x), enabled=False):
            x_f = x.float()
            mean = x_f.mean(dim=1, keepdim=True)
            var = (x_f - mean).pow(2).mean(dim=1, keepdim=True)
            out = (x_f - mean) * torch.rsqrt(var + self.eps)
            out = out * self.weight.float() + self.bias.float()
        return out.to(x.dtype)


class MultiScaleAxialConv3D(nn.Module):
    """Dilated depthwise axial convolution spanning 9 Z-slices without axial downsampling."""

    def __init__(self, channels: int, dilation_z: int = 4) -> None:
        super().__init__()
        dz = max(1, int(dilation_z))
        self.norm = LayerNorm3d(channels)
        self.dw_axial = nn.Conv3d(
            channels,
            channels,
            kernel_size=(3, 1, 1),
            dilation=(dz, 1, 1),
            padding=(dz, 0, 0),
            groups=channels,
        )
        self.pw = nn.Conv3d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1, 1), 0.01))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw(self.dw_axial(self.norm(x)))
        return x + h * self.gamma.to(x.dtype)


class SimpleGate3D(nn.Module):
    """Channel-splitting multiplicative gate."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock3D(nn.Module):
    """3D Nonlinear-Activation-Free restoration block with optional z-FiLM and t-FiLM."""

    def __init__(
        self,
        channels: int,
        use_z_film: bool = True,
        z_embed_dim: int = 64,
        time_embed_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm3d(channels)
        self.z_film = DepthFiLM3D(channels, z_embed_dim) if use_z_film else None
        self.t_film = TimeFiLM3D(channels, time_embed_dim) if time_embed_dim is not None else None

        dw_channels = channels * 2
        self.conv1 = nn.Conv3d(channels, dw_channels, kernel_size=1)
        self.dwconv = nn.Conv3d(
            dw_channels, dw_channels, kernel_size=3, padding=1, groups=dw_channels
        )
        self.sg = SimpleGate3D()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, channels, kernel_size=1),
        )
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=1)

        self.norm2 = LayerNorm3d(channels)
        self.ffn1 = nn.Conv3d(channels, channels * 2, kernel_size=1)
        self.ffn2 = nn.Conv3d(channels, channels, kernel_size=1)

        self.beta = nn.Parameter(torch.full((1, channels, 1, 1, 1), 0.01))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1, 1), 0.01))

    def forward(
        self,
        x: torch.Tensor,
        z_emb: torch.Tensor | None = None,
        t_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        if self.z_film is not None:
            h = self.z_film(h, z_emb)
        if self.t_film is not None:
            h = self.t_film(h, t_emb)
        h = self.conv1(h)
        h = self.dwconv(h)
        h = self.sg(h)
        h = h * self.sca(h)
        h = self.conv2(h)
        y = x + h * self.beta.to(x.dtype)

        h2 = self.norm2(y)
        h2 = self.ffn1(h2)
        h2 = self.sg(h2)
        h2 = self.ffn2(h2)
        return y + h2 * self.gamma.to(y.dtype)


class AxialSelfAttention1D(nn.Module):
    """Full-depth 1D Axial Self-Attention across all Z slices using PyTorch 2.x SDPA.

    Chunks lateral columns ``(B * H * W)`` to remain safely below CUDA grid limits even
    at full ``64 x 512 x 512`` resolution.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        use_z_film: bool = True,
        z_embed_dim: int = 64,
        chunk_size: int = 4096,
    ) -> None:
        super().__init__()
        while num_heads > 1 and channels % num_heads != 0:
            num_heads -= 1
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.chunk_size = max(1, int(chunk_size))

        self.norm = LayerNorm3d(channels)
        self.z_film = DepthFiLM3D(channels, z_embed_dim) if use_z_film else None
        self.qkv = nn.Conv3d(channels, channels * 3, kernel_size=1, bias=False)
        self.axial_pos_conv = nn.Conv3d(
            channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=channels
        )
        self.proj = nn.Conv3d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1, 1), 0.1))

    def forward(self, x: torch.Tensor, z_emb: torch.Tensor | None = None) -> torch.Tensor:
        b, c, z, h, w = x.shape
        feat = self.norm(x)
        if self.z_film is not None:
            feat = self.z_film(feat, z_emb)

        q, k, v = self.qkv(feat).chunk(3, dim=1)
        v_pos = self.axial_pos_conv(v)

        n_cols = b * h * w
        q_seq = q.permute(0, 3, 4, 2, 1).reshape(n_cols, z, self.num_heads, self.head_dim).transpose(1, 2)
        k_seq = k.permute(0, 3, 4, 2, 1).reshape(n_cols, z, self.num_heads, self.head_dim).transpose(1, 2)
        v_seq = v.permute(0, 3, 4, 2, 1).reshape(n_cols, z, self.num_heads, self.head_dim).transpose(1, 2)

        if n_cols <= self.chunk_size:
            attn_out = F.scaled_dot_product_attention(q_seq, k_seq, v_seq)
        else:
            chunks = []
            for start in range(0, n_cols, self.chunk_size):
                end = min(start + self.chunk_size, n_cols)
                chunks.append(
                    F.scaled_dot_product_attention(
                        q_seq[start:end], k_seq[start:end], v_seq[start:end]
                    )
                )
            attn_out = torch.cat(chunks, dim=0)

        attn_out = (
            attn_out.transpose(1, 2)
            .reshape(b, h, w, z, c)
            .permute(0, 4, 3, 1, 2)
            .contiguous()
        )
        out = self.proj(attn_out + v_pos)
        return x + out * self.gamma.to(x.dtype)


class SpectralFNO3DBlock(nn.Module):
    """3D Fourier Neural Operator (FNO-3D) global spectral mixing block."""

    def __init__(
        self,
        channels: int,
        modes_z: int = 8,
        modes_xy: int = 8,
        use_z_film: bool = True,
        z_embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.modes_z = max(1, int(modes_z))
        self.modes_xy = max(1, int(modes_xy))

        self.norm = LayerNorm3d(channels)
        self.z_film = DepthFiLM3D(channels, z_embed_dim) if use_z_film else None

        scale = 1.0 / math.sqrt(channels)
        self.spec_weight = nn.Parameter(
            scale * torch.randn(4, channels, self.modes_z, self.modes_xy, self.modes_xy, 2)
        )
        self.mix_re = nn.Parameter(torch.eye(channels) * 0.5)
        self.mix_im = nn.Parameter(torch.zeros(channels, channels))

        self.spatial_bypass = nn.Conv3d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1, 1), 0.1))

    @staticmethod
    def _complex_channel_mix(
        z_re: torch.Tensor,
        z_im: torch.Tensor,
        w_re: torch.Tensor,
        w_im: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o_re = torch.einsum("bczyx,oc->bozyx", z_re, w_re) - torch.einsum(
            "bczyx,oc->bozyx", z_im, w_im
        )
        o_im = torch.einsum("bczyx,oc->bozyx", z_re, w_im) + torch.einsum(
            "bczyx,oc->bozyx", z_im, w_re
        )
        return o_re, o_im

    def _apply_octant(
        self,
        block: torch.Tensor,
        w_oct: torch.Tensor,
        w_re: torch.Tensor,
        w_im: torch.Tensor,
    ) -> torch.Tensor:
        b_re, b_im = block.real, block.imag
        k_re, k_im = w_oct[..., 0], w_oct[..., 1]
        m_re = b_re * k_re.unsqueeze(0) - b_im * k_im.unsqueeze(0)
        m_im = b_re * k_im.unsqueeze(0) + b_im * k_re.unsqueeze(0)
        o_re, o_im = self._complex_channel_mix(m_re, m_im, w_re, w_im)
        return torch.complex(o_re, o_im)

    def forward(self, x: torch.Tensor, z_emb: torch.Tensor | None = None) -> torch.Tensor:
        b, c, z, h, w = x.shape
        feat = self.norm(x)
        if self.z_film is not None:
            feat = self.z_film(feat, z_emb)

        bypass = self.spatial_bypass(feat)

        with torch.amp.autocast(device_type=_autocast_device_type(x), enabled=False):
            feat_f = feat.float()
            x_ft = torch.fft.rfftn(feat_f, dim=(-3, -2, -1), norm="ortho")
            out_ft = torch.zeros_like(x_ft)

            w_spec = self.spec_weight.float()
            w_re = self.mix_re.float()
            w_im = self.mix_im.float()

            mx = min(self.modes_xy, w // 2 + 1)
            mz = min(self.modes_z, max(1, z // 2))
            my = min(self.modes_xy, max(1, h // 2))

            out_ft[:, :, :mz, :my, :mx] = self._apply_octant(
                x_ft[:, :, :mz, :my, :mx], w_spec[0, :, :mz, :my, :mx], w_re, w_im
            )
            if z >= 2:
                out_ft[:, :, -mz:, :my, :mx] = self._apply_octant(
                    x_ft[:, :, -mz:, :my, :mx], w_spec[1, :, :mz, :my, :mx], w_re, w_im
                )
            if h >= 2:
                out_ft[:, :, :mz, -my:, :mx] = self._apply_octant(
                    x_ft[:, :, :mz, -my:, :mx], w_spec[2, :, :mz, :my, :mx], w_re, w_im
                )
            if z >= 2 and h >= 2:
                out_ft[:, :, -mz:, -my:, :mx] = self._apply_octant(
                    x_ft[:, :, -mz:, -my:, :mx], w_spec[3, :, :mz, :my, :mx], w_re, w_im
                )

            spec_out = torch.fft.irfftn(
                out_ft, s=(z, h, w), dim=(-3, -2, -1), norm="ortho"
            )

        out = spec_out.to(x.dtype) + bypass
        return x + out * self.gamma.to(x.dtype)


class Downsample3D(nn.Module):
    """Strided 3D convolution downsampler (lateral-only by default, or isotropic)."""

    def __init__(self, in_ch: int, out_ch: int, downsample_z: bool = False) -> None:
        super().__init__()
        stride = (2, 2, 2) if downsample_z else (1, 2, 2)
        kernel = (3, 3, 3) if downsample_z else (1, 3, 3)
        pad = (1, 1, 1) if downsample_z else (0, 1, 1)
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample3D(nn.Module):
    """Nearest-neighbor upsample followed by 3D convolution."""

    def __init__(self, in_ch: int, out_ch: int, upsample_z: bool = False) -> None:
        super().__init__()
        self.scale_factor = (2.0, 2.0, 2.0) if upsample_z else (1.0, 2.0, 2.0)
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
        h = F.interpolate(x, size=target_size, mode="nearest")
        return self.conv(h)


class FoundationPriorFusionHead3D(nn.Module):
    """Depth-aware 3D convex gating and residual fusion head for external 2D/2.5D foundation priors."""

    def __init__(
        self,
        channels: int,
        hidden_channels: int = 24,
        use_z_film: bool = True,
        z_embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.in_conv = nn.Conv3d(channels * 3, hidden_channels, kernel_size=3, padding=1)
        self.block = NAFBlock3D(hidden_channels, use_z_film=use_z_film, z_embed_dim=z_embed_dim)
        self.gate_head = nn.Conv3d(hidden_channels, channels, kernel_size=1)
        self.delta_head = nn.Conv3d(hidden_channels, channels, kernel_size=1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(
        self,
        x0_base: torch.Tensor,
        external_prior: torch.Tensor,
        z_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prior = external_prior.to(device=x0_base.device, dtype=x0_base.dtype)
        feat = self.in_conv(torch.cat([x0_base, prior, prior - x0_base], dim=1))
        feat = self.block(feat, z_emb=z_emb)
        alpha = torch.sigmoid(self.gate_head(feat))
        delta = self.delta_head(feat)
        return (1.0 - alpha) * x0_base + alpha * prior + delta


# ---------------------------------------------------------------------------
# Residual Conditional Flow Matching Velocity Network
# ---------------------------------------------------------------------------

class ResidualVelocityNet3D(nn.Module):
    """Compact depth- and time-conditioned 3D U-Net predicting straight-path residual flow."""

    def __init__(self, cfg: AxialFlow3DConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.spatial_fold = cfg.spatial_fold
        self.grad_checkpointing = cfg.grad_checkpointing

        in_ch = cfg.out_channels + cfg.in_channels + cfg.out_channels  # [r_t, y, x0_hat]
        out_ch = cfg.out_channels
        if self.spatial_fold:
            self.fold = SpatialFoldXY3D(2)
            self.unfold = SpatialUnfoldXY3D(2)
            stem_in = in_ch * 4
            head_out = out_ch * 4
        else:
            self.fold = None
            self.unfold = None
            stem_in = in_ch
            head_out = out_ch

        self.time_mlp = SinusoidalMLP(cfg.time_embed_dim)
        self.z_mlp = SinusoidalMLP(cfg.z_embed_dim) if cfg.use_z_film else None

        chs = [cfg.flow_channels * m for m in cfg.flow_channel_mults]
        n_levels = len(chs)
        self.stem = nn.Conv3d(stem_in, chs[0], kernel_size=3, padding=1)

        self.enc_stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for lvl, c in enumerate(chs):
            blocks = nn.ModuleList(
                [
                    NAFBlock3D(
                        c,
                        use_z_film=cfg.use_z_film,
                        z_embed_dim=cfg.z_embed_dim,
                        time_embed_dim=cfg.time_embed_dim,
                    )
                    for _ in range(cfg.flow_blocks_per_level)
                ]
            )
            self.enc_stages.append(blocks)
            if lvl < n_levels - 1:
                self.downs.append(Downsample3D(c, chs[lvl + 1], downsample_z=False))

        mid_c = chs[-1]
        self.mid_block = NAFBlock3D(
            mid_c,
            use_z_film=cfg.use_z_film,
            z_embed_dim=cfg.z_embed_dim,
            time_embed_dim=cfg.time_embed_dim,
        )
        self.mid_axial = (
            AxialSelfAttention1D(
                mid_c,
                num_heads=cfg.axial_attn_heads,
                use_z_film=cfg.use_z_film,
                z_embed_dim=cfg.z_embed_dim,
                chunk_size=cfg.axial_attn_chunk_size,
            )
            if cfg.use_axial_attn
            else None
        )

        self.ups = nn.ModuleList()
        self.fuse_convs = nn.ModuleList()
        self.dec_stages = nn.ModuleList()
        for lvl in range(n_levels - 2, -1, -1):
            self.ups.append(Upsample3D(chs[lvl + 1], chs[lvl], upsample_z=False))
            self.fuse_convs.append(nn.Conv3d(chs[lvl] * 2, chs[lvl], kernel_size=1))
            blocks = nn.ModuleList(
                [
                    NAFBlock3D(
                        chs[lvl],
                        use_z_film=cfg.use_z_film,
                        z_embed_dim=cfg.z_embed_dim,
                        time_embed_dim=cfg.time_embed_dim,
                    )
                    for _ in range(cfg.flow_blocks_per_level)
                ]
            )
            self.dec_stages.append(blocks)

        self.out_norm = LayerNorm3d(chs[0])
        self.head = nn.Conv3d(chs[0], head_out, kernel_size=3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _run_block(
        self,
        block: NAFBlock3D,
        h: torch.Tensor,
        z_emb: torch.Tensor | None,
        t_emb: torch.Tensor,
        use_ckpt: bool,
    ) -> torch.Tensor:
        if use_ckpt and self.training and h.requires_grad:
            return grad_checkpoint(block, h, z_emb, t_emb, use_reentrant=False)
        return block(h, z_emb=z_emb, t_emb=t_emb)

    def forward(
        self,
        r_t: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        x0_hat: torch.Tensor,
        z_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, _, z, h, w = r_t.shape
        n_downs = len(self.downs)
        div_xy = (2 if self.spatial_fold else 1) * (2 ** n_downs)
        pad_h = (div_xy - h % div_xy) % div_xy
        pad_w = (div_xy - w % div_xy) % div_xy

        inp = torch.cat([r_t, y, x0_hat], dim=1)
        if pad_h > 0 or pad_w > 0:
            pad_mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
            inp = F.pad(inp, (0, pad_w, 0, pad_h, 0, 0), mode=pad_mode)

        if self.fold is not None:
            inp = self.fold(inp)

        t_emb = self.time_mlp(t)
        z_emb = None
        if self.z_mlp is not None:
            zc = _canonicalize_z_coords(z_coords, b, z, r_t.device)
            z_emb = self.z_mlp(zc)

        feat = self.stem(inp)
        skips: list[torch.Tensor] = []
        for lvl, blocks in enumerate(self.enc_stages):
            use_ckpt = self.grad_checkpointing and (lvl == 0)
            for blk in blocks:
                feat = self._run_block(blk, feat, z_emb, t_emb, use_ckpt=use_ckpt)
            if lvl < n_downs:
                skips.append(feat)
                feat = self.downs[lvl](feat)

        feat = self.mid_block(feat, z_emb=z_emb, t_emb=t_emb)
        if self.mid_axial is not None:
            feat = self.mid_axial(feat, z_emb=z_emb)

        for dec_idx, (up, fuse, blocks) in enumerate(
            zip(self.ups, self.fuse_convs, self.dec_stages)
        ):
            skip = skips.pop()
            feat = up(feat, target_size=skip.shape[-3:])
            feat = fuse(torch.cat([feat, skip], dim=1))
            use_ckpt = self.grad_checkpointing and (dec_idx == len(self.dec_stages) - 1)
            for blk in blocks:
                feat = self._run_block(blk, feat, z_emb, t_emb, use_ckpt=use_ckpt)

        out = self.head(F.silu(self.out_norm(feat)))
        if self.unfold is not None:
            out = self.unfold(out)
        if pad_h > 0 or pad_w > 0:
            out = out[..., :z, :h, :w]
        return out


# ---------------------------------------------------------------------------
# Main AxialFlow-3D Model
# ---------------------------------------------------------------------------

class AxialFlow3D(nn.Module):
    """Depth-Aware Full-Axial 3D Physics-Guided Residual Flow Matching Network."""

    def __init__(self, cfg: AxialFlow3DConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else AxialFlow3DConfig()
        c = self.cfg

        self.spatial_fold = c.spatial_fold
        self.grad_checkpointing = c.grad_checkpointing
        self.axial_downsample_stages = c.axial_downsample_stages

        if self.spatial_fold:
            self.fold = SpatialFoldXY3D(2)
            self.unfold = SpatialUnfoldXY3D(2)
            stem_in = c.in_channels * 4
            head_out = c.out_channels * 4
        else:
            self.fold = None
            self.unfold = None
            stem_in = c.in_channels
            head_out = c.out_channels

        self.z_mlp = SinusoidalMLP(c.z_embed_dim) if c.use_z_film else None

        chs = [c.base_channels * m for m in c.channel_mults]
        n_levels = len(chs)
        self.stem = nn.Conv3d(stem_in, chs[0], kernel_size=3, padding=1)

        # Encoder stages
        self.enc_stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for lvl, ch in enumerate(chs):
            blocks = nn.ModuleList(
                [
                    NAFBlock3D(
                        ch,
                        use_z_film=c.use_z_film,
                        z_embed_dim=c.z_embed_dim,
                    )
                    for _ in range(c.encoder_blocks[lvl])
                ]
            )
            self.enc_stages.append(blocks)
            if lvl < n_levels - 1:
                self.downs.append(
                    Downsample3D(
                        ch,
                        chs[lvl + 1],
                        downsample_z=c.axial_downsample_stages[lvl],
                    )
                )

        # Bottleneck: 3D NAF + Multi-Scale Axial Conv + Full-Z 1D Axial Attention + 3D Spectral FNO
        mid_c = chs[-1]
        self.bottleneck_naf = nn.ModuleList(
            [
                NAFBlock3D(mid_c, use_z_film=c.use_z_film, z_embed_dim=c.z_embed_dim)
                for _ in range(c.bottleneck_blocks)
            ]
        )
        self.bottleneck_axial_ms = (
            MultiScaleAxialConv3D(mid_c, dilation_z=4) if c.use_axial_ms_conv else None
        )
        self.bottleneck_axial = (
            AxialSelfAttention1D(
                mid_c,
                num_heads=c.axial_attn_heads,
                use_z_film=c.use_z_film,
                z_embed_dim=c.z_embed_dim,
                chunk_size=c.axial_attn_chunk_size,
            )
            if c.use_axial_attn
            else None
        )
        self.bottleneck_fno = (
            SpectralFNO3DBlock(
                mid_c,
                modes_z=c.fno_modes_z,
                modes_xy=c.fno_modes_xy,
                use_z_film=c.use_z_film,
                z_embed_dim=c.z_embed_dim,
            )
            if c.use_fno_3d
            else None
        )

        # Decoder stages
        self.ups = nn.ModuleList()
        self.fuse_convs = nn.ModuleList()
        self.dec_stages = nn.ModuleList()
        for dec_idx, lvl in enumerate(range(n_levels - 2, -1, -1)):
            self.ups.append(
                Upsample3D(
                    chs[lvl + 1],
                    chs[lvl],
                    upsample_z=c.axial_downsample_stages[lvl],
                )
            )
            self.fuse_convs.append(nn.Conv3d(chs[lvl] * 2, chs[lvl], kernel_size=1))
            blocks = nn.ModuleList(
                [
                    NAFBlock3D(
                        chs[lvl],
                        use_z_film=c.use_z_film,
                        z_embed_dim=c.z_embed_dim,
                    )
                    for _ in range(c.decoder_blocks[dec_idx])
                ]
            )
            self.dec_stages.append(blocks)

        self.out_norm = LayerNorm3d(chs[0])
        self.head = nn.Conv3d(chs[0], head_out, kernel_size=3, padding=1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)

        # Learnable global input skip affine parameters for cross-dose gain/offset adaptation
        self.input_skip_scale = nn.Parameter(torch.full((1, c.out_channels, 1, 1, 1), 0.5))
        self.input_skip_bias = nn.Parameter(torch.zeros((1, c.out_channels, 1, 1, 1)))

        # Optional depth-aware 2D/2.5D foundation-prior fusion head
        self.prior_fusion = (
            FoundationPriorFusionHead3D(
                channels=c.out_channels,
                hidden_channels=max(16, c.base_channels // 2),
                use_z_film=c.use_z_film,
                z_embed_dim=c.z_embed_dim,
            )
            if c.foundation_prior_fusion
            else None
        )

        # Stage-2: 3D Residual Conditional Flow Matching velocity network
        self.velocity_net = ResidualVelocityNet3D(c) if c.use_residual_flow else None

        # Adaptive residual scale EMA buffers
        self.register_buffer(
            "residual_std_ema",
            torch.tensor(float(c.residual_scale), dtype=torch.float32),
        )
        self.register_buffer(
            "residual_ema_initialized",
            torch.tensor(0, dtype=torch.long),
        )

    def _effective_residual_scale(self) -> float:
        return float(self.residual_std_ema.detach().clamp(1e-3, 0.25).item())

    def _calibrate_input(self, y: torch.Tensor) -> torch.Tensor:
        """Apply learnable global affine gain and offset calibration before stem and velocity net."""
        if y.shape[1] == self.cfg.out_channels:
            return self.input_skip_scale.to(y.dtype) * y + self.input_skip_bias.to(y.dtype)
        return y

    def _compute_foreground_gate(
        self,
        x0_hat: torch.Tensor,
        pg_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Smooth foreground Poisson gate suppressing dark-background residual noise."""
        c = self.cfg
        with torch.amp.autocast(device_type=_autocast_device_type(x0_hat), enabled=False):
            x0_f = x0_hat.detach().float()
            b_sz = x0_f.shape[0]
            q_los, q_his = [], []
            for i in range(b_sz):
                flat = x0_f[i].reshape(-1)
                n = flat.numel()
                if n > 200_000:
                    flat = flat[:: max(n // 200_000, 1)]
                flat_cpu = flat.detach().cpu() if flat.device.type == "mps" else flat
                lo = torch.quantile(flat_cpu, 0.15).to(x0_f.device)
                hi = torch.quantile(flat_cpu, 0.995).to(x0_f.device)
                if hi <= lo + 1e-6:
                    lo = flat.min()
                    hi = flat.max()
                q_los.append(lo)
                q_his.append(hi)
            q_lo = torch.stack(q_los).view(b_sz, 1, 1, 1, 1)
            q_hi = torch.stack(q_his).view(b_sz, 1, 1, 1, 1)
            denom = (q_hi - q_lo).clamp_min(1e-6)
            x0_norm = torch.clamp((x0_f - q_lo) / denom, 0.0, 1.5)
            raw_sig = torch.sigmoid(
                float(c.flow_fg_sharpness) * (x0_norm - float(c.flow_fg_threshold))
            )
            sig_zero = torch.sigmoid(
                torch.tensor(
                    -float(c.flow_fg_sharpness) * float(c.flow_fg_threshold),
                    device=x0_f.device,
                )
            )
            gate = torch.clamp((raw_sig - sig_zero) / (1.0 - sig_zero + 1e-6), 0.0, 1.0)
            if pg_sigma is not None:
                sig_mag = torch.clamp(x0_f - q_lo, min=0.0)
                snr_w = sig_mag / (sig_mag + pg_sigma.detach().float() + 1e-6)
                gate = gate * (0.4 + 0.6 * snr_w)
        return gate.to(x0_hat.dtype)

    def freeze_backbone_for_flow_polish(self) -> None:
        """Freeze deterministic anchor backbone so Stage-2 flow trains on stationary residuals."""
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith("velocity_net.")

    def unfreeze_all(self) -> None:
        """Re-enable gradients for all model parameters."""
        for param in self.parameters():
            param.requires_grad = True

    @torch.no_grad()
    def lock_residual_scale_ema(self, residual_std: float) -> float:
        """Lock stationary residual_std_ema buffer after Stage-1 backbone convergence."""
        clamped = float(min(max(float(residual_std), 1e-3), 0.25))
        self.residual_std_ema.fill_(clamped)
        self.residual_ema_initialized.fill_(1)
        return clamped

    def set_grad_checkpointing(self, enabled: bool) -> None:
        """Dynamically toggle activation checkpointing on shallow 3D stages."""
        self.grad_checkpointing = bool(enabled)
        self.cfg.grad_checkpointing = bool(enabled)
        if self.velocity_net is not None:
            self.velocity_net.grad_checkpointing = bool(enabled)

    def _run_naf(
        self, block: NAFBlock3D, h: torch.Tensor, z_emb: torch.Tensor | None, use_ckpt: bool
    ) -> torch.Tensor:
        if use_ckpt and self.training and h.requires_grad:
            return grad_checkpoint(block, h, z_emb, None, use_reentrant=False)
        return block(h, z_emb=z_emb)

    def forward_deterministic(
        self,
        y: torch.Tensor,
        z_coords: torch.Tensor | None = None,
        external_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Deterministic depth-aware full-axial 3D physics backbone producing anchor ``x0_hat``."""
        b, _, z, h, w = y.shape
        n_downs = len(self.downs)
        div_xy = (2 if self.spatial_fold else 1) * (2 ** n_downs)
        div_z = 2 ** sum(1 for flag in self.axial_downsample_stages if flag)

        pad_z = (div_z - z % div_z) % div_z
        pad_h = (div_xy - h % div_xy) % div_xy
        pad_w = (div_xy - w % div_xy) % div_xy

        y_cal = self._calibrate_input(y)
        x_in = y_cal
        if pad_z > 0 or pad_h > 0 or pad_w > 0:
            can_reflect = pad_z < z and pad_h < h and pad_w < w
            pad_mode = "reflect" if can_reflect else "replicate"
            x_in = F.pad(x_in, (0, pad_w, 0, pad_h, 0, pad_z), mode=pad_mode)

        z_padded = x_in.shape[2]
        z_emb = None
        if self.z_mlp is not None:
            zc = _canonicalize_z_coords(z_coords, b, z, y.device)
            if pad_z > 0:
                zc = F.pad(zc.unsqueeze(1), (0, pad_z), mode="replicate").squeeze(1)
            z_emb = self.z_mlp(zc)

        if self.fold is not None:
            x_in = self.fold(x_in)

        feat = self.stem(x_in)
        skips: list[torch.Tensor] = []
        for lvl, blocks in enumerate(self.enc_stages):
            use_ckpt = self.grad_checkpointing and (lvl == 0)
            for blk in blocks:
                feat = self._run_naf(blk, feat, z_emb, use_ckpt=use_ckpt)
            if lvl < n_downs:
                skips.append(feat)
                feat = self.downs[lvl](feat)

        for idx, blk in enumerate(self.bottleneck_naf):
            feat = blk(feat, z_emb=z_emb)
            if idx == 0:
                if self.bottleneck_axial_ms is not None:
                    feat = self.bottleneck_axial_ms(feat)
                if self.bottleneck_axial is not None:
                    feat = self.bottleneck_axial(feat, z_emb=z_emb)
                if self.bottleneck_fno is not None:
                    feat = self.bottleneck_fno(feat, z_emb=z_emb)

        for dec_idx, (up, fuse, blocks) in enumerate(
            zip(self.ups, self.fuse_convs, self.dec_stages)
        ):
            skip = skips.pop()
            feat = up(feat, target_size=skip.shape[-3:])
            feat = fuse(torch.cat([feat, skip], dim=1))
            use_ckpt = self.grad_checkpointing and (dec_idx == len(self.dec_stages) - 1)
            for blk in blocks:
                feat = self._run_naf(blk, feat, z_emb, use_ckpt=use_ckpt)

        delta = self.head(F.silu(self.out_norm(feat)))
        if self.unfold is not None:
            delta = self.unfold(delta)
        if pad_z > 0 or pad_h > 0 or pad_w > 0:
            delta = delta[..., :z, :h, :w]

        x0_hat = y_cal + delta if y.shape[1] == delta.shape[1] else delta

        if external_prior is not None and self.prior_fusion is not None:
            z_emb_orig = z_emb[:, :z, :] if (z_emb is not None and z_padded != z) else z_emb
            x0_hat = self.prior_fusion(x0_hat, external_prior, z_emb=z_emb_orig)

        return x0_hat

    def forward(
        self,
        y: torch.Tensor,
        z_coords: torch.Tensor | None = None,
        external_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Default ``nn.Module`` forward returns the deterministic backbone restoration ``x0_hat``."""
        return self.forward_deterministic(y, z_coords=z_coords, external_prior=external_prior)

    @staticmethod
    def _normalize_depth_weights(
        depth_weights: torch.Tensor | None,
        ref: torch.Tensor,
    ) -> torch.Tensor | None:
        if depth_weights is None:
            return None
        dw = depth_weights.to(device=ref.device, dtype=torch.float32)
        if dw.ndim == 1:
            dw = dw.view(1, 1, -1, 1, 1)
        elif dw.ndim == 2:
            dw = dw.view(dw.shape[0], 1, dw.shape[1], 1, 1)
        dw = torch.clamp(dw, min=1e-4)
        return dw / dw.mean().clamp_min(1e-6)

    def _charbonnier(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        depth_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        diff = pred.float() - target.float()
        loss_map = torch.sqrt(diff * diff + self.cfg.charbonnier_eps ** 2)
        if depth_w is not None:
            loss_map = loss_map * depth_w
        return loss_map.mean()

    @staticmethod
    def _gradient_3d_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        depth_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        loss = torch.zeros((), device=pred.device, dtype=torch.float32)
        count = 0
        if p.shape[-3] > 1:
            dz = torch.abs((p[..., 1:, :, :] - p[..., :-1, :, :]) - (t[..., 1:, :, :] - t[..., :-1, :, :]))
            if depth_w is not None:
                dz = dz * depth_w[..., 1:, :, :]
            loss = loss + 1.5 * dz.mean()
            count += 1
        if p.shape[-2] > 1:
            dy = torch.abs((p[..., :, 1:, :] - p[..., :, :-1, :]) - (t[..., :, 1:, :] - t[..., :, :-1, :]))
            if depth_w is not None:
                dy = dy * depth_w
            loss = loss + dy.mean()
            count += 1
        if p.shape[-1] > 1:
            dx = torch.abs((p[..., :, :, 1:] - p[..., :, :, :-1]) - (t[..., :, :, 1:] - t[..., :, :, :-1]))
            if depth_w is not None:
                dx = dx * depth_w
            loss = loss + dx.mean()
            count += 1
        return loss / max(count, 1)

    @staticmethod
    def _spectral_3d_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_autocast_device_type(pred), enabled=False):
            p_ft = torch.fft.rfftn(pred.float(), dim=(-3, -2, -1), norm="ortho")
            t_ft = torch.fft.rfftn(target.float(), dim=(-3, -2, -1), norm="ortho")
            p_mag = torch.log1p(torch.sqrt(p_ft.real ** 2 + p_ft.imag ** 2 + 1e-8))
            t_mag = torch.log1p(torch.sqrt(t_ft.real ** 2 + t_ft.imag ** 2 + 1e-8))
            return F.l1_loss(p_mag, t_mag)

    def _compute_flow_branch_loss(
        self,
        y: torch.Tensor,
        x_gt: torch.Tensor,
        x0_det: torch.Tensor,
        z_coords: torch.Tensor | None = None,
        dw: torch.Tensor | None = None,
        update_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute stationary endpoint (or velocity) residual flow matching loss."""
        c = self.cfg
        assert self.velocity_net is not None
        b = x_gt.shape[0]
        r_raw = (x_gt - x0_det).clamp(-c.residual_clip, c.residual_clip)
        if self.training and update_ema:
            with torch.no_grad():
                cur_std = r_raw.float().std(unbiased=False).clamp(1e-3, 0.25)
                if int(self.residual_ema_initialized.item()) == 0:
                    self.residual_std_ema.copy_(cur_std)
                    self.residual_ema_initialized.fill_(1)
                else:
                    self.residual_std_ema.mul_(0.95).add_(0.05 * cur_std)

        scale = self._effective_residual_scale()
        r_norm_clip = c.residual_clip / scale
        r_norm = (r_raw / scale).clamp(-r_norm_clip, r_norm_clip)
        gate = self._compute_foreground_gate(x0_det)

        eps = float(c.flow_prior_std) * torch.randn_like(r_norm)
        t = torch.rand((b,), device=y.device, dtype=torch.float32)
        t_view = t.view(b, 1, 1, 1, 1).to(r_norm.dtype)
        coeff = 1.0 - (1.0 - c.sigma_min) * t_view
        r_t = coeff * eps + t_view * r_norm

        y_cal_in = self._calibrate_input(y).detach()
        net_out = self.velocity_net(r_t, t, y_cal_in, x0_det, z_coords=z_coords)

        if c.flow_prediction_type == "r1":
            r1_hat = net_out.clamp(-r_norm_clip, r_norm_clip)
            fg_w = 0.20 + 0.80 * gate.float()
            diff_sq = ((r1_hat.float() - r_norm.float()) ** 2) * fg_w
            if dw is not None:
                diff_sq = diff_sq * dw
            loss_r1 = diff_sq.mean()

            x1_hat = x0_det + (scale * (gate * r1_hat)).to(x0_det.dtype)
            loss_img_charb = self._charbonnier(x1_hat, x_gt, depth_w=dw)
            loss_img_grad = self._gradient_3d_loss(x1_hat, x_gt, depth_w=dw)
            loss_img_fft = self._spectral_3d_loss(x1_hat, x_gt)
            inv_scale = min(1.0 / max(scale, 5e-3), 40.0)
            loss_flow = (
                0.4 * loss_r1
                + inv_scale * (loss_img_charb + 0.25 * loss_img_grad)
                + 0.10 * loss_img_fft
            )
            return loss_flow, x1_hat.detach()

        v_target = r_norm - (1.0 - c.sigma_min) * eps
        diff_sq = (net_out.float() - v_target.float()) ** 2
        if dw is not None:
            diff_sq = diff_sq * dw
        return diff_sq.mean(), x0_det

    def compute_flow_polish_loss(
        self,
        y: torch.Tensor,
        x_gt: torch.Tensor,
        psf: torch.Tensor | None = None,
        z_coords: torch.Tensor | None = None,
        external_prior: torch.Tensor | None = None,
        depth_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Stage-2 stationary flow refinement loss with frozen deterministic backbone ``x0_hat``."""
        if not self.cfg.use_residual_flow or self.velocity_net is None:
            raise RuntimeError("Cannot run Stage-2 flow polish when use_residual_flow=False.")
        dw = self._normalize_depth_weights(depth_weights, x_gt)
        with torch.no_grad():
            x0_det = self.forward_deterministic(y, z_coords=z_coords, external_prior=external_prior)
        loss_flow, x1_hat = self._compute_flow_branch_loss(
            y, x_gt, x0_det, z_coords=z_coords, dw=dw, update_ema=False
        )
        zero = torch.zeros((), device=y.device, dtype=torch.float32)
        return {
            "loss": loss_flow,
            "loss_det": zero,
            "loss_grad": zero,
            "loss_fft": zero,
            "loss_otf": zero,
            "loss_flow": loss_flow.detach(),
            "x0_hat": x0_det.detach(),
            "x1_hat": x1_hat,
        }

    def compute_training_loss(
        self,
        y: torch.Tensor,
        x_gt: torch.Tensor,
        psf: torch.Tensor | None = None,
        z_coords: torch.Tensor | None = None,
        external_prior: torch.Tensor | None = None,
        depth_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute joint deterministic physics-anchor and residual flow matching loss."""
        c = self.cfg
        dw = self._normalize_depth_weights(depth_weights, x_gt)

        x0_hat = self.forward_deterministic(y, z_coords=z_coords, external_prior=external_prior)
        loss_det_charb = self._charbonnier(x0_hat, x_gt, depth_w=dw)
        loss_det_corr = 1.0 - _pearson_3d_batch(x0_hat, x_gt).mean()
        loss_det = loss_det_charb + 0.015 * loss_det_corr
        loss_grad = (
            self._gradient_3d_loss(x0_hat, x_gt, depth_w=dw)
            if c.loss_grad_weight > 0.0
            else torch.zeros((), device=y.device, dtype=torch.float32)
        )
        loss_fft = (
            self._spectral_3d_loss(x0_hat, x_gt)
            if c.loss_fft_weight > 0.0
            else torch.zeros((), device=y.device, dtype=torch.float32)
        )

        if psf is not None and c.loss_otf_weight > 0.0:
            reproj_x0 = fft_convolve_3d(x0_hat, psf, boundary="reflect")
            reproj_gt = fft_convolve_3d(x_gt, psf, boundary="reflect")
            loss_otf = self._charbonnier(reproj_x0, reproj_gt, depth_w=dw)
        else:
            loss_otf = torch.zeros((), device=y.device, dtype=torch.float32)

        if c.use_residual_flow and self.velocity_net is not None and c.loss_flow_weight > 0.0:
            loss_flow, _ = self._compute_flow_branch_loss(
                y, x_gt, x0_hat.detach(), z_coords=z_coords, dw=dw, update_ema=True
            )
        else:
            loss_flow = torch.zeros((), device=y.device, dtype=torch.float32)

        total_loss = (
            c.loss_det_weight * loss_det
            + c.loss_grad_weight * loss_grad
            + c.loss_fft_weight * loss_fft
            + c.loss_otf_weight * loss_otf
            + c.loss_flow_weight * loss_flow
        )

        return {
            "loss": total_loss,
            "loss_det": loss_det.detach(),
            "loss_grad": loss_grad.detach(),
            "loss_fft": loss_fft.detach(),
            "loss_otf": loss_otf.detach(),
            "loss_flow": loss_flow.detach(),
            "x0_hat": x0_hat.detach(),
        }

    def _build_depth_alpha(
        self,
        z_coords: torch.Tensor | None,
        batch_size: int,
        z_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        zc = _canonicalize_z_coords(z_coords, batch_size, z_len, device)
        alpha = self.cfg.pg_alpha_top + (self.cfg.pg_alpha_bottom - self.cfg.pg_alpha_top) * zc
        return alpha.clamp_min(1e-3).view(batch_size, 1, z_len, 1, 1)

    @torch.no_grad()
    def sample(
        self,
        y: torch.Tensor,
        psf: torch.Tensor | None = None,
        num_steps: int | None = None,
        num_trajectories: int | None = None,
        otf_lam: float | None = None,
        poisson_gate: bool | None = None,
        z_coords: torch.Tensor | None = None,
        external_prior: torch.Tensor | None = None,
        uq_weights: tuple[float, float, float] | None = None,
        traj_batch_size: int = 4,
        generator: torch.Generator | None = None,
        flow_alpha: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Run K-trajectory straight-path ODE integration with per-step 3D OTF projection
        and physics-calibrated 3D voxel uncertainty quantification.

        Chunked over ``traj_batch_size`` with online moment accumulation so full-FOV
        volumes fit comfortably within single-GPU consumer VRAM budgets.
        """
        c = self.cfg
        n_steps = c.default_num_steps if num_steps is None else int(num_steps)
        k_total = c.default_num_trajectories if num_trajectories is None else int(num_trajectories)
        lam = c.default_otf_lam if otf_lam is None else float(otf_lam)
        use_pg_gate = c.default_poisson_gate if poisson_gate is None else bool(poisson_gate)
        w1, w2, w3 = c.default_uq_weights if uq_weights is None else uq_weights
        k_chunk_max = max(1, int(traj_batch_size))

        b, ch, z, h, w = y.shape
        x0_hat = self.forward_deterministic(y, z_coords=z_coords, external_prior=external_prior)
        y_cal_in = self._calibrate_input(y)
        alpha_z = self._build_depth_alpha(z_coords, b, z, y.device)

        with torch.amp.autocast(device_type=_autocast_device_type(y), enabled=False):
            ref_otf = (
                fft_convolve_3d(x0_hat.float(), psf, boundary="reflect")
                if psf is not None
                else x0_hat.float()
            )
            y_cal_f, corr_otf, a_scale = _affine_align_y_to_ref(y.float(), ref_otf)
            pg_sigma_y = estimate_poisson_gaussian_sigma(
                y.float(),
                alpha_z=alpha_z,
                photon_scale=c.pg_photon_scale,
                read_sigma=c.pg_read_sigma,
            )
            pg_sigma_f = (a_scale.clamp_min(1e-3) * pg_sigma_y).clamp_min(1e-6)
        y_cal = y_cal_f.to(y.dtype)
        pg_sigma = pg_sigma_f.to(y.dtype)
        alpha_otf = alpha_z * corr_otf

        gate = self._compute_foreground_gate(x0_hat, pg_sigma=pg_sigma_f) if use_pg_gate else None

        if (not c.use_residual_flow) or self.velocity_net is None or n_steps <= 0 or k_total <= 0:
            x_hat = x0_hat
            if c.use_otf_projection and psf is not None and lam > 0.0:
                x_hat = proximal_otf_step_3d(x_hat, y_cal, psf, lam=lam, depth_weight=alpha_otf)
            traj_var = torch.zeros_like(x_hat, dtype=torch.float32)
        else:
            zc_canon = _canonicalize_z_coords(z_coords, b, z, y.device) if z_coords is not None else None
            sum_x = torch.zeros((b, ch, z, h, w), device=y.device, dtype=torch.float32)
            sum_x2 = torch.zeros((b, ch, z, h, w), device=y.device, dtype=torch.float32)

            scale = self._effective_residual_scale()
            r_norm_clip = c.residual_clip / scale
            prior_std = float(c.flow_prior_std)
            alpha_flow = float(flow_alpha)

            remaining = k_total
            while remaining > 0:
                k_cur = min(remaining, k_chunk_max)
                remaining -= k_cur

                y_cal_in_rep = y_cal_in.repeat(k_cur, 1, 1, 1, 1)
                y_cal_rep = y_cal.repeat(k_cur, 1, 1, 1, 1)
                x0_rep = x0_hat.repeat(k_cur, 1, 1, 1, 1)
                alpha_rep = alpha_otf.repeat(k_cur, 1, 1, 1, 1)
                gate_rep = gate.repeat(k_cur, 1, 1, 1, 1) if gate is not None else None
                z_rep = zc_canon.repeat(k_cur, 1) if zc_canon is not None else None

                r_norm = prior_std * _randn_with_generator(
                    (k_cur * b, ch, z, h, w),
                    device=y.device,
                    dtype=y.dtype,
                    generator=generator,
                )

                dt = 1.0 / n_steps
                for step in range(n_steps):
                    t_val = step / n_steps
                    one_minus_t = max(1.0 - t_val, dt)
                    alpha_step = min(1.0, dt / one_minus_t)
                    t_vec = torch.full((k_cur * b,), t_val, device=y.device, dtype=torch.float32)
                    net_out = self.velocity_net(r_norm, t_vec, y_cal_in_rep, x0_rep, z_coords=z_rep)

                    if c.flow_prediction_type == "r1":
                        r1_est = net_out.clamp(-r_norm_clip, r_norm_clip)
                    else:
                        r1_est = (r_norm + one_minus_t * net_out).clamp(-r_norm_clip, r_norm_clip)

                    if c.use_otf_projection and psf is not None and lam > 0.0:
                        r1_img = scale * (gate_rep * r1_est if gate_rep is not None else r1_est)
                        x1_est = x0_rep + r1_img
                        x1_proj = proximal_otf_step_3d(
                            x1_est, y_cal_rep, psf, lam=lam, depth_weight=alpha_rep
                        )
                        r1_target = (
                            (x1_proj - x0_rep).clamp(-c.residual_clip, c.residual_clip) / scale
                        ).clamp(-r_norm_clip, r_norm_clip)
                    else:
                        r1_target = r1_est

                    r_norm = (1.0 - alpha_step) * r_norm + alpha_step * r1_target

                r_final = alpha_flow * scale * (gate_rep * r_norm if gate_rep is not None else r_norm)
                x_chunk = (x0_rep + r_final).view(k_cur, b, ch, z, h, w).float()
                sum_x = sum_x + x_chunk.sum(dim=0)
                sum_x2 = sum_x2 + (x_chunk * x_chunk).sum(dim=0)

            mean_x = sum_x / float(k_total)
            traj_var = torch.clamp(sum_x2 / float(k_total) - mean_x * mean_x, min=0.0)
            x_hat = mean_x.to(y.dtype)

        with torch.amp.autocast(device_type=_autocast_device_type(y), enabled=False):
            if psf is not None:
                reproj = fft_convolve_3d(x_hat.float(), psf, boundary="reflect")
                otf_residual = torch.abs(reproj - y_cal_f)
            else:
                otf_residual = torch.abs(x_hat.float() - y_cal_f)
            uncertainty = float(w1) * traj_var + float(w2) * otf_residual + float(w3) * pg_sigma_f

        return {
            "x_hat": x_hat,
            "x0_hat": x0_hat,
            "traj_var": traj_var.to(y.dtype),
            "otf_residual": otf_residual.to(y.dtype),
            "pg_sigma": pg_sigma.to(y.dtype),
            "uncertainty": uncertainty.to(y.dtype),
        }


# ---------------------------------------------------------------------------
# Presets and Parameter Inspection Utilities
# ---------------------------------------------------------------------------

def build_axialflow3d(preset: str = "base", **overrides: Any) -> AxialFlow3D:
    """Instantiate ``AxialFlow3D`` from named presets (``'tiny'``, ``'base'``, ``'large'``)."""
    presets: dict[str, dict[str, Any]] = {
        "tiny": {
            "base_channels": 16,
            "channel_mults": (1, 2, 4),
            "encoder_blocks": (1, 1, 1),
            "decoder_blocks": (1, 1),
            "bottleneck_blocks": 1,
            "axial_attn_heads": 4,
            "fno_modes_z": 4,
            "fno_modes_xy": 4,
            "flow_channels": 12,
            "flow_channel_mults": (1, 2, 2),
            "flow_blocks_per_level": 1,
            "z_embed_dim": 32,
            "time_embed_dim": 32,
        },
        "base": {
            "base_channels": 32,
            "channel_mults": (1, 2, 4),
            "encoder_blocks": (2, 2, 2),
            "decoder_blocks": (2, 2),
            "bottleneck_blocks": 2,
            "axial_attn_heads": 4,
            "fno_modes_z": 8,
            "fno_modes_xy": 8,
            "flow_channels": 24,
            "flow_channel_mults": (1, 2, 4),
            "flow_blocks_per_level": 1,
            "z_embed_dim": 64,
            "time_embed_dim": 64,
        },
        "large": {
            "base_channels": 48,
            "channel_mults": (1, 2, 4),
            "encoder_blocks": (2, 2, 3),
            "decoder_blocks": (2, 2),
            "bottleneck_blocks": 2,
            "axial_attn_heads": 6,
            "fno_modes_z": 12,
            "fno_modes_xy": 12,
            "flow_channels": 32,
            "flow_channel_mults": (1, 2, 4),
            "flow_blocks_per_level": 2,
            "z_embed_dim": 96,
            "time_embed_dim": 96,
        },
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'. Expected one of {sorted(presets.keys())}.")
    params = dict(presets[preset])
    params.update(overrides)
    return AxialFlow3D(AxialFlow3DConfig(**params))


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
