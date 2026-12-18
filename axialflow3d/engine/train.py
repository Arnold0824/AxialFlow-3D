"""3D Volumetric Microscopy Training Engine for AxialFlow-3D.

Features:
  - Automatic CUDA / Apple MPS / CPU device detection with mixed-precision AMP;
  - Built-in 2-step synthetic forward/backward VRAM probe enforcing a configurable
    VRAM safety ceiling (stepping down batch size or enabling activation checkpointing);
  - Square-root LR scaling with linear warmup and cosine decay;
  - Dynamic ``best_state`` capture of all trainable parameters and buffers for exact
    zero-drift reload;
  - Two-stage training supporting optional Stage-2 frozen-anchor stationary residual
    flow refinement;
  - Atomic ``.tmp -> os.replace`` checkpoint persistence with seamless resume.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Determinism, Hardware Detection, and Atomic Persistence Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> int:
    """Seed Python, NumPy, and PyTorch random number generators deterministically."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int % (2**32 - 1))
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    return seed_int


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically serialize JSON via temporary sibling file, fsync, and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=False)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    return target


def atomic_torch_save(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically save a PyTorch checkpoint via temporary sibling file and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    return target


def detect_hardware(prefer_cuda: bool = True, prefer_mps: bool = False) -> dict[str, Any]:
    """Auto-detect CUDA / MPS / CPU properties and enable fast tensor cores on CUDA."""
    if prefer_cuda and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        return {
            "device": torch.device("cuda:0"),
            "device_type": "cuda",
            "gpu_name": str(props.name),
            "total_vram_mib": round(props.total_memory / (1024.0**2), 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "bf16_supported": bf16_ok,
        }

    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {
            "device": torch.device("mps"),
            "device_type": "mps",
            "gpu_name": "Apple Silicon MPS",
            "total_vram_mib": 0.0,
            "compute_capability": "mps",
            "bf16_supported": False,
        }

    return {
        "device": torch.device("cpu"),
        "device_type": "cpu",
        "gpu_name": "CPU",
        "total_vram_mib": 0.0,
        "compute_capability": "cpu",
        "bf16_supported": True,
    }


def compute_scaled_lr(
    base_lr: float,
    effective_batch_size: int,
    ref_batch_size: int = 1,
    max_lr: float | None = 1e-3,
) -> float:
    """Square-root learning rate scaling for AdamW with B=1 3D reference and safety cap."""
    eff = max(1, int(effective_batch_size))
    ref = max(1, int(ref_batch_size))
    lr = float(base_lr) * math.sqrt(eff / float(ref))
    if max_lr is not None:
        lr = min(lr, float(max_lr))
    return lr


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 1e-4,
    betas: tuple[float, float] = (0.9, 0.99),
    device_type: str = "cuda",
    skip_lr_mult: float = 10.0,
) -> torch.optim.Optimizer:
    """Create AdamW with optional fused CUDA kernels and custom LR multiplier on affine skip scalars."""
    base_params: list[nn.Parameter] = []
    skip_affine_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("input_skip_scale", "input_skip_bias"):
            skip_affine_params.append(param)
        else:
            base_params.append(param)

    if not base_params and not skip_affine_params:
        raise ValueError("Model has zero trainable parameters.")

    param_groups: list[dict[str, Any]] = []
    if base_params:
        param_groups.append(
            {"params": base_params, "lr": float(lr), "weight_decay": float(weight_decay)}
        )
    if skip_affine_params:
        param_groups.append(
            {"params": skip_affine_params, "lr": float(lr) * float(skip_lr_mult), "weight_decay": 0.0}
        )

    kwargs: dict[str, Any] = {
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "betas": betas,
    }
    if device_type == "cuda":
        sig = inspect.signature(torch.optim.AdamW.__init__)
        if "fused" in sig.parameters:
            try:
                return torch.optim.AdamW(param_groups, fused=True, **kwargs)
            except (RuntimeError, ValueError):
                pass
    return torch.optim.AdamW(param_groups, **kwargs)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.08,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio * lr``."""
    total = max(1, int(total_steps))
    warmup = int(round(total * float(warmup_ratio)))
    if total > 1 and warmup_ratio > 0.0:
        warmup = max(1, min(warmup, total - 1))
    else:
        warmup = 0

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, total - warmup))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# ---------------------------------------------------------------------------
# Dynamic best_state Capture and Exact Reload
# ---------------------------------------------------------------------------

def capture_best_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Dynamically capture all trainable parameters (via ``requires_grad``) and all module buffers."""
    requires_grad_map = {name: param.requires_grad for name, param in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}

    captured: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        if requires_grad_map.get(key, False) or key in buffer_names:
            captured[key] = tensor.detach().cpu().clone()
    return captured


def load_best_state(model: nn.Module, best_state: dict[str, torch.Tensor]) -> None:
    """Reload a dynamically captured ``best_state`` into ``model`` and verify completeness."""
    missing, unexpected = model.load_state_dict(best_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading best_state: {unexpected}")

    requires_grad_map = {name: param.requires_grad for name, param in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}
    missing_critical = [
        k for k in missing if requires_grad_map.get(k, False) or k in buffer_names
    ]
    if missing_critical:
        raise RuntimeError(
            f"Missing trainable parameters or buffers when reloading best_state: {missing_critical}"
        )


# ---------------------------------------------------------------------------
# Unified Loss, Batch Unpacking, and VRAM Probe
# ---------------------------------------------------------------------------

def _align_low_to_target(y: torch.Tensor, x_gt: torch.Tensor) -> torch.Tensor:
    """Align input volume spatial shape to target (e.g. 2x lateral 3D-SIM super-resolution)."""
    if y.shape[-3:] == x_gt.shape[-3:]:
        return y
    orig_dtype = y.dtype
    dev_type = y.device.type if y.device.type in ("cpu", "cuda", "mps", "xpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        y_up = F.interpolate(
            y.float(),
            size=x_gt.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )
    return y_up.to(dtype=orig_dtype)


def _unpack_batch(
    batch: Any, device: torch.device
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if isinstance(batch, dict):
        y_raw = batch["y"] if "y" in batch else batch["low"]
        x_raw = batch["x_gt"] if "x_gt" in batch else batch["gt"]
        y = y_raw.to(device, non_blocking=True)
        x_gt = x_raw.to(device, non_blocking=True)
        y = _align_low_to_target(y, x_gt)
        psf = batch.get("psf")
        z_coords = batch.get("z_coords")
        ext_prior = batch.get("external_prior")
        depth_w = batch.get("depth_weights")
        if psf is not None:
            psf = psf.to(device, non_blocking=True)
            if psf.ndim == 4:
                psf = psf[0]
        if z_coords is not None:
            z_coords = z_coords.to(device, non_blocking=True)
        if ext_prior is not None:
            ext_prior = _align_low_to_target(ext_prior.to(device, non_blocking=True), x_gt)
        if depth_w is not None:
            depth_w = depth_w.to(device, non_blocking=True)
        return y, x_gt, psf, z_coords, ext_prior, depth_w

    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        y = batch[0].to(device, non_blocking=True)
        x_gt = batch[1].to(device, non_blocking=True)
        y = _align_low_to_target(y, x_gt)
        psf = batch[2].to(device, non_blocking=True) if len(batch) > 2 and batch[2] is not None else None
        z_coords = batch[3].to(device, non_blocking=True) if len(batch) > 3 and batch[3] is not None else None
        return y, x_gt, psf, z_coords, None, None

    raise TypeError(f"Unsupported batch structure: {type(batch)}")


def _pearson_3d_loss_term(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable ``(1 - Pearson_3D)`` structural correlation loss."""
    dev_type = pred.device.type if pred.device.type in ("cpu", "cuda", "mps", "xpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = pred.float()
        t = target.float()
        dims = (-3, -2, -1)
        pc = p - p.mean(dim=dims, keepdim=True)
        tc = t - t.mean(dim=dims, keepdim=True)
        cov = (pc * tc).mean(dim=dims)
        vp = (pc * pc).mean(dim=dims).clamp_min(0.0)
        vt = (tc * tc).mean(dim=dims).clamp_min(0.0)
        corr = (cov / torch.sqrt(vp * vt + eps * eps)).clamp(-1.0, 1.0)
        return (1.0 - corr).mean()


class AffineCalibratedWrapper(nn.Module):
    """Ground-truth-free learnable affine input calibration wrapper for 3D restoration models."""

    def __init__(
        self,
        core: nn.Module,
        in_channels: int = 1,
        positive_input: bool = False,
    ) -> None:
        super().__init__()
        self.core = core
        self.is_trainable = bool(getattr(core, "is_trainable", True))
        self.positive_input = bool(positive_input)
        self.input_skip_scale = nn.Parameter(torch.full((1, in_channels, 1, 1, 1), 0.5))
        self.input_skip_bias = nn.Parameter(torch.zeros((1, in_channels, 1, 1, 1)))

    def forward(self, y: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        y_cal = self.input_skip_scale.to(y.dtype) * y + self.input_skip_bias.to(y.dtype)
        if self.positive_input:
            y_cal = torch.clamp(y_cal, min=1e-4)
        return self.core(y_cal, *args, **kwargs)


def _compute_model_loss(
    model: nn.Module,
    y: torch.Tensor,
    x_gt: torch.Tensor,
    psf: torch.Tensor | None = None,
    z_coords: torch.Tensor | None = None,
    external_prior: torch.Tensor | None = None,
    depth_weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if hasattr(model, "compute_training_loss") and callable(model.compute_training_loss):
        return model.compute_training_loss(
            y,
            x_gt,
            psf=psf,
            z_coords=z_coords,
            external_prior=external_prior,
            depth_weights=depth_weights,
        )
    if hasattr(model, "compute_loss") and callable(model.compute_loss):
        out = model.compute_loss(y, x_gt)
        if isinstance(out, dict) and "loss" in out:
            return out
        return {"loss": out}

    pred = model(y)
    diff = pred.float() - x_gt.float()
    loss_charb = torch.sqrt(diff * diff + 1e-6).mean()
    loss_corr = _pearson_3d_loss_term(pred, x_gt)
    loss = loss_charb + 0.015 * loss_corr
    return {"loss": loss, "x0_hat": pred.detach()}


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def probe_vram_and_tune_batch(
    model: nn.Module,
    volume_shape: tuple[int, int, int],
    initial_batch_size: int = 2,
    target_effective_batch: int | None = None,
    max_vram_fraction: float = 0.88,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    psf: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    in_channels: int = 1,
    steps: int = 2,
) -> dict[str, Any]:
    """Run a 2-step synthetic forward/backward VRAM probe before training.

    Automatically steps down ``batch_size`` (raising ``grad_accum``) or enables
    activation checkpointing if peak VRAM exceeds ``max_vram_fraction`` on CUDA.
    Restores model buffers and clears gradients with zero side effects.
    """
    dev = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    device_type = dev.type
    target_eff = max(1, int(target_effective_batch or initial_batch_size))
    batch_size = max(1, int(initial_batch_size))
    z, h, w = (int(volume_shape[0]), int(volume_shape[1]), int(volume_shape[2]))

    was_training = model.training
    saved_buffers = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
    grad_ckpt_enabled = bool(getattr(model, "grad_checkpointing", False))

    total_vram_mib = 0.0
    if device_type == "cuda":
        props = torch.cuda.get_device_properties(dev)
        total_vram_mib = props.total_memory / (1024.0**2)

    psf_dev = psf.to(dev) if psf is not None else None
    peak_vram_mib = 0.0
    probe_status = "ok_cuda" if device_type == "cuda" else f"ok_{device_type}"
    attempts = 0
    autocast_enabled = bool(use_amp and device_type in ("cuda", "cpu") and amp_dtype != torch.float32)

    try:
        model.train()
        while True:
            attempts += 1
            model.zero_grad(set_to_none=True)
            if device_type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

            try:
                for _ in range(max(1, int(steps))):
                    y_syn = torch.rand((batch_size, in_channels, z, h, w), device=dev)
                    x_syn = torch.rand((batch_size, in_channels, z, h, w), device=dev)
                    with torch.amp.autocast(
                        device_type=device_type, dtype=amp_dtype, enabled=autocast_enabled
                    ):
                        loss_dict = _compute_model_loss(model, y_syn, x_syn, psf=psf_dev)
                        loss = loss_dict["loss"]
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss detected during VRAM probe: {loss.item()}")
                    loss.backward()
                    model.zero_grad(set_to_none=True)
                    del y_syn, x_syn, loss_dict, loss

                if device_type == "cuda":
                    torch.cuda.synchronize(dev)
                    peak_vram_mib = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
                    frac = peak_vram_mib / max(total_vram_mib, 1.0)
                    if frac <= max_vram_fraction:
                        probe_status = "ok_cuda"
                        break
                    if batch_size > 1:
                        batch_size = max(1, batch_size // 2)
                        continue
                    if not grad_ckpt_enabled and hasattr(model, "set_grad_checkpointing"):
                        model.set_grad_checkpointing(True)
                        grad_ckpt_enabled = True
                        continue
                    probe_status = "above_ceiling_min_batch"
                    break
                else:
                    peak_vram_mib = 0.0
                    probe_status = f"ok_{device_type}"
                    break

            except RuntimeError as exc:
                if device_type != "cuda" or not _is_oom_error(exc):
                    raise
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                if batch_size > 1:
                    batch_size = max(1, batch_size // 2)
                    continue
                if not grad_ckpt_enabled and hasattr(model, "set_grad_checkpointing"):
                    model.set_grad_checkpointing(True)
                    grad_ckpt_enabled = True
                    continue
                raise RuntimeError(
                    f"OOM even at batch_size=1 with grad_checkpointing={grad_ckpt_enabled} "
                    f"for volume_shape={volume_shape}."
                ) from exc
    finally:
        model.zero_grad(set_to_none=True)
        if saved_buffers:
            model.load_state_dict(saved_buffers, strict=False)
        model.train(was_training)
        if device_type == "cuda":
            torch.cuda.empty_cache()

    grad_accum = max(1, math.ceil(target_eff / float(batch_size)))
    vram_fraction = (peak_vram_mib / total_vram_mib) if total_vram_mib > 0 else 0.0

    return {
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "grad_checkpointing": grad_ckpt_enabled,
        "peak_vram_mib": round(peak_vram_mib, 2),
        "total_vram_mib": round(total_vram_mib, 2),
        "vram_fraction": round(vram_fraction, 4),
        "probe_steps": int(steps),
        "probe_attempts": attempts,
        "probe_status": probe_status,
    }


# ---------------------------------------------------------------------------
# Training Configuration and Trainer3D Engine
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Configuration for ``Trainer3D``."""

    output_dir: str = "outputs/axialflow3d_run"
    volume_shape: tuple[int, int, int] = (16, 64, 64)
    epochs: int = 2
    batch_size: int = 1
    target_effective_batch: int | None = None
    base_lr: float = 3e-4
    ref_batch_size: int = 1
    max_lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.1
    min_lr_ratio: float = 0.01
    max_grad_norm: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "bfloat16"  # "bfloat16" | "float16" | "float32"
    max_vram_fraction: float = 0.88
    run_vram_probe: bool = True
    seed: int = 0
    resume: bool = False
    resume_path: str | None = None
    restore_best_at_end: bool = True
    prefer_cuda: bool = True
    prefer_mps: bool = False
    exp_name: str = "axialflow3d_run"
    stage2_flow_epochs: int = 0
    stage2_flow_lr_mult: float = 1.0
    stage2_val_steps: int = 4
    stage2_val_k: int = 4
    skip_lr_mult: float = 10.0
    scale_lr_with_effective_batch: bool = True
    val_pearson_floor: float = 0.0
    val_pearson_penalty: float = 10.0

    def __post_init__(self) -> None:
        if self.amp_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError(f"Unsupported amp_dtype '{self.amp_dtype}'.")

    def torch_amp_dtype(self) -> torch.dtype:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.amp_dtype]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_batch_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    mse = torch.mean((pred.float() - target.float()) ** 2).item()
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((data_range**2) / mse))


def _compute_batch_pearson(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.float().reshape(-1)
    t = target.float().reshape(-1)
    p_c = p - p.mean()
    t_c = t - t.mean()
    denom = math.sqrt(max(0.0, float((p_c * p_c).sum().item())) * max(0.0, float((t_c * t_c).sum().item())))
    if denom <= 1e-12:
        return 0.0
    r = float((p_c * t_c).sum().item()) / denom
    return float(max(-1.0, min(1.0, r)))


def _compute_collapse_safe_val_score(
    psnr: float,
    pearson_r: float,
    val_pearson_floor: float = 0.0,
    val_pearson_penalty: float = 10.0,
) -> float:
    if float(val_pearson_floor) <= 0.0 or float(val_pearson_penalty) <= 0.0:
        return float(psnr)
    shortfall = max(0.0, float(val_pearson_floor) - float(pearson_r))
    return float(psnr) - float(val_pearson_penalty) * shortfall


class Trainer3D:
    """End-to-end 3D training engine with VRAM probing, dynamic best-state tracking, and atomic resume."""

    def __init__(
        self,
        model: nn.Module,
        cfg: TrainConfig,
        psf: torch.Tensor | None = None,
        val_fn: Callable[[nn.Module, DataLoader, torch.device], float] | None = None,
        external_prior_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.cfg = cfg
        set_seed(cfg.seed)

        self.hw = detect_hardware(prefer_cuda=cfg.prefer_cuda, prefer_mps=cfg.prefer_mps)
        self.device: torch.device = self.hw["device"]
        self.device_type: str = self.hw["device_type"]

        self.model = model.to(self.device)
        self.psf = psf.to(self.device) if psf is not None else None
        self.val_fn = val_fn
        self.external_prior_fn = external_prior_fn

        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.latest_ckpt_path = self.output_dir / "checkpoint_latest.pt"
        self.best_ckpt_path = self.output_dir / "checkpoint_best.pt"
        self.run_config_path = self.output_dir / "run_config.json"
        self.results_path = self.output_dir / "results.json"

        self.amp_dtype = cfg.torch_amp_dtype()
        self.use_amp = bool(
            cfg.use_amp
            and self.amp_dtype != torch.float32
            and self.device_type in ("cuda", "cpu")
        )
        if self.device_type == "cuda" and self.amp_dtype == torch.bfloat16 and not self.hw["bf16_supported"]:
            self.amp_dtype = torch.float16
        self.scaler = (
            torch.amp.GradScaler("cuda")
            if (self.device_type == "cuda" and self.use_amp and self.amp_dtype == torch.float16)
            else None
        )

        self.batch_size = max(1, int(cfg.batch_size))
        self.grad_accum = 1
        self.peak_vram_mib = 0.0
        self.scaled_lr = compute_scaled_lr(
            cfg.base_lr, self.batch_size, cfg.ref_batch_size, max_lr=cfg.max_lr
        )
        self.best_metric = float("-inf")
        self.best_epoch = -1
        self.best_state: dict[str, torch.Tensor] = {}
        self.global_step = 0
        self.history: list[dict[str, Any]] = []
        self.stage2_completed = False
        self.prior_elapsed_sec = 0.0

    def _default_validate_detailed(self, val_loader: DataLoader) -> tuple[float, float, float]:
        self.model.eval()
        scores: list[float] = []
        psnrs: list[float] = []
        pearsons: list[float] = []
        floor = float(self.cfg.val_pearson_floor)
        penalty = float(self.cfg.val_pearson_penalty)
        with torch.no_grad():
            for batch in val_loader:
                y, x_gt, _psf, z_coords, ext_prior, _dw = _unpack_batch(batch, self.device)
                if ext_prior is None and self.external_prior_fn is not None:
                    ext_prior = self.external_prior_fn(y)
                with torch.amp.autocast(
                    device_type=self.device_type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ):
                    if hasattr(self.model, "forward_deterministic"):
                        pred = self.model.forward_deterministic(
                            y, z_coords=z_coords, external_prior=ext_prior
                        )
                    else:
                        pred = self.model(y)
                b_psnr = _compute_batch_psnr(pred, x_gt)
                b_r = _compute_batch_pearson(pred, x_gt)
                b_score = _compute_collapse_safe_val_score(b_psnr, b_r, floor, penalty)
                psnrs.append(b_psnr)
                pearsons.append(b_r)
                scores.append(b_score)
        n = max(len(psnrs), 1)
        return (
            float(sum(scores) / n),
            float(sum(psnrs) / n),
            float(sum(pearsons) / n),
        )

    def _write_run_config(self, probe_info: dict[str, Any]) -> None:
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        payload = {
            "exp_name": self.cfg.exp_name,
            "gpu_name": self.hw["gpu_name"],
            "device_type": self.device_type,
            "total_vram_mib": self.hw["total_vram_mib"],
            "volume_shape": list(self.cfg.volume_shape),
            "batch_size": self.batch_size,
            "grad_accum": self.grad_accum,
            "effective_batch_size": self.batch_size * self.grad_accum,
            "base_lr": self.cfg.base_lr,
            "scaled_lr": self.scaled_lr,
            "skip_lr_mult": float(self.cfg.skip_lr_mult),
            "scale_lr_with_effective_batch": bool(self.cfg.scale_lr_with_effective_batch),
            "val_pearson_floor": float(self.cfg.val_pearson_floor),
            "val_pearson_penalty": float(self.cfg.val_pearson_penalty),
            "peak_vram_mib": self.peak_vram_mib,
            "seed": int(self.cfg.seed),
            "amp_dtype": str(self.amp_dtype).replace("torch.", ""),
            "use_amp": self.use_amp,
            "grad_checkpointing": bool(getattr(self.model, "grad_checkpointing", False)),
            "model_params": total_params,
            "trainable_params": trainable_params,
            "probe": probe_info,
            "updated_at_utc": _utc_now_iso(),
        }
        atomic_write_json(self.run_config_path, payload)

    def _save_checkpoint(
        self,
        path: Path,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        elapsed_sec: float = 0.0,
    ) -> None:
        payload = {
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "model_state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_metric": float(self.best_metric),
            "best_epoch": int(self.best_epoch),
            "best_state": self.best_state,
            "peak_vram_mib": float(self.peak_vram_mib),
            "history": self.history,
            "elapsed_sec": float(elapsed_sec),
            "stage2_completed": bool(self.stage2_completed),
            "seed": int(self.cfg.seed),
            "train_config": self.cfg.to_dict(),
        }
        atomic_torch_save(path, payload)

    def _save_results(self, status: str, elapsed_sec: float) -> dict[str, Any]:
        payload = {
            "exp_name": self.cfg.exp_name,
            "status": status,
            "seed": int(self.cfg.seed),
            "gpu_name": self.hw["gpu_name"],
            "volume_shape": list(self.cfg.volume_shape),
            "batch_size": self.batch_size,
            "grad_accum": self.grad_accum,
            "scaled_lr": self.scaled_lr,
            "peak_vram_mib": self.peak_vram_mib,
            "best_metric": None if math.isinf(self.best_metric) else self.best_metric,
            "best_epoch": self.best_epoch,
            "global_step": self.global_step,
            "elapsed_sec": round(elapsed_sec, 3),
            "history": self.history,
            "updated_at_utc": _utc_now_iso(),
        }
        atomic_write_json(self.results_path, payload)
        return payload

    def fit(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset | None = None,
        num_workers: int = 0,
    ) -> dict[str, Any]:
        """Run VRAM probe, Stage-1 training, optional Stage-2 flow polish, and atomic checkpointing."""
        t0 = time.perf_counter()

        if self.cfg.run_vram_probe:
            probe_info = probe_vram_and_tune_batch(
                self.model,
                volume_shape=self.cfg.volume_shape,
                initial_batch_size=self.cfg.batch_size,
                target_effective_batch=self.cfg.target_effective_batch,
                max_vram_fraction=self.cfg.max_vram_fraction,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                psf=self.psf,
                device=self.device,
            )
            self.batch_size = int(probe_info["batch_size"])
            self.grad_accum = int(probe_info["grad_accum"])
            self.peak_vram_mib = float(probe_info["peak_vram_mib"])
        else:
            target_eff = max(1, int(self.cfg.target_effective_batch or self.batch_size))
            self.grad_accum = max(1, math.ceil(target_eff / float(self.batch_size)))
            probe_info = {
                "batch_size": self.batch_size,
                "grad_accum": self.grad_accum,
                "effective_batch_size": self.batch_size * self.grad_accum,
                "peak_vram_mib": 0.0,
                "probe_status": "skipped",
            }

        eff_batch = self.batch_size * self.grad_accum
        if self.cfg.scale_lr_with_effective_batch:
            self.scaled_lr = compute_scaled_lr(
                self.cfg.base_lr,
                eff_batch,
                ref_batch_size=self.cfg.ref_batch_size,
                max_lr=self.cfg.max_lr,
            )
        else:
            self.scaled_lr = (
                min(float(self.cfg.base_lr), float(self.cfg.max_lr))
                if self.cfg.max_lr is not None
                else float(self.cfg.base_lr)
            )
        self._write_run_config(probe_info)

        pin_mem = self.device_type == "cuda"
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=(num_workers > 0),
        )
        val_loader = (
            DataLoader(
                val_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_mem,
                persistent_workers=(num_workers > 0),
            )
            if val_dataset is not None
            else None
        )

        steps_per_epoch = max(1, math.ceil(len(train_loader) / float(self.grad_accum)))
        total_opt_steps = max(1, steps_per_epoch * self.cfg.epochs)

        optimizer = build_optimizer(
            self.model,
            lr=self.scaled_lr,
            weight_decay=self.cfg.weight_decay,
            device_type=self.device_type,
            skip_lr_mult=self.cfg.skip_lr_mult,
        )
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            total_steps=total_opt_steps,
            warmup_ratio=self.cfg.warmup_ratio,
            min_lr_ratio=self.cfg.min_lr_ratio,
        )

        start_epoch = 0
        resume_file: Path | None = None
        if self.cfg.resume_path is not None:
            resume_file = Path(self.cfg.resume_path)
        elif self.cfg.resume and self.latest_ckpt_path.exists():
            resume_file = self.latest_ckpt_path

        if resume_file is not None and resume_file.exists():
            ckpt = torch.load(resume_file, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            self.global_step = int(ckpt.get("global_step", 0))
            self.best_metric = float(ckpt.get("best_metric", float("-inf")))
            self.best_epoch = int(ckpt.get("best_epoch", -1))
            self.best_state = ckpt.get("best_state", {}) or {}
            self.peak_vram_mib = max(self.peak_vram_mib, float(ckpt.get("peak_vram_mib", 0.0)))
            self.history = list(ckpt.get("history", []))
            self.prior_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
            self.stage2_completed = bool(ckpt.get("stage2_completed", False))
            start_epoch = int(ckpt.get("epoch", -1)) + 1

        for epoch in range(start_epoch, self.cfg.epochs):
            ep_t0 = time.perf_counter()
            self.model.train()
            optimizer.zero_grad(set_to_none=True)

            if self.device_type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            running_loss = 0.0
            n_batches = 0

            for step_idx, batch in enumerate(train_loader):
                y, x_gt, batch_psf, z_coords, ext_prior, depth_w = _unpack_batch(batch, self.device)
                active_psf = batch_psf if batch_psf is not None else self.psf
                if ext_prior is None and self.external_prior_fn is not None:
                    with torch.no_grad():
                        ext_prior = self.external_prior_fn(y)

                with torch.amp.autocast(
                    device_type=self.device_type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ):
                    loss_dict = _compute_model_loss(
                        self.model,
                        y,
                        x_gt,
                        psf=active_psf,
                        z_coords=z_coords,
                        external_prior=ext_prior,
                        depth_weights=depth_w,
                    )
                    loss_raw = loss_dict["loss"]
                    loss_scaled = loss_raw / float(self.grad_accum)

                if not torch.isfinite(loss_raw):
                    raise RuntimeError(
                        f"Non-finite training loss ({loss_raw.item()}) at epoch {epoch}, step {step_idx}."
                    )

                if self.scaler is not None:
                    self.scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                running_loss += float(loss_raw.item())
                n_batches += 1

                is_accum_boundary = (
                    (step_idx + 1) % self.grad_accum == 0
                    or (step_idx + 1) == len(train_loader)
                )
                if is_accum_boundary:
                    if self.scaler is not None:
                        self.scaler.unscale_(optimizer)
                    if self.cfg.max_grad_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg.max_grad_norm
                        )
                    if self.scaler is not None:
                        self.scaler.step(optimizer)
                        self.scaler.update()
                    else:
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1

            if self.device_type == "cuda":
                torch.cuda.synchronize(self.device)
                ep_peak = torch.cuda.max_memory_allocated(self.device) / (1024.0**2)
                self.peak_vram_mib = max(self.peak_vram_mib, round(ep_peak, 2))

            mean_train_loss = running_loss / max(n_batches, 1)

            val_psnr_raw: float | None = None
            val_pearson_raw: float | None = None
            if val_loader is not None:
                if self.val_fn is not None:
                    val_metric = float(self.val_fn(self.model, val_loader, self.device))
                else:
                    val_metric, val_psnr_raw, val_pearson_raw = self._default_validate_detailed(val_loader)
            else:
                val_metric = -mean_train_loss

            is_best = val_metric > self.best_metric
            if is_best:
                self.best_metric = float(val_metric)
                self.best_epoch = int(epoch)
                self.best_state = capture_best_state(self.model)

            ep_record: dict[str, Any] = {
                "epoch": int(epoch),
                "train_loss": round(mean_train_loss, 6),
                "val_metric": round(val_metric, 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "is_best": bool(is_best),
                "epoch_sec": round(time.perf_counter() - ep_t0, 3),
            }
            if val_psnr_raw is not None:
                ep_record["val_psnr"] = round(val_psnr_raw, 6)
            if val_pearson_raw is not None:
                ep_record["val_pearson"] = round(val_pearson_raw, 6)
            self.history.append(ep_record)

            cum_elapsed = self.prior_elapsed_sec + (time.perf_counter() - t0)
            self._save_checkpoint(
                self.latest_ckpt_path, epoch, optimizer, scheduler, elapsed_sec=cum_elapsed
            )
            if is_best:
                self._save_checkpoint(
                    self.best_ckpt_path, epoch, optimizer, scheduler, elapsed_sec=cum_elapsed
                )
            self._write_run_config(probe_info)
            self._save_results("running", cum_elapsed)

        if self.cfg.restore_best_at_end and self.best_state:
            load_best_state(self.model, self.best_state)

        can_polish = (
            int(self.cfg.stage2_flow_epochs) > 0
            and not self.stage2_completed
            and hasattr(self.model, "freeze_backbone_for_flow_polish")
            and hasattr(self.model, "compute_flow_polish_loss")
            and getattr(self.model, "velocity_net", None) is not None
        )
        if can_polish:
            self._run_stage2_flow_polish(train_loader, val_loader)
            self.stage2_completed = True
            cum_elapsed = self.prior_elapsed_sec + (time.perf_counter() - t0)
            self.best_state = capture_best_state(self.model)
            self._save_checkpoint(
                self.latest_ckpt_path,
                max(self.cfg.epochs - 1, 0),
                optimizer,
                scheduler,
                elapsed_sec=cum_elapsed,
            )
            self._save_checkpoint(
                self.best_ckpt_path,
                max(self.cfg.epochs - 1, 0),
                optimizer,
                scheduler,
                elapsed_sec=cum_elapsed,
            )

        elapsed = self.prior_elapsed_sec + (time.perf_counter() - t0)
        return self._save_results("completed", elapsed)

    def _run_stage2_flow_polish(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
    ) -> None:
        """Freeze converged Stage-1 backbone, lock stationary residual scale, and polish velocity net."""
        s2_epochs = int(self.cfg.stage2_flow_epochs)
        self.model.eval()

        res_vars: list[float] = []
        with torch.no_grad():
            for idx, batch in enumerate(train_loader):
                if idx >= 16:
                    break
                y, x_gt, _psf, z_coords, ext_prior, _dw = _unpack_batch(batch, self.device)
                if ext_prior is None and self.external_prior_fn is not None:
                    ext_prior = self.external_prior_fn(y)
                with torch.amp.autocast(
                    device_type=self.device_type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    x0 = self.model.forward_deterministic(y, z_coords=z_coords, external_prior=ext_prior)
                res_vars.append(float((x_gt.float() - x0.float()).var(unbiased=False).item()))
        if res_vars and hasattr(self.model, "lock_residual_scale_ema"):
            stationary_std = math.sqrt(max(sum(res_vars) / len(res_vars), 1e-8))
            self.model.lock_residual_scale_ema(stationary_std)

        self.model.freeze_backbone_for_flow_polish()
        s2_lr = self.scaled_lr * float(self.cfg.stage2_flow_lr_mult)
        s2_opt = build_optimizer(
            self.model,
            lr=s2_lr,
            weight_decay=self.cfg.weight_decay,
            device_type=self.device_type,
        )
        steps_per_ep = max(1, math.ceil(len(train_loader) / float(self.grad_accum)))
        s2_sched = build_warmup_cosine_scheduler(
            s2_opt,
            total_steps=max(1, steps_per_ep * s2_epochs),
            warmup_ratio=0.1,
            min_lr_ratio=0.05,
        )

        best_s2_metric = float("-inf")
        best_s2_state: dict[str, torch.Tensor] = {}

        for ep in range(s2_epochs):
            ep_t0 = time.perf_counter()
            self.model.train()
            s2_opt.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_batches = 0

            for step_idx, batch in enumerate(train_loader):
                y, x_gt, batch_psf, z_coords, ext_prior, depth_w = _unpack_batch(batch, self.device)
                active_psf = batch_psf if batch_psf is not None else self.psf
                if ext_prior is None and self.external_prior_fn is not None:
                    with torch.no_grad():
                        ext_prior = self.external_prior_fn(y)
                with torch.amp.autocast(
                    device_type=self.device_type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    loss_dict = self.model.compute_flow_polish_loss(
                        y,
                        x_gt,
                        psf=active_psf,
                        z_coords=z_coords,
                        external_prior=ext_prior,
                        depth_weights=depth_w,
                    )
                    loss_raw = loss_dict["loss"]
                    loss_scaled = loss_raw / float(self.grad_accum)
                if not torch.isfinite(loss_raw):
                    raise RuntimeError(f"Non-finite Stage-2 flow loss at epoch {ep}, step {step_idx}")
                if self.scaler is not None:
                    self.scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                running_loss += float(loss_raw.item())
                n_batches += 1

                is_boundary = (
                    (step_idx + 1) % self.grad_accum == 0
                    or (step_idx + 1) == len(train_loader)
                )
                if is_boundary:
                    if self.scaler is not None:
                        self.scaler.unscale_(s2_opt)
                    if self.cfg.max_grad_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            self.cfg.max_grad_norm,
                        )
                    if self.scaler is not None:
                        self.scaler.step(s2_opt)
                        self.scaler.update()
                    else:
                        s2_opt.step()
                    s2_sched.step()
                    s2_opt.zero_grad(set_to_none=True)
                    self.global_step += 1

            mean_s2_loss = running_loss / max(n_batches, 1)

            s2_psnr_raw: float | None = None
            s2_pearson_raw: float | None = None
            if val_loader is not None and hasattr(self.model, "sample"):
                self.model.eval()
                val_scores: list[float] = []
                val_psnrs: list[float] = []
                val_pearsons: list[float] = []
                gen = torch.Generator(device="cpu").manual_seed(int(self.cfg.seed) + 900 + ep)
                with torch.no_grad():
                    for batch in val_loader:
                        y, x_gt, batch_psf, z_coords, ext_prior, _dw = _unpack_batch(batch, self.device)
                        active_psf = batch_psf if batch_psf is not None else self.psf
                        if ext_prior is None and self.external_prior_fn is not None:
                            ext_prior = self.external_prior_fn(y)
                        with torch.amp.autocast(
                            device_type=self.device_type,
                            dtype=self.amp_dtype,
                            enabled=self.use_amp,
                        ):
                            out = self.model.sample(
                                y,
                                psf=active_psf,
                                num_steps=int(self.cfg.stage2_val_steps),
                                num_trajectories=int(self.cfg.stage2_val_k),
                                z_coords=z_coords,
                                external_prior=ext_prior,
                                traj_batch_size=min(4, max(1, int(self.cfg.stage2_val_k))),
                                generator=gen,
                            )
                        b_psnr = _compute_batch_psnr(out["x_hat"], x_gt)
                        b_r = _compute_batch_pearson(out["x_hat"], x_gt)
                        b_score = _compute_collapse_safe_val_score(
                            b_psnr, b_r, self.cfg.val_pearson_floor, self.cfg.val_pearson_penalty
                        )
                        val_psnrs.append(b_psnr)
                        val_pearsons.append(b_r)
                        val_scores.append(b_score)
                n_s2 = max(len(val_psnrs), 1)
                s2_val = float(sum(val_scores) / n_s2)
                s2_psnr_raw = float(sum(val_psnrs) / n_s2)
                s2_pearson_raw = float(sum(val_pearsons) / n_s2)
            else:
                s2_val = -mean_s2_loss

            is_best_s2 = s2_val > best_s2_metric
            if is_best_s2:
                best_s2_metric = s2_val
                best_s2_state = capture_best_state(self.model)

            s2_rec: dict[str, Any] = {
                "stage": "stage2_flow_polish",
                "epoch": int(self.cfg.epochs + ep),
                "train_loss": round(mean_s2_loss, 6),
                "val_metric": round(s2_val, 6),
                "lr": float(s2_opt.param_groups[0]["lr"]),
                "is_best": bool(is_best_s2),
                "epoch_sec": round(time.perf_counter() - ep_t0, 3),
            }
            if s2_psnr_raw is not None:
                s2_rec["val_psnr"] = round(s2_psnr_raw, 6)
            if s2_pearson_raw is not None:
                s2_rec["val_pearson"] = round(s2_pearson_raw, 6)
            self.history.append(s2_rec)

        if best_s2_state:
            load_best_state(self.model, best_s2_state)
        self.model.unfreeze_all()
