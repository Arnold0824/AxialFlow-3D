#!/usr/bin/env python3
"""Single-GPU / RTX 4090 FP16 Inference and Training Memory Benchmarker for AxialFlow-3D.

Measures single-process FP16/BF16 peak VRAM (MiB) and per-volume latency (s/vol) for
``AxialFlow-3D`` (both full-resolution ``native`` and lateral ``spatial_fold`` modes)
across full-axial 3D fluorescence microscopy volume sizes (``64x384x384``, ``64x512x512``)
and ``(N_ODE, K)`` sampling configurations.

Also supports:
  - ``--probe-train-oom``: 1-step forward+backward+AdamW training memory verification across
    patch and full-axial scales to reproduce the train-to-deploy memory asymmetry on a 24 GB GPU.
  - ``--xy-tile-fallback``: optional zero-Z-seam lateral Hann tiling fallback if full-FOV OOMs.
  - ``--dry-run --device cpu``: fast synthetic CPU verification with identical JSON schema.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from axialflow3d.engine import build_optimizer, set_seed, tiled_infer_3d
from axialflow3d.models import build_axialflow3d, count_parameters
from axialflow3d.physics import make_gaussian_psf_3d


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_shape_spec(spec: str) -> tuple[int, int, int]:
    """Parse ``'ZxHxW'`` (e.g., ``'64x512x512'``) into a 3-tuple of positive ints."""
    parts = spec.lower().replace("*", "x").split("x")
    if len(parts) != 3:
        raise ValueError(f"Invalid 3D shape specification '{spec}'; expected 'ZxHxW'.")
    dims = tuple(int(p.strip()) for p in parts)
    if any(d <= 0 for d in dims):
        raise ValueError(f"Shape dimensions must be positive, got {dims}.")
    return dims  # type: ignore[return-value]


def parse_int_list(spec: str) -> list[int]:
    vals = [int(tok.strip()) for tok in spec.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected comma-separated positive integers, got '{spec}'.")
    return vals


def check_silent_gpu_environment() -> dict[str, Any]:
    """Query GPU properties and check whether competing CUDA compute processes are active."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {
            "nvidia_smi_available": False,
            "silent_compute_environment": None,
            "competing_compute_processes": [],
        }
    gpu_info: dict[str, Any] = {}
    proc_gpu = subprocess.run(
        [
            exe,
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_gpu.returncode == 0 and proc_gpu.stdout.strip():
        parts = [p.strip() for p in proc_gpu.stdout.strip().splitlines()[0].split(",")]
        if len(parts) >= 6:
            gpu_info = {
                "gpu_name_smi": parts[0],
                "driver_version": parts[1],
                "memory_total_mib": float(parts[2]),
                "memory_used_mib": float(parts[3]),
                "memory_free_mib": float(parts[4]),
                "utilization_gpu_pct": float(parts[5]),
            }

    proc = subprocess.run(
        [exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "nvidia_smi_available": True,
            "silent_compute_environment": None,
            "competing_compute_processes": [],
            **gpu_info,
        }

    my_pid = os.getpid()
    compute_others: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                pid = int(parts[0])
            except ValueError:
                pid = -1
            if pid != my_pid:
                pname_l = parts[1].lower()
                is_win_gui = (
                    sys.platform.startswith("win")
                    and parts[2].upper() in ("[N/A]", "N/A")
                    and not any(tok in pname_l for tok in ("python", "torch", "cuda", "nvcc", "conda"))
                )
                if not is_win_gui:
                    compute_others.append(
                        {"pid": pid, "process_name": parts[1], "used_memory": parts[2]}
                    )
    return {
        "nvidia_smi_available": True,
        "silent_compute_environment": len(compute_others) == 0,
        "competing_compute_processes": compute_others,
        **gpu_info,
    }


def _get_process_rss_mib() -> float:
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return round(float(ru) / (1024.0**2), 2)
        return round(float(ru) / 1024.0, 2)
    return 0.0


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> tuple[torch.device, torch.dtype, bool]:
    dev_s = device_arg.strip().lower()
    if dev_s == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif dev_s.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device '{device_arg}', but CUDA is unavailable.")
        dev = torch.device("cuda:0" if dev_s == "cuda" else dev_s)
    elif dev_s == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested MPS device, but MPS is unavailable.")
        dev = torch.device("mps")
    elif dev_s == "cpu":
        dev = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device '{device_arg}'; expected auto, cuda, mps, or cpu.")

    dt_s = dtype_arg.strip().lower()
    if dt_s == "auto":
        dt_s = "fp16" if dev.type == "cuda" else "fp32"

    dtype_map = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if dt_s not in dtype_map:
        raise ValueError(f"Unsupported dtype '{dtype_arg}'; expected fp16, bf16, or fp32.")
    amp_dtype = dtype_map[dt_s]
    use_autocast = (dev.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)) or (
        dev.type == "cpu" and amp_dtype == torch.bfloat16
    )
    return dev, amp_dtype, use_autocast


def _make_benchmark_volume(
    shape: tuple[int, int, int],
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    z, h, w = shape
    psf_z = min(15, z if z % 2 == 1 else max(1, z - 1))
    psf_xy = min(15, h if h % 2 == 1 else max(1, h - 1), w if w % 2 == 1 else max(1, w - 1))
    psf = make_gaussian_psf_3d(shape=(psf_z, psf_xy, psf_xy), sigma_z=2.2, sigma_xy=1.2, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vol = torch.rand((1, 1, z, h, w), generator=gen, dtype=torch.float32).to(device=device)
    return vol, psf


def probe_training_memory(
    device: torch.device,
    preset: str = "base",
    amp_dtype: torch.dtype = torch.bfloat16,
    seed: int = 1001,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Run 1-step forward+backward+AdamW training memory probes across patch and full-axial scales."""
    is_cuda = device.type == "cuda"
    use_amp = is_cuda and amp_dtype in (torch.bfloat16, torch.float16)
    use_scaler = is_cuda and amp_dtype == torch.float16

    if dry_run:
        probe_specs = [
            ("4x16x16_native", (4, 16, 16), False, False),
            ("8x32x32_spatial_fold", (8, 32, 32), True, True),
        ]
    else:
        probe_specs = [
            ("16x64x64_native", (16, 64, 64), False, False),
            ("8x256x256_native", (8, 256, 256), False, False),
            ("64x256x256_native", (64, 256, 256), False, False),
            ("64x256x256_native_gradckpt", (64, 256, 256), False, True),
            ("64x256x256_spatial_fold", (64, 256, 256), True, True),
            ("64x384x384_spatial_fold", (64, 384, 384), True, True),
            ("64x512x512_spatial_fold", (64, 512, 512), True, True),
        ]

    results: list[dict[str, Any]] = []
    for tag, shape, use_sf, grad_ckpt in probe_specs:
        z, h, w = shape
        if is_cuda:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        model: nn.Module | None = None
        optimizer: torch.optim.Optimizer | None = None
        vol_y: torch.Tensor | None = None
        vol_x: torch.Tensor | None = None
        psf: torch.Tensor | None = None
        t0 = time.perf_counter()
        try:
            model = build_axialflow3d(
                preset=preset,
                spatial_fold=use_sf,
                grad_checkpointing=grad_ckpt,
            ).to(device=device)
            model.train()
            optimizer = build_optimizer(model, lr=3e-4, device_type=device.type)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if is_cuda else None

            vol_y, psf = _make_benchmark_volume(shape, device=device, seed=seed)
            vol_x, _ = _make_benchmark_volume(shape, device=device, seed=seed + 1)
            z_coords = torch.linspace(0.0, 1.0, steps=z, device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss_dict = model.compute_training_loss(  # type: ignore[operator]
                    vol_y, vol_x, psf=psf, z_coords=z_coords
                )
                loss = loss_dict["loss"]
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite training loss in probe {tag}: {loss.item()}")
            if scaler is not None and use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if is_cuda:
                torch.cuda.synchronize(device)
                peak_mib = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2)
                reserved_mib = round(float(torch.cuda.max_memory_reserved(device)) / (1024.0**2), 2)
            else:
                peak_mib = 0.0
                reserved_mib = 0.0

            results.append(
                {
                    "tag": tag,
                    "volume_shape": [z, h, w],
                    "volume_shape_str": f"{z}x{h}x{w}",
                    "architecture_mode": "spatial_fold" if use_sf else "native",
                    "spatial_fold": bool(use_sf),
                    "grad_checkpointing": bool(grad_ckpt),
                    "batch_size": 1,
                    "amp_dtype": str(amp_dtype).replace("torch.", ""),
                    "status": "fit",
                    "exceeds_24gb_vram": bool(peak_mib > 24576.0),
                    "peak_vram_mib": peak_mib,
                    "peak_vram_gib": round(peak_mib / 1024.0, 3),
                    "peak_reserved_mib": reserved_mib,
                    "step_elapsed_s": round(float(time.perf_counter() - t0), 3),
                    "loss_value": round(float(loss.detach().item()), 6),
                }
            )
            del loss_dict, loss, z_coords
        except RuntimeError as exc:
            if is_cuda and _is_oom(exc):
                peak_mib = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2)
                reserved_mib = round(float(torch.cuda.max_memory_reserved(device)) / (1024.0**2), 2)
                results.append(
                    {
                        "tag": tag,
                        "volume_shape": [z, h, w],
                        "volume_shape_str": f"{z}x{h}x{w}",
                        "architecture_mode": "spatial_fold" if use_sf else "native",
                        "spatial_fold": bool(use_sf),
                        "grad_checkpointing": bool(grad_ckpt),
                        "batch_size": 1,
                        "amp_dtype": str(amp_dtype).replace("torch.", ""),
                        "status": "oom",
                        "exceeds_24gb_vram": True,
                        "peak_vram_mib": peak_mib,
                        "peak_vram_gib": round(peak_mib / 1024.0, 3),
                        "peak_reserved_mib": reserved_mib,
                        "oom_error": str(exc).splitlines()[0][:240],
                    }
                )
            else:
                raise
        finally:
            del model, optimizer, vol_y, vol_x, psf
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()

    return results


def _time_single_config(
    fn: Callable[[], torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_autocast: bool,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    is_cuda = device.type == "cuda"
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    latencies_s: list[float] = []
    output_finite = True
    output_shape: list[int] = []

    try:
        with torch.inference_mode():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                for _ in range(max(0, int(warmup))):
                    out_w = fn()
                    del out_w
                if is_cuda:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)

                for _ in range(max(1, int(repeats))):
                    if is_cuda:
                        ev_start = torch.cuda.Event(enable_timing=True)
                        ev_end = torch.cuda.Event(enable_timing=True)
                        ev_start.record()
                        out = fn()
                        ev_end.record()
                        torch.cuda.synchronize(device)
                        elapsed_s = float(ev_start.elapsed_time(ev_end)) / 1000.0
                    else:
                        t0 = time.perf_counter()
                        out = fn()
                        elapsed_s = float(time.perf_counter() - t0)

                    latencies_s.append(elapsed_s)
                    output_shape = [int(d) for d in out.shape]
                    if not bool(torch.isfinite(out).all().item()):
                        output_finite = False
                    del out

        peak_vram_mib = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2) if is_cuda else 0.0
        )
        peak_reserved_mib = (
            round(float(torch.cuda.max_memory_reserved(device)) / (1024.0**2), 2) if is_cuda else 0.0
        )
        mean_s = float(statistics.mean(latencies_s))
        std_s = float(statistics.stdev(latencies_s)) if len(latencies_s) > 1 else 0.0

        if not output_finite or not math.isfinite(mean_s) or mean_s <= 0.0:
            raise FloatingPointError("Non-finite output or invalid timing encountered.")

        return {
            "status": "ok",
            "latency_mean_s": round(mean_s, 6),
            "latency_std_s": round(std_s, 6),
            "latency_min_s": round(float(min(latencies_s)), 6),
            "latency_max_s": round(float(max(latencies_s)), 6),
            "throughput_vol_per_min": round(60.0 / max(mean_s, 1e-9), 3),
            "peak_vram_mib": peak_vram_mib,
            "peak_vram_gib": round(peak_vram_mib / 1024.0, 3),
            "peak_reserved_mib": peak_reserved_mib,
            "process_rss_mib": _get_process_rss_mib(),
            "fits_24gb_vram": bool(peak_vram_mib <= 24576.0),
            "output_finite": True,
            "output_shape": output_shape,
            "warmup_runs": int(warmup),
            "timed_runs": int(repeats),
        }
    except RuntimeError as exc:
        if is_cuda and _is_oom(exc):
            gc.collect()
            torch.cuda.empty_cache()
            return {
                "status": "oom",
                "error": str(exc)[:240],
                "latency_mean_s": None,
                "latency_std_s": None,
                "peak_vram_mib": round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2),
                "fits_24gb_vram": False,
                "output_finite": False,
            }
        raise


def run_benchmark_suite(
    models: list[str],
    shapes: list[tuple[int, int, int]],
    n_ode_list: list[int],
    k_list: list[int],
    device_arg: str = "auto",
    dtype_arg: str = "auto",
    preset: str = "base",
    traj_batch_size: int = 1,
    warmup: int = 2,
    repeats: int = 5,
    seed: int = 1001,
    dry_run: bool = False,
    include_x0: bool = False,
    xy_tile_fallback: bool = False,
    probe_train_oom: bool = False,
    train_probe_dtype: str = "bf16",
    vram_cap_fraction: float | None = None,
) -> dict[str, Any]:
    """Run the full single-GPU inference benchmark sweep and optional training VRAM probe."""
    set_seed(seed)
    device, amp_dtype, use_autocast = _resolve_device_and_dtype(device_arg, dtype_arg)

    applied_vram_cap: float | None = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu_name = str(props.name)
        total_vram_mib = round(float(props.total_memory) / (1024.0**2), 2)
        compute_cap = f"{props.major}.{props.minor}"
        torch.backends.cudnn.benchmark = True
        cap_use = vram_cap_fraction
        if cap_use is None and sys.platform.startswith("win"):
            cap_use = 0.99
        if cap_use is not None and 0.0 < float(cap_use) <= 1.0:
            dev_idx = 0 if device.index is None else int(device.index)
            torch.cuda.set_per_process_memory_fraction(float(cap_use), device=dev_idx)
            applied_vram_cap = float(cap_use)
    elif device.type == "mps":
        gpu_name = "Apple Silicon MPS"
        total_vram_mib = 0.0
        compute_cap = "mps"
    else:
        gpu_name = "CPU"
        total_vram_mib = 0.0
        compute_cap = "cpu"

    silent_env = check_silent_gpu_environment() if device.type == "cuda" else {
        "nvidia_smi_available": False,
        "silent_compute_environment": True,
        "competing_compute_processes": [],
    }

    train_probes: list[dict[str, Any]] = []
    if probe_train_oom:
        _, probe_dt, _ = _resolve_device_and_dtype(
            device_arg, train_probe_dtype if device.type == "cuda" else "fp32"
        )
        train_probes = probe_training_memory(
            device=device,
            preset=preset,
            amp_dtype=probe_dt,
            seed=seed,
            dry_run=dry_run,
        )

    records: list[dict[str, Any]] = []
    for model_name in models:
        m_key = model_name.strip().lower()
        if m_key in ("axialflow3d", "axialflow-3d", "axialflow3d_native"):
            use_sf = False
            disp_name = "AxialFlow-3D (Native)"
            canon_key = "axialflow3d_native"
        elif m_key in ("axialflow3d_spatial_fold", "spatial_fold"):
            use_sf = True
            disp_name = "AxialFlow-3D (Spatial-Folded)"
            canon_key = "axialflow3d_spatial_fold"
        else:
            raise ValueError(
                f"Unsupported model '{model_name}'; expected 'axialflow3d' or 'axialflow3d_spatial_fold'."
            )

        model = build_axialflow3d(preset=preset, spatial_fold=use_sf).to(device=device).eval()
        param_counts = count_parameters(model)

        for shape in shapes:
            vol, psf = _make_benchmark_volume(shape, device=device, seed=seed)
            z, h, w = shape
            z_coords = torch.linspace(0.0, 1.0, steps=z, device=device, dtype=torch.float32)

            if include_x0:
                def _run_x0() -> torch.Tensor:
                    return model.forward_deterministic(vol, z_coords=z_coords)

                res_x0 = _time_single_config(
                    _run_x0, device, amp_dtype, use_autocast, warmup=warmup, repeats=repeats
                )
                records.append(
                    {
                        "model": disp_name,
                        "model_key": canon_key,
                        "architecture_mode": "spatial_fold" if use_sf else "native",
                        "inference_mode": "full_fov",
                        "preset": preset,
                        "params_total": param_counts["total"],
                        "volume_shape": [z, h, w],
                        "volume_shape_str": f"{z}x{h}x{w}",
                        "n_ode": 0,
                        "k_trajectories": 0,
                        "traj_batch_size": 0,
                        "dtype": str(amp_dtype).replace("torch.", ""),
                        **res_x0,
                    }
                )

            for n_ode in n_ode_list:
                for k_traj in k_list:
                    gen = torch.Generator(device="cpu").manual_seed(seed + n_ode * 100 + k_traj)

                    def _run_af(_n: int = n_ode, _k: int = k_traj, _g: torch.Generator = gen) -> torch.Tensor:
                        out = model.sample(
                            vol,
                            psf=psf,
                            num_steps=_n,
                            num_trajectories=_k,
                            z_coords=z_coords,
                            traj_batch_size=min(_k, max(1, int(traj_batch_size))),
                            generator=_g,
                        )
                        return out["x_hat"]

                    res = _time_single_config(
                        _run_af, device, amp_dtype, use_autocast, warmup=warmup, repeats=repeats
                    )
                    records.append(
                        {
                            "model": disp_name,
                            "model_key": canon_key,
                            "architecture_mode": "spatial_fold" if use_sf else "native",
                            "inference_mode": "full_fov",
                            "preset": preset,
                            "params_total": param_counts["total"],
                            "volume_shape": [z, h, w],
                            "volume_shape_str": f"{z}x{h}x{w}",
                            "n_ode": int(n_ode),
                            "k_trajectories": int(k_traj),
                            "traj_batch_size": int(min(k_traj, max(1, int(traj_batch_size)))),
                            "dtype": str(amp_dtype).replace("torch.", ""),
                            **res,
                        }
                    )

                    if xy_tile_fallback and res.get("status") == "oom" and (h > 256 or w > 256):
                        tile_hw = min(256, h, w)
                        ov_hw = 32 if tile_hw >= 128 else 8

                        class _AFSampleWrap(nn.Module):
                            def __init__(self, inner: nn.Module, _psf: torch.Tensor, _zc: torch.Tensor, _n: int, _k: int) -> None:
                                super().__init__()
                                self.inner = inner
                                self._psf = _psf
                                self._zc = _zc
                                self._n = _n
                                self._k = _k

                            def forward(self, patch: torch.Tensor) -> torch.Tensor:
                                g_t = torch.Generator(device="cpu").manual_seed(seed + self._n * 100 + self._k)
                                return self.inner.sample(  # type: ignore[operator]
                                    patch,
                                    psf=self._psf,
                                    num_steps=self._n,
                                    num_trajectories=self._k,
                                    z_coords=self._zc,
                                    traj_batch_size=1,
                                    generator=g_t,
                                )["x_hat"]

                        wrap = _AFSampleWrap(model, psf, z_coords, n_ode, k_traj)

                        def _run_af_tiled(_w: nn.Module = wrap) -> torch.Tensor:
                            return tiled_infer_3d(
                                _w,
                                vol,
                                patch_size=(z, tile_hw, tile_hw),
                                overlap=(0, ov_hw, ov_hw),
                                blend="hann",
                                batch_size=1,
                            )

                        res_tile = _time_single_config(
                            _run_af_tiled,
                            device,
                            amp_dtype,
                            use_autocast,
                            warmup=min(1, warmup),
                            repeats=min(3, repeats),
                        )
                        records.append(
                            {
                                "model": disp_name,
                                "model_key": canon_key,
                                "architecture_mode": "spatial_fold" if use_sf else "native",
                                "inference_mode": "full_z_xy_tiled_hann",
                                "tile_patch": [z, tile_hw, tile_hw],
                                "tile_overlap": [0, ov_hw, ov_hw],
                                "preset": preset,
                                "params_total": param_counts["total"],
                                "volume_shape": [z, h, w],
                                "volume_shape_str": f"{z}x{h}x{w}",
                                "n_ode": int(n_ode),
                                "k_trajectories": int(k_traj),
                                "traj_batch_size": 1,
                                "dtype": str(amp_dtype).replace("torch.", ""),
                                **res_tile,
                            }
                        )

            del vol, psf
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ok_cnt = sum(1 for r in records if r.get("status") == "ok")
    return {
        "schema_version": "1.0",
        "benchmark_type": "single_gpu_fp16_inference_and_memory",
        "dry_run": bool(dry_run),
        "timestamp_utc": _utc_now_iso(),
        "seed": int(seed),
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": str(device),
            "gpu_name": gpu_name,
            "total_vram_mib": total_vram_mib,
            "compute_capability": compute_cap,
            "amp_dtype": str(amp_dtype).replace("torch.", ""),
            "autocast_enabled": bool(use_autocast),
            "physical_vram_cap_fraction": applied_vram_cap,
            "silent_gpu_check": silent_env,
        },
        "summary": {
            "total_configs": len(records),
            "passed_configs": ok_cnt,
            "failed_or_oom_configs": len(records) - ok_cnt,
            "all_finite": all(bool(r.get("output_finite", False)) for r in records if r.get("status") == "ok"),
            "train_memory_probes_total": len(train_probes),
            "train_memory_probes_oom": sum(1 for p in train_probes if p.get("status") == "oom"),
            "train_memory_probes_fit": sum(1 for p in train_probes if p.get("status") == "fit"),
        },
        "train_memory_probes": train_probes,
        "benchmarks": records,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Single-GPU FP16 inference and training VRAM benchmarker for AxialFlow-3D."
    )
    ap.add_argument(
        "--models",
        type=str,
        default="axialflow3d_spatial_fold,axialflow3d_native",
        help="Comma-separated models: axialflow3d_spatial_fold, axialflow3d_native",
    )
    ap.add_argument(
        "--shapes",
        type=str,
        default=None,
        help="Comma-separated 3D shapes ZxHxW (default: '64x384x384,64x512x512'; dry-run: '8x16x16')",
    )
    ap.add_argument("--n-ode", type=str, default="4", help="Comma-separated ODE step counts")
    ap.add_argument("--k-trajs", type=str, default="1,4,8", help="Comma-separated trajectory counts K")
    ap.add_argument("--traj-batch-size", type=int, default=1, help="Trajectory micro-batch size")
    ap.add_argument("--preset", type=str, default=None, choices=["tiny", "base", "large"])
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--dtype", type=str, default="auto", help="auto | fp16 | bf16 | fp32")
    ap.add_argument("--warmup", type=int, default=None, help="Warmup iterations")
    ap.add_argument("--repeats", type=int, default=None, help="Timed repeat runs")
    ap.add_argument("--seed", type=int, default=1001, help="Random seed")
    ap.add_argument("--dry-run", action="store_true", help="Fast synthetic verification mode")
    ap.add_argument("--include-x0", action="store_true", help="Also time deterministic x0_hat")
    ap.add_argument("--xy-tile-fallback", action="store_true", help="Fallback to full-Z XY Hann tiling on OOM")
    ap.add_argument("--probe-train-oom", action="store_true", help="Run 1-step training VRAM probes")
    ap.add_argument("--train-probe-dtype", type=str, default="bf16", help="bf16 | fp16 | fp32")
    ap.add_argument("--vram-cap-fraction", type=float, default=None, help="Optional CUDA VRAM cap fraction")
    ap.add_argument("--output", type=str, default=None, help="Optional output JSON report path")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.dry_run:
        shapes_str = args.shapes or "8x16x16"
        preset = args.preset or "tiny"
        warmup = 1 if args.warmup is None else int(args.warmup)
        repeats = 1 if args.repeats is None else int(args.repeats)
        n_ode_list = parse_int_list(args.n_ode) if args.n_ode else [2]
        k_list = [1, 2] if args.k_trajs == "1,4,8" else parse_int_list(args.k_trajs)
    else:
        shapes_str = args.shapes or "64x384x384,64x512x512"
        preset = args.preset or "base"
        warmup = 2 if args.warmup is None else int(args.warmup)
        repeats = 5 if args.repeats is None else int(args.repeats)
        n_ode_list = parse_int_list(args.n_ode)
        k_list = parse_int_list(args.k_trajs)

    shapes = [parse_shape_spec(s) for s in shapes_str.split(",") if s.strip()]
    report = run_benchmark_suite(
        models=models,
        shapes=shapes,
        n_ode_list=n_ode_list,
        k_list=k_list,
        device_arg=args.device,
        dtype_arg=args.dtype,
        preset=preset,
        traj_batch_size=args.traj_batch_size,
        warmup=warmup,
        repeats=repeats,
        seed=args.seed,
        dry_run=bool(args.dry_run),
        include_x0=bool(args.include_x0),
        xy_tile_fallback=bool(args.xy_tile_fallback),
        probe_train_oom=bool(args.probe_train_oom),
        train_probe_dtype=args.train_probe_dtype,
        vram_cap_fraction=args.vram_cap_fraction,
    )

    text = json.dumps(report, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["summary"]["passed_configs"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
