#!/usr/bin/env python3
"""Zero-external-data 3D synthetic end-to-end demo for AxialFlow-3D.

Executes in <15 seconds on CPU or Apple Silicon MPS:
  1. Synthesizes 3D fluorescence volumes degraded by an anisotropic 3D PSF and
     depth-attenuated Beer-Lambert Poisson-Gaussian noise.
  2. Performs Stage-1 joint deterministic + residual flow training steps and a
     Stage-2 frozen-anchor stationary residual flow polish step.
  3. Runs 4-step 3D OTF-projected residual flow ODE sampling (K=4 trajectories)
     to produce the posterior mean volume and physics-calibrated 3D uncertainty.
  4. Reports 3D PSNR, 3D SSIM, orthogonal XY/XZ/YZ SSIM, depth-stratified PSNR,
     3D FRC resolution (nm), 3D SQUIRREL (RSP/RSE), and 3D UQ calibration metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings(
    "ignore",
    message="An output with one or more elements was resized",
    category=UserWarning,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from axialflow3d.data import SyntheticMicroscopy3DDataset
from axialflow3d.engine import build_optimizer, calibrate_uncertainty_weights, set_seed
from axialflow3d.metrics import compute_all_metrics_3d
from axialflow3d.models import AxialFlow3D, AxialFlow3DConfig, count_parameters


def _parse_shape(spec: str) -> tuple[int, int, int]:
    parts = [int(tok.strip()) for tok in spec.lower().replace("*", "x").split("x") if tok.strip()]
    if len(parts) != 3 or any(v <= 0 for v in parts):
        raise ValueError(f"Expected 'ZxHxW' positive 3D shape, got {spec!r}")
    return (parts[0], parts[1], parts[2])


def _resolve_device(device_arg: str) -> torch.device:
    arg = device_arg.strip().lower()
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda:0")
    if arg == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if arg == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {device_arg!r}; expected auto, cpu, mps, or cuda.")


def build_demo_model(
    spatial_fold: bool = False,
    foundation_prior_fusion: bool = False,
) -> AxialFlow3D:
    """Build a compact AxialFlow-3D instance preserving every architectural module."""
    cfg = AxialFlow3DConfig(
        base_channels=8,
        channel_mults=(1, 2),
        encoder_blocks=(1, 1),
        decoder_blocks=(1,),
        bottleneck_blocks=1,
        axial_downsample_stages=(False,),
        use_z_film=True,
        use_axial_attn=True,
        use_axial_ms_conv=True,
        use_fno_3d=True,
        use_residual_flow=True,
        use_otf_projection=True,
        spatial_fold=bool(spatial_fold),
        foundation_prior_fusion=bool(foundation_prior_fusion),
        z_embed_dim=16,
        time_embed_dim=16,
        axial_attn_heads=2,
        fno_modes_z=4,
        fno_modes_xy=4,
        flow_channels=8,
        flow_channel_mults=(1, 2),
        flow_blocks_per_level=1,
    )
    return AxialFlow3D(cfg)


def run_synthetic_demo(
    volume_shape: tuple[int, int, int] = (12, 32, 32),
    device_arg: str = "auto",
    spatial_fold: bool = False,
    foundation_prior_fusion: bool = False,
    num_steps: int = 4,
    num_trajectories: int = 4,
    train_steps: int = 2,
    seed: int = 1001,
) -> dict[str, object]:
    """Run full synthetic 3D training, OTF-projected residual flow sampling, UQ, and metrics."""
    t_start = time.perf_counter()
    set_seed(seed)
    device = _resolve_device(device_arg)

    ds = SyntheticMicroscopy3DDataset(
        num_samples=2,
        volume_shape=volume_shape,
        psf_shape=(7, 7, 7),
        sigma_z=2.0,
        sigma_xy=1.0,
        photon_scale=80.0,
        read_sigma=0.02,
        seed=seed,
    )
    train_item = ds[0]
    val_item = ds[1]

    y_tr = train_item["y"].unsqueeze(0).to(device)
    x_tr = train_item["x_gt"].unsqueeze(0).to(device)
    psf = train_item["psf"].to(device)
    z_coords = train_item["z_coords"].to(device)

    y_val = val_item["y"].unsqueeze(0).to(device)
    x_val = val_item["x_gt"].unsqueeze(0).to(device)

    ext_prior_tr = (
        torch.clamp(0.75 * x_tr + 0.25 * y_tr, 0.0, 1.5) if foundation_prior_fusion else None
    )
    ext_prior_val = (
        torch.clamp(0.75 * x_val + 0.25 * y_val, 0.0, 1.5) if foundation_prior_fusion else None
    )

    model = build_demo_model(
        spatial_fold=spatial_fold,
        foundation_prior_fusion=foundation_prior_fusion,
    ).to(device)
    params = count_parameters(model)

    # 1. Stage-1 joint deterministic + residual flow training steps
    model.train()
    opt = build_optimizer(model, lr=1e-3, device_type=device.type)
    stage1_losses: list[float] = []
    for _ in range(max(1, int(train_steps))):
        opt.zero_grad(set_to_none=True)
        loss_dict = model.compute_training_loss(
            y_tr,
            x_tr,
            psf=psf,
            z_coords=z_coords,
            external_prior=ext_prior_tr,
        )
        loss = loss_dict["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stage1_losses.append(round(float(loss.detach().item()), 6))

    # 2. Stage-2 frozen-anchor stationary residual flow polish step
    with torch.no_grad():
        x0_tr = model.forward_deterministic(y_tr, z_coords=z_coords, external_prior=ext_prior_tr)
        res_std = float((x_tr.float() - x0_tr.float()).std(unbiased=False).item())
    model.lock_residual_scale_ema(res_std)
    model.freeze_backbone_for_flow_polish()
    opt_s2 = build_optimizer(model, lr=1e-3, device_type=device.type)
    opt_s2.zero_grad(set_to_none=True)
    s2_dict = model.compute_flow_polish_loss(
        y_tr,
        x_tr,
        psf=psf,
        z_coords=z_coords,
        external_prior=ext_prior_tr,
    )
    s2_dict["loss"].backward()
    opt_s2.step()
    stage2_loss = round(float(s2_dict["loss"].detach().item()), 6)
    model.unfreeze_all()

    # 3. 4-step OTF-projected residual flow sampling + 3D uncertainty calibration
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed + 7)
    sample_out = model.sample(
        y_val,
        psf=psf,
        num_steps=num_steps,
        num_trajectories=num_trajectories,
        otf_lam=0.2,
        poisson_gate=True,
        z_coords=z_coords,
        external_prior=ext_prior_val,
        traj_batch_size=min(2, max(1, num_trajectories)),
        generator=gen,
    )

    uq_cal = calibrate_uncertainty_weights(sample_out, x_val, objective="nll", seed=seed)

    # 4. Full 3D optical and UQ metric report (computed on CPU float32 for cross-backend determinism)
    metrics = compute_all_metrics_3d(
        pred=sample_out["x_hat"].cpu(),
        target=x_val.cpu(),
        obs=y_val.cpu(),
        psf=psf.cpu(),
        uncertainty=uq_cal["uncertainty"].cpu(),
        voxel_size_nm=(100.0, 100.0, 300.0),
    )

    elapsed_sec = round(time.perf_counter() - t_start, 3)
    return {
        "mode": "synthetic",
        "device": str(device),
        "volume_shape": list(volume_shape),
        "spatial_fold": bool(spatial_fold),
        "foundation_prior_fusion": bool(foundation_prior_fusion),
        "num_steps": int(num_steps),
        "num_trajectories": int(num_trajectories),
        "params": params,
        "stage1_losses": stage1_losses,
        "stage2_flow_polish_loss": stage2_loss,
        "calibrated_uq_weights": [round(float(w), 6) for w in uq_cal["weights"]],
        "metrics": {k: round(float(v), 5) for k, v in metrics.items()},
        "elapsed_sec": elapsed_sec,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Zero-external-data 3D synthetic end-to-end demo for AxialFlow-3D."
    )
    ap.add_argument(
        "--synthetic",
        action="store_true",
        help="Run zero-external-data synthetic 3D fluorescence pipeline (default mode).",
    )
    ap.add_argument(
        "--shape",
        type=str,
        default="12x32x32",
        help="Synthetic 3D volume shape ZxHxW (default: 12x32x32).",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Execution device (default: auto).",
    )
    ap.add_argument(
        "--spatial-fold",
        action="store_true",
        help="Enable lateral 2x2 spatial folding preserving full axial Z resolution.",
    )
    ap.add_argument(
        "--foundation-prior-fusion",
        action="store_true",
        help="Enable depth-aware 3D foundation-prior fusion head.",
    )
    ap.add_argument("--num-steps", type=int, default=4, help="Residual flow ODE steps (default: 4).")
    ap.add_argument("--num-trajectories", type=int, default=4, help="Posterior trajectories K (default: 4).")
    ap.add_argument("--train-steps", type=int, default=2, help="Stage-1 optimization steps (default: 2).")
    ap.add_argument("--seed", type=int, default=1001, help="Random seed (default: 1001).")
    ap.add_argument("--output", type=str, default=None, help="Optional JSON report output path.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    shape = _parse_shape(args.shape)
    report = run_synthetic_demo(
        volume_shape=shape,
        device_arg=args.device,
        spatial_fold=args.spatial_fold,
        foundation_prior_fusion=args.foundation_prior_fusion,
        num_steps=args.num_steps,
        num_trajectories=args.num_trajectories,
        train_steps=args.train_steps,
        seed=args.seed,
    )
    text = json.dumps(report, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
