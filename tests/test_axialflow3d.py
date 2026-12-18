"""Unit and integration tests for AxialFlow-3D architecture, sampling, training, configs, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from axialflow3d.data import SyntheticMicroscopy3DDataset
from axialflow3d.engine import (
    TrainConfig,
    Trainer3D,
    capture_best_state,
    load_best_state,
    probe_vram_and_tune_batch,
    set_seed,
    tiled_infer_3d,
)
from axialflow3d.models import AxialFlow3D, AxialFlow3DConfig, build_axialflow3d, count_parameters
from axialflow3d.physics import make_gaussian_psf_3d

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_SEED = 1001


def _tiny_cfg(**overrides) -> AxialFlow3DConfig:
    base = dict(
        base_channels=8,
        channel_mults=(1, 2, 2),
        encoder_blocks=(1, 1, 1),
        decoder_blocks=(1, 1),
        bottleneck_blocks=1,
        axial_attn_heads=2,
        fno_modes_z=4,
        fno_modes_xy=4,
        flow_channels=8,
        flow_channel_mults=(1, 2),
        flow_blocks_per_level=1,
        z_embed_dim=16,
        time_embed_dim=16,
    )
    base.update(overrides)
    return AxialFlow3DConfig(**base)


def _make_pair(shape: tuple[int, int, int] = (12, 32, 32), seed: int = TEST_SEED):
    g = torch.Generator(device="cpu").manual_seed(seed)
    z, h, w = shape
    x_gt = torch.rand((1, 1, z, h, w), generator=g, dtype=torch.float32)
    y = torch.clamp(x_gt + 0.08 * torch.randn((1, 1, z, h, w), generator=g), 0.0, 1.0)
    z_coords = torch.linspace(0.0, 1.0, steps=z, dtype=torch.float32)
    psf = make_gaussian_psf_3d(shape=(7, 7, 7), sigma_z=1.8, sigma_xy=1.0)
    return y, x_gt, z_coords, psf


@pytest.mark.parametrize(
    "case_name,overrides,with_prior",
    [
        ("full_default", {}, False),
        ("no_z_film", {"use_z_film": False}, False),
        ("no_axial_attn", {"use_axial_attn": False}, False),
        ("no_axial_ms_conv", {"use_axial_ms_conv": False}, False),
        ("no_fno_3d", {"use_fno_3d": False}, False),
        ("no_residual_flow", {"use_residual_flow": False}, False),
        ("spatial_fold", {"spatial_fold": True}, False),
        ("grad_checkpointing", {"grad_checkpointing": True}, False),
        ("foundation_prior_fusion", {"foundation_prior_fusion": True}, True),
        (
            "spatial_fold_gradckpt_fusion",
            {"spatial_fold": True, "grad_checkpointing": True, "foundation_prior_fusion": True},
            True,
        ),
    ],
)
def test_axialflow3d_forward_backward_all_configurations(
    case_name: str, overrides: dict, with_prior: bool
) -> None:
    """Verify forward and backward passes produce finite losses and gradients across all switches."""
    set_seed(TEST_SEED)
    y, x_gt, z_coords, psf = _make_pair((12, 32, 32), seed=TEST_SEED)
    ext_prior = torch.clamp(x_gt + 0.03 * torch.randn_like(x_gt), 0.0, 1.0) if with_prior else None
    depth_weights = torch.linspace(1.0, 2.0, steps=12)

    model = AxialFlow3D(_tiny_cfg(**overrides))
    model.train()
    loss_dict = model.compute_training_loss(
        y,
        x_gt,
        psf=psf,
        z_coords=z_coords,
        external_prior=ext_prior,
        depth_weights=depth_weights,
    )
    loss = loss_dict["loss"]
    assert torch.isfinite(loss), f"[{case_name}] non-finite loss"
    assert loss_dict["x0_hat"].shape == y.shape
    assert torch.isfinite(loss_dict["x0_hat"]).all()

    loss.backward()
    grad_count = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            grad_count += 1
            assert torch.isfinite(p.grad).all(), f"[{case_name}] non-finite grad in {name}"
    assert grad_count > 0


@pytest.mark.parametrize("vol_shape", [(8, 32, 32), (9, 26, 30)])
def test_spatial_fold_arbitrary_volume_shapes(vol_shape: tuple[int, int, int]) -> None:
    """Verify lateral 2x2 spatial folding handles arbitrary odd/non-divisible shapes cleanly."""
    set_seed(TEST_SEED)
    y, _, z_coords, _ = _make_pair(vol_shape, seed=TEST_SEED)
    model = AxialFlow3D(_tiny_cfg(spatial_fold=True)).eval()
    with torch.no_grad():
        out = model.forward_deterministic(y, z_coords=z_coords)
    assert out.shape == y.shape
    assert torch.isfinite(out).all()


def test_ode_sampling_k4_otf_projection_and_uq() -> None:
    """Verify 4-step OTF-projected ODE sampling, K=4 UQ outputs, and generator reproducibility."""
    set_seed(TEST_SEED)
    y, x_gt, z_coords, psf = _make_pair((12, 32, 32), seed=TEST_SEED)
    ext_prior = torch.clamp(x_gt + 0.02, 0.0, 1.0)
    model = AxialFlow3D(_tiny_cfg(foundation_prior_fusion=True)).eval()

    g1 = torch.Generator(device="cpu").manual_seed(TEST_SEED)
    out1 = model.sample(
        y,
        psf=psf,
        num_steps=4,
        num_trajectories=4,
        otf_lam=0.2,
        poisson_gate=True,
        z_coords=z_coords,
        external_prior=ext_prior,
        traj_batch_size=2,
        generator=g1,
    )
    expected_keys = {"x_hat", "x0_hat", "traj_var", "otf_residual", "pg_sigma", "uncertainty"}
    assert expected_keys.issubset(out1.keys())
    for k in expected_keys:
        assert out1[k].shape == y.shape
        assert torch.isfinite(out1[k]).all()
    assert float(out1["traj_var"].min().item()) >= 0.0
    assert float(out1["otf_residual"].min().item()) >= 0.0
    assert float(out1["pg_sigma"].min().item()) > 0.0

    g2 = torch.Generator(device="cpu").manual_seed(TEST_SEED)
    out2 = model.sample(
        y,
        psf=psf,
        num_steps=4,
        num_trajectories=4,
        otf_lam=0.2,
        poisson_gate=True,
        z_coords=z_coords,
        external_prior=ext_prior,
        traj_batch_size=2,
        generator=g2,
    )
    assert torch.max(torch.abs(out1["x_hat"] - out2["x_hat"])).item() == 0.0

    det_model = AxialFlow3D(_tiny_cfg(use_residual_flow=False)).eval()
    det_out = det_model.sample(y, psf=psf, num_steps=4, num_trajectories=4)
    assert torch.isfinite(det_out["x_hat"]).all()
    assert float(det_out["traj_var"].max().item()) == 0.0


def test_foundation_prior_fusion_changes_output_and_receives_grads() -> None:
    """Verify depth-aware foundation-prior fusion head actively modulates output and trains cleanly."""
    set_seed(TEST_SEED)
    y, x_gt, z_coords, psf = _make_pair((10, 32, 32), seed=TEST_SEED)
    prior_a = torch.zeros_like(y)
    prior_b = torch.ones_like(y)

    model = AxialFlow3D(_tiny_cfg(foundation_prior_fusion=True))
    model.eval()
    with torch.no_grad():
        out_a = model(y, z_coords=z_coords, external_prior=prior_a)
        out_b = model(y, z_coords=z_coords, external_prior=prior_b)
    assert float(torch.max(torch.abs(out_a - out_b)).item()) > 0.1

    model.train()
    loss = model.compute_training_loss(y, x_gt, psf=psf, z_coords=z_coords, external_prior=prior_b)["loss"]
    loss.backward()
    assert model.prior_fusion is not None
    assert model.prior_fusion.gate_head.weight.grad is not None
    assert torch.isfinite(model.prior_fusion.gate_head.weight.grad).all()


def test_trainer_best_state_zero_drift_and_resume(tmp_path: Path) -> None:
    """Verify exact zero-drift best_state reload and atomic checkpoint resume."""
    set_seed(TEST_SEED)
    vol_shape = (8, 32, 32)
    ds_tr = SyntheticMicroscopy3DDataset(num_samples=2, volume_shape=vol_shape, seed=TEST_SEED)
    ds_va = SyntheticMicroscopy3DDataset(num_samples=1, volume_shape=vol_shape, seed=TEST_SEED + 5)

    # Zero-drift best_state test
    model = AxialFlow3D(_tiny_cfg())
    model.register_buffer("custom_scale_buf", torch.tensor(1.5))
    model.eval()
    y_sample = ds_va[0]["y"].unsqueeze(0)
    with torch.no_grad():
        ref_out = model.forward_deterministic(y_sample)
    best = capture_best_state(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05)
        model.custom_scale_buf.fill_(9.0)
    load_best_state(model, best)
    assert float(model.custom_scale_buf.item()) == 1.5
    with torch.no_grad():
        reloaded_out = model.forward_deterministic(y_sample)
    assert float(torch.max(torch.abs(ref_out - reloaded_out)).item()) == 0.0

    # VRAM probe + Trainer3D 1-epoch -> resume 2-epoch + Stage-2 flow polish
    probe_res = probe_vram_and_tune_batch(
        model, volume_shape=vol_shape, initial_batch_size=1, use_amp=False, device="cpu"
    )
    assert probe_res["probe_status"] == "ok_cpu"

    run_dir = tmp_path / "run_resume"
    cfg1 = TrainConfig(
        output_dir=str(run_dir),
        volume_shape=vol_shape,
        epochs=1,
        batch_size=1,
        use_amp=False,
        amp_dtype="float32",
        prefer_cuda=False,
        seed=TEST_SEED,
    )
    t1 = Trainer3D(AxialFlow3D(_tiny_cfg()), cfg1, psf=ds_tr.psf)
    r1 = t1.fit(ds_tr, ds_va)
    assert r1["status"] == "completed"
    assert (run_dir / "checkpoint_latest.pt").exists()
    assert (run_dir / "checkpoint_best.pt").exists()

    cfg2 = TrainConfig(
        output_dir=str(run_dir),
        volume_shape=vol_shape,
        epochs=2,
        stage2_flow_epochs=1,
        stage2_val_steps=2,
        stage2_val_k=2,
        batch_size=1,
        use_amp=False,
        amp_dtype="float32",
        prefer_cuda=False,
        resume=True,
        seed=TEST_SEED,
    )
    t2 = Trainer3D(AxialFlow3D(_tiny_cfg()), cfg2, psf=ds_tr.psf)
    r2 = t2.fit(ds_tr, ds_va)
    assert r2["status"] == "completed"
    assert len(r2["history"]) == 3  # 2 Stage-1 epochs + 1 Stage-2 flow polish epoch


def test_tiled_infer_3d_hann_and_hard_stitch() -> None:
    """Verify full-Z lateral Hann and hard tiled inference preserve volume shapes cleanly."""
    y = torch.rand((1, 1, 8, 40, 40), generator=torch.Generator().manual_seed(TEST_SEED))
    identity = torch.nn.Identity()
    out_hann = tiled_infer_3d(identity, y, patch_size=(8, 24, 24), overlap=(0, 8, 8), blend="hann")
    out_none = tiled_infer_3d(identity, y, patch_size=(8, 24, 24), overlap=(0, 8, 8), blend="none")
    assert out_hann.shape == y.shape and out_none.shape == y.shape
    assert float(torch.max(torch.abs(out_hann - y)).item()) < 1e-5
    assert float(torch.max(torch.abs(out_none - y)).item()) < 1e-5


def test_yaml_configs_valid_and_model_presets() -> None:
    """Verify all 6 YAML experiment configs load cleanly and instantiate valid presets."""
    cfg_dir = REPO_ROOT / "configs"
    expected_configs = {
        "isotropic_liver.yaml",
        "planaria_c3.yaml",
        "tribolium_c3_foundation_prior_fusion.yaml",
        "biotisr_3d_sim.yaml",
        "isotropic_retina_self_supervised.yaml",
        "ctc_3d_segmentation.yaml",
    }
    found = {p.name for p in cfg_dir.glob("*.yaml")}
    assert expected_configs.issubset(found)

    for name in sorted(expected_configs):
        payload = yaml.safe_load((cfg_dir / name).read_text(encoding="utf-8"))
        assert "dataset" in payload and "model" in payload and "training" in payload
        assert isinstance(payload["training"]["seeds"], list) and len(payload["training"]["seeds"]) >= 1

    m_tiny = build_axialflow3d("tiny")
    assert count_parameters(m_tiny)["total"] > 0


def test_cli_synthetic_demo_and_benchmark_dry_run(tmp_path: Path) -> None:
    """End-to-end CLI smoke tests for --synthetic demo and CPU dry-run VRAM benchmark."""
    demo_out = tmp_path / "demo_report.json"
    proc_demo = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "demo_synthetic.py"),
            "--synthetic",
            "--device",
            "cpu",
            "--shape",
            "8x24x24",
            "--num-steps",
            "4",
            "--num-trajectories",
            "2",
            "--train-steps",
            "1",
            "--output",
            str(demo_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    demo_data = json.loads(proc_demo.stdout)
    assert demo_data["mode"] == "synthetic"
    assert demo_data["elapsed_sec"] < 15.0
    assert "psnr_3d" in demo_data["metrics"]
    assert "frc_3d_res_1_7_nm" in demo_data["metrics"]
    assert "squirrel_rsp" in demo_data["metrics"]
    assert "ause_3d" in demo_data["metrics"]
    assert demo_out.exists()

    bench_out = tmp_path / "bench_report.json"
    proc_bench = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "benchmark_vram.py"),
            "--dry-run",
            "--device",
            "cpu",
            "--models",
            "axialflow3d_spatial_fold",
            "--include-x0",
            "--probe-train-oom",
            "--output",
            str(bench_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    bench_data = json.loads(proc_bench.stdout)
    assert bench_data["summary"]["passed_configs"] >= 2
    assert bench_data["summary"]["all_finite"] is True
    assert bench_data["summary"]["train_memory_probes_total"] == 2
    assert bench_out.exists()
