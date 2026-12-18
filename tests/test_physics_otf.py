"""Unit tests for 3D optical physics operators, OTF conservation, and evaluation metrics."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from axialflow3d.data import make_synthetic_fluorescence_phantom
from axialflow3d.metrics import (
    boundary_seam_mae_3d,
    combine_uncertainty_3d,
    compute_all_metrics_3d,
    compute_ause_3d,
    compute_error_interception_auroc,
    compute_frc_3d,
    compute_gaussian_nll_3d,
    compute_squirrel_3d,
    compute_unsupervised_uncertainty_3d,
    fit_uncertainty_weights,
)
from axialflow3d.physics import (
    depth_attenuation_profile,
    estimate_poisson_gaussian_sigma,
    fft_convolve_3d,
    make_depth_varying_psf_bank,
    make_gaussian_psf_3d,
    normalize_psf_3d,
    proximal_otf_step_3d,
    psf_to_otf_3d,
    simulate_depth_poisson_gaussian,
)

TEST_SEED = 1001


def _spatial_conv3d_ref(x: torch.Tensor, psf: torch.Tensor, boundary: str) -> torch.Tensor:
    """Exact spatial F.conv3d reference for mathematical 3D convolution (flipped kernel)."""
    psf_5d = psf.unsqueeze(0).unsqueeze(0) if psf.ndim == 3 else psf
    kz, ky, kx = psf_5d.shape[-3:]
    cz, cy, cx = kz // 2, ky // 2, kx // 2
    pz_l, pz_r = kz - 1 - cz, cz
    py_l, py_r = ky - 1 - cy, cy
    px_l, px_r = kx - 1 - cx, cx
    x_pad = F.pad(x.float(), (px_l, px_r, py_l, py_r, pz_l, pz_r), mode=boundary)
    k_flip = psf_5d.float().flip((-3, -2, -1))
    return F.conv3d(x_pad, k_flip)


def test_psf_energy_normalization_and_depth_bank() -> None:
    """Verify PSF energy conservation (<1e-6), non-negativity, and monotonic depth broadening."""
    psf = make_gaussian_psf_3d(shape=(15, 15, 15), sigma_z=2.5, sigma_xy=1.2)
    assert psf.shape == (15, 15, 15)
    assert float(psf.min().item()) >= 0.0
    assert abs(float(psf.sum().item()) - 1.0) <= 1e-6

    coords = torch.arange(15, dtype=torch.float32) - 7.0
    var_z = float((psf.sum(dim=(1, 2)) * (coords**2)).sum().item())
    var_x = float((psf.sum(dim=(0, 1)) * (coords**2)).sum().item())
    assert var_z > 2.0 * var_x

    raw = torch.randn((1, 1, 6, 8, 8), generator=torch.Generator().manual_seed(TEST_SEED))
    normed = normalize_psf_3d(raw)
    assert float(normed.min().item()) >= 0.0
    assert abs(float(normed.sum().item()) - 1.0) <= 1e-6

    with pytest.raises(ValueError):
        normalize_psf_3d(torch.zeros((5, 5, 5)))

    bank = make_depth_varying_psf_bank(
        num_depths=8, shape=(15, 15, 15), sigma_z_top=1.5, sigma_z_bottom=4.5, sigma_xy=1.2
    )
    assert bank.shape == (8, 15, 15, 15)
    assert torch.allclose(bank.sum(dim=(-3, -2, -1)), torch.ones(8), atol=1e-6)
    axial_vars = [float((bank[d].sum(dim=(1, 2)) * (coords**2)).sum().item()) for d in range(8)]
    for d in range(7):
        assert axial_vars[d + 1] > axial_vars[d]


@pytest.mark.parametrize("boundary", ["circular", "reflect"])
@pytest.mark.parametrize("kernel_shape", [(7, 7, 7), (6, 6, 6)])
def test_fft_convolve_otf_conservation_under_1e5(
    boundary: str,
    kernel_shape: tuple[int, int, int],
) -> None:
    """Verify 3D FFT-OTF convolution matches spatial F.conv3d and conserves energy within <1e-5."""
    gen = torch.Generator().manual_seed(TEST_SEED)
    x = torch.rand((2, 1, 16, 24, 24), generator=gen)

    psf_sym = make_gaussian_psf_3d(shape=kernel_shape, sigma_z=1.8, sigma_xy=1.1)
    y_fft = fft_convolve_3d(x, psf_sym, boundary=boundary)
    y_ref = _spatial_conv3d_ref(x, psf_sym, boundary=boundary)
    assert float(torch.max(torch.abs(y_fft - y_ref)).item()) < 1e-5

    psf_asym = normalize_psf_3d(torch.rand(kernel_shape, generator=gen) ** 2)
    y_fft_a = fft_convolve_3d(x, psf_asym.unsqueeze(0).unsqueeze(0), boundary=boundary)
    y_ref_a = _spatial_conv3d_ref(x, psf_asym, boundary=boundary)
    assert float(torch.max(torch.abs(y_fft_a - y_ref_a)).item()) < 1e-5

    if boundary == "circular":
        rel_energy_err = abs(float(y_fft.sum().item()) - float(x.sum().item())) / float(x.sum().item())
        assert rel_energy_err < 1e-5


def test_otf_dc_conservation_when_kernel_exceeds_volume() -> None:
    """Verify OTF DC gain remains 1.0 (<1e-5) even when PSF kernel exceeds volume depth."""
    psf_big = make_gaussian_psf_3d(shape=(15, 15, 15), sigma_z=2.0, sigma_xy=1.2)
    otf = psf_to_otf_3d(psf_big, (8, 16, 16))
    assert otf.shape == (8, 16, 9)
    assert abs(float(otf[0, 0, 0].real.item()) - 1.0) < 1e-5


def test_proximal_otf_step_monotonically_reduces_residual() -> None:
    """Verify proximal_otf_step_3d strictly reduces forward OTF residual (unweighted and depth-weighted)."""
    gen = torch.Generator().manual_seed(TEST_SEED + 2)
    x_true = make_synthetic_fluorescence_phantom((16, 32, 32), seed=TEST_SEED).unsqueeze(0)
    psf = make_gaussian_psf_3d(shape=(9, 9, 9), sigma_z=2.0, sigma_xy=1.1)
    y = fft_convolve_3d(x_true, psf, boundary="circular")
    x_init = x_true + 0.25 * torch.randn(x_true.shape, generator=gen)

    u = x_init.clone()
    prev = float(torch.linalg.norm(fft_convolve_3d(u, psf, boundary="circular") - y).item())
    for _ in range(4):
        u = proximal_otf_step_3d(u, y, psf, lam=0.35)
        nxt = float(torch.linalg.norm(fft_convolve_3d(u, psf, boundary="circular") - y).item())
        assert nxt < prev
        prev = nxt

    w_depth = depth_attenuation_profile(16, alpha_top=1.0, alpha_bottom=0.25)
    u_w = x_init.clone()
    w_prev = float(
        torch.linalg.norm(torch.sqrt(w_depth) * (fft_convolve_3d(u_w, psf, boundary="circular") - y)).item()
    )
    for _ in range(3):
        u_w = proximal_otf_step_3d(u_w, y, psf, lam=0.4, depth_weight=w_depth)
        w_next = float(
            torch.linalg.norm(torch.sqrt(w_depth) * (fft_convolve_3d(u_w, psf, boundary="circular") - y)).item()
        )
        assert w_next < w_prev
        w_prev = w_next

    u_const = proximal_otf_step_3d(x_init, y, psf, lam=0.4, depth_weight=torch.full((1, 1, 16, 1, 1), 2.0))
    u_exact = proximal_otf_step_3d(x_init, y, psf, lam=0.8)
    assert float(torch.max(torch.abs(u_const - u_exact)).item()) < 1e-5


def test_depth_poisson_gaussian_noise_physics() -> None:
    """Verify Beer-Lambert depth profile, unbiased PG simulation, deep SNR drop, and sigma estimator."""
    alpha = depth_attenuation_profile(20, alpha_top=1.0, alpha_bottom=0.25)
    assert alpha.shape == (1, 1, 20, 1, 1)
    assert abs(float(alpha[0, 0, 0, 0, 0].item()) - 1.0) < 1e-6
    assert abs(float(alpha[0, 0, -1, 0, 0].item()) - 0.25) < 1e-6

    clean = torch.full((1, 1, 20, 64, 64), 0.5, dtype=torch.float32)
    gen = torch.Generator().manual_seed(TEST_SEED + 3)
    noisy = simulate_depth_poisson_gaussian(
        clean, alpha_z=alpha, photon_scale=120.0, read_sigma=0.02, bg=0.05, generator=gen
    )
    assert abs(float(noisy.mean().item()) - 0.55) < 0.01

    err = noisy - (clean + 0.05)
    std_top = float(err[0, 0, :4].std().item())
    std_bot = float(err[0, 0, -4:].std().item())
    assert std_bot > 1.6 * std_top

    sig_est = estimate_poisson_gaussian_sigma(
        noisy, alpha_z=alpha, photon_scale=120.0, read_sigma=0.02, bg=0.05
    )
    assert abs(float(sig_est[0, 0, :4].mean().item()) - std_top) < 0.015
    assert abs(float(sig_est[0, 0, -4:].mean().item()) - std_bot) < 0.025


def test_frc_squirrel_and_uncertainty_metrics() -> None:
    """Verify 3D FRC, 3D SQUIRREL, boundary seam MAE, and 3D UQ calibration metrics."""
    target = make_synthetic_fluorescence_phantom((20, 48, 48), seed=TEST_SEED).unsqueeze(0)
    psf_sys = make_gaussian_psf_3d(shape=(9, 9, 9), sigma_z=1.8, sigma_xy=1.0)
    obs = fft_convolve_3d(target, psf_sys, boundary="reflect")

    k_mild = make_gaussian_psf_3d(shape=(9, 9, 9), sigma_z=0.7, sigma_xy=0.7)
    k_heavy = make_gaussian_psf_3d(shape=(9, 9, 9), sigma_z=2.5, sigma_xy=2.5)
    pred_sharp = fft_convolve_3d(target, k_mild, boundary="reflect")
    pred_blur = fft_convolve_3d(target, k_heavy, boundary="reflect")

    frc_sharp = compute_frc_3d(pred_sharp, target, voxel_size_nm=(100.0, 100.0, 300.0))
    frc_blur = compute_frc_3d(pred_blur, target, voxel_size_nm=(100.0, 100.0, 300.0))
    assert frc_sharp["frc_3d_auc"] > frc_blur["frc_3d_auc"]

    sq_sharp = compute_squirrel_3d(pred_sharp, obs, psf_sys)
    sq_blur = compute_squirrel_3d(pred_blur, obs, psf_sys)
    assert float(sq_sharp["rsp"]) > float(sq_blur["rsp"])
    assert float(sq_sharp["rse"]) < float(sq_blur["rse"])

    # Uncertainty calibration and unified metric suite
    uq_bundle = compute_unsupervised_uncertainty_3d(obs=obs, psf=psf_sys, pred=pred_sharp)
    cal = fit_uncertainty_weights(
        var_k=uq_bundle["var_k"],
        otf_res=uq_bundle["otf_res"],
        pg_sigma=uq_bundle["pg_sigma"],
        sq_error=(pred_sharp - target) ** 2,
        objective="nll",
        seed=TEST_SEED,
    )
    assert all(w >= 0.0 for w in cal["weights"])
    u_cal = combine_uncertainty_3d(
        uq_bundle["var_k"], uq_bundle["otf_res"], uq_bundle["pg_sigma"], cal["weights"]
    )
    ause = compute_ause_3d(pred_sharp, target, u_cal)
    assert 0.0 <= float(ause["ause"]) <= 1.0
    nll = compute_gaussian_nll_3d(pred_sharp, target, u_cal, is_variance=True)
    auroc = compute_error_interception_auroc(pred_sharp, target, u_cal, seed=TEST_SEED)
    assert 0.0 <= auroc <= 1.0
    assert torch.isfinite(torch.tensor(nll))

    seams = boundary_seam_mae_3d(pred_sharp, tile_size=(10, 24, 24), target=target)
    assert seams["boundary_seam_mae"] >= 0.0

    all_m = compute_all_metrics_3d(
        pred=pred_sharp,
        target=target,
        obs=obs,
        psf=psf_sys,
        uncertainty=u_cal,
        voxel_size_nm=(100.0, 100.0, 300.0),
        tile_size=(10, 24, 24),
    )
    for key in ("psnr_3d", "ssim_3d", "frc_3d_res_1_7_nm", "squirrel_rsp", "ause_3d", "error_interception_auroc"):
        assert key in all_m
