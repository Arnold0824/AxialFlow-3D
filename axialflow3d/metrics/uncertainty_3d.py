"""3D voxel-wise uncertainty quantification metrics and physical calibration optimizer.

Metrics:
- 3D AUSE (Area Under Sparsification Error curve, lower is better).
- Held-out Gaussian NLL (lower is better).
- Error-voxel interception AUROC (higher is better).

Physics-Calibrated Uncertainty Combination:
    U(z, y, x) = lambda_1 * Var_K(x_hat^(k)) + lambda_2 * |H_3D * x_hat - y| + lambda_3 * sigma_PG(z, y)
fitted via non-negative calibration ``fit_uncertainty_weights`` on a held-out calibration split
with zero ground truth required at inference time.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy.optimize import minimize, nnls
from sklearn.metrics import roc_auc_score

from axialflow3d.physics.noise_3d import estimate_poisson_gaussian_sigma
from axialflow3d.physics.otf_3d import fft_convolve_3d


def _autocast_device_type(tensor: torch.Tensor) -> str:
    dev_type = tensor.device.type
    return dev_type if dev_type in ("cpu", "cuda", "mps", "xpu") else "cpu"


def _to_flat_float(x: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().reshape(-1)
    return x.detach().float().reshape(-1)


@torch.no_grad()
def compute_ause_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    uncertainty: torch.Tensor,
    metric: str = "mse",
    num_bins: int = 100,
) -> dict[str, float | list[float]]:
    """Compute 3D Area Under the Sparsification Error curve (AUSE, lower is better)."""
    if pred.shape != target.shape or pred.shape != uncertainty.shape:
        raise ValueError(
            f"Shape mismatch: pred={tuple(pred.shape)}, target={tuple(target.shape)}, "
            f"uncertainty={tuple(uncertainty.shape)}"
        )
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")

    dev_type = _autocast_device_type(pred)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = pred.detach().float().reshape(-1).cpu()
        t = target.detach().float().reshape(-1).cpu()
        u = uncertainty.detach().float().reshape(-1).cpu()

        if metric == "mse":
            err = (p - t) ** 2
        elif metric == "mae":
            err = torch.abs(p - t)
        else:
            raise ValueError(f"Unsupported metric '{metric}'. Expected 'mse' or 'mae'.")

        n = int(err.numel())
        base_err = float(err.mean().item())
        fractions = torch.linspace(0.0, 1.0 - 1.0 / float(num_bins), num_bins)

        if n <= 1 or base_err <= 1e-15:
            zeros = [0.0] * num_bins
            return {
                "ause": 0.0,
                "oracle_curve": zeros,
                "model_curve": zeros,
                "fractions": [float(f) for f in fractions.tolist()],
            }

        keep_counts = torch.clamp(
            torch.round((1.0 - fractions) * float(n)).long(), min=1, max=n
        )

        oracle_sorted, _ = torch.sort(err, descending=False)
        oracle_cumsum = torch.cumsum(oracle_sorted.double(), dim=0)
        oracle_curve = (oracle_cumsum[keep_counts - 1] / keep_counts.double()) / float(base_err)

        if float((u.max() - u.min()).item()) <= 1e-15:
            model_curve = torch.ones_like(oracle_curve)
        else:
            order = torch.argsort(u, descending=False, stable=True)
            model_sorted = err[order]
            model_cumsum = torch.cumsum(model_sorted.double(), dim=0)
            model_curve = (model_cumsum[keep_counts - 1] / keep_counts.double()) / float(base_err)

        diff_curve = torch.clamp(model_curve - oracle_curve, min=0.0)
        ause = float(torch.trapezoid(diff_curve, fractions.double()).item())

    return {
        "ause": ause,
        "oracle_curve": [float(v) for v in oracle_curve.tolist()],
        "model_curve": [float(v) for v in model_curve.tolist()],
        "fractions": [float(f) for f in fractions.tolist()],
    }


@torch.no_grad()
def compute_gaussian_nll_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    uncertainty: torch.Tensor,
    is_variance: bool = True,
    min_var: float = 1e-6,
) -> float:
    """Compute held-out 3D Gaussian Negative Log-Likelihood (lower is better)."""
    if pred.shape != target.shape or pred.shape != uncertainty.shape:
        raise ValueError(
            f"Shape mismatch: pred={tuple(pred.shape)}, target={tuple(target.shape)}, "
            f"uncertainty={tuple(uncertainty.shape)}"
        )

    dev_type = _autocast_device_type(pred)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = pred.detach().float()
        t = target.detach().to(device=p.device, dtype=torch.float32)
        u = uncertainty.detach().to(device=p.device, dtype=torch.float32)

        var = u if is_variance else (u * u)
        var = torch.clamp(var, min=float(min_var))
        sq_err = (p - t) ** 2
        nll = 0.5 * (math.log(2.0 * math.pi) + torch.log(var) + sq_err / var)
        return float(nll.mean().item())


@torch.no_grad()
def compute_error_interception_auroc(
    pred: torch.Tensor,
    target: torch.Tensor,
    uncertainty: torch.Tensor,
    error_quantile: float = 0.90,
    error_mask: torch.Tensor | None = None,
    max_samples: int = 500_000,
    seed: int = 0,
) -> float:
    """Compute AUROC of uncertainty intercepting high-error / hallucinated voxels (higher is better)."""
    if pred.shape != target.shape or pred.shape != uncertainty.shape:
        raise ValueError(
            f"Shape mismatch: pred={tuple(pred.shape)}, target={tuple(target.shape)}, "
            f"uncertainty={tuple(uncertainty.shape)}"
        )

    dev_type = _autocast_device_type(pred)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        p = pred.detach().float().reshape(-1)
        t = target.detach().to(device=p.device, dtype=torch.float32).reshape(-1)
        u = uncertainty.detach().to(device=p.device, dtype=torch.float32).reshape(-1)

        if error_mask is not None:
            labels = (error_mask.detach().reshape(-1) > 0).cpu().numpy().astype(np.int32)
        else:
            err = torch.abs(p - t).cpu().numpy()
            thr = float(np.quantile(err, float(error_quantile)))
            labels = (err > thr).astype(np.int32)
            if labels.sum() == 0 and float(err.max()) > float(err.min()):
                labels = (err >= thr).astype(np.int32)

        scores = u.cpu().numpy().astype(np.float64)

    n = scores.shape[0]
    if n > max_samples:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(n, size=max_samples, replace=False)
        labels = labels[idx]
        scores = scores[idx]

    pos = int(labels.sum())
    if pos == 0 or pos == labels.shape[0]:
        return 0.5
    return float(roc_auc_score(labels, scores))


def fit_uncertainty_weights(
    var_k: torch.Tensor | np.ndarray,
    otf_res: torch.Tensor | np.ndarray,
    pg_sigma: torch.Tensor | np.ndarray,
    sq_error: torch.Tensor | np.ndarray,
    objective: str = "nll",
    min_var: float = 1e-6,
    max_samples: int = 500_000,
    seed: int = 0,
) -> dict[str, float | tuple[float, float, float] | str]:
    """Non-negative CPU calibration optimizer for physical 3D uncertainty combination.

    Fits ``lambda_1, lambda_2, lambda_3 >= 0`` for:
        ``U = lambda_1 * var_k + lambda_2 * otf_res + lambda_3 * pg_sigma``
    against held-out calibration squared error ``sq_error = (pred - target)^2``.
    """
    f1 = np.clip(_to_flat_float(var_k).cpu().numpy().astype(np.float64), 0.0, None)
    f2 = np.clip(_to_flat_float(otf_res).cpu().numpy().astype(np.float64), 0.0, None)
    f3 = np.clip(_to_flat_float(pg_sigma).cpu().numpy().astype(np.float64), 0.0, None)
    y = np.clip(_to_flat_float(sq_error).cpu().numpy().astype(np.float64), 0.0, None)

    if not (f1.shape == f2.shape == f3.shape == y.shape):
        raise ValueError(
            f"All inputs must have matching element counts, got {f1.shape}, {f2.shape}, {f3.shape}, {y.shape}"
        )

    n = y.shape[0]
    if n == 0:
        raise ValueError("Cannot fit uncertainty weights on empty inputs.")
    if n > max_samples:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(n, size=max_samples, replace=False)
        f1, f2, f3, y = f1[idx], f2[idx], f3[idx], y[idx]

    X = np.stack([f1, f2, f3], axis=1)

    if float(y.max()) <= 1e-15 or float(X.max()) <= 1e-15:
        zero_nll = float(0.5 * (math.log(2.0 * math.pi * min_var) + float(np.mean(y)) / min_var))
        return {
            "weights": (0.0, 0.0, 0.0),
            "lambda1": 0.0,
            "lambda2": 0.0,
            "lambda3": 0.0,
            "nnls_weights": (0.0, 0.0, 0.0),
            "nll": zero_nll,
            "objective": objective,
        }

    col_scale = np.maximum(np.mean(X, axis=0), 1e-8)
    X_scaled = X / col_scale[None, :]
    w_nnls_scaled, _ = nnls(X_scaled, y)
    w_nnls = np.clip(w_nnls_scaled / col_scale, 0.0, None)

    def _nll_and_grad_scaled(w_s: np.ndarray) -> tuple[float, np.ndarray]:
        v = np.maximum(X_scaled @ w_s, 0.0) + float(min_var)
        loss = 0.5 * (math.log(2.0 * math.pi) + float(np.mean(np.log(v) + y / v)))
        d_loss_dv = 0.5 * (1.0 / v - y / (v * v)) / float(v.shape[0])
        grad = X_scaled.T @ d_loss_dv
        return loss, grad

    if objective == "nnls":
        w_opt = w_nnls
        best_nll, _ = _nll_and_grad_scaled(w_opt * col_scale)
    elif objective == "nll":
        mean_y = max(float(np.mean(y)), float(min_var))
        inits = [
            np.maximum(w_nnls_scaled, 1e-6 * mean_y),
            np.full(3, mean_y / 3.0, dtype=np.float64),
        ]
        best_nll = float("inf")
        best_ws = inits[0]
        for init_w in inits:
            res = minimize(
                _nll_and_grad_scaled,
                init_w,
                method="L-BFGS-B",
                jac=True,
                bounds=[(0.0, None)] * 3,
                options={"maxiter": 200, "ftol": 1e-12},
            )
            val = float(res.fun)
            if np.isfinite(val) and val < best_nll:
                best_nll = val
                best_ws = np.clip(res.x, 0.0, None)
        w_opt = np.clip(best_ws / col_scale, 0.0, None)
    else:
        raise ValueError(f"Unsupported objective '{objective}'. Expected 'nll' or 'nnls'.")

    l1, l2, l3 = float(w_opt[0]), float(w_opt[1]), float(w_opt[2])
    n1, n2, n3 = float(w_nnls[0]), float(w_nnls[1]), float(w_nnls[2])
    return {
        "weights": (l1, l2, l3),
        "lambda1": l1,
        "lambda2": l2,
        "lambda3": l3,
        "nnls_weights": (n1, n2, n3),
        "nll": float(best_nll),
        "objective": objective,
    }


def combine_uncertainty_3d(
    var_k: torch.Tensor,
    otf_res: torch.Tensor,
    pg_sigma: torch.Tensor,
    weights: Sequence[float] | Mapping[str, object] | torch.Tensor,
) -> torch.Tensor:
    """Combine three unsupervised uncertainty sources with non-negative weights."""
    if isinstance(weights, Mapping):
        w_seq = weights["weights"]
        l1, l2, l3 = float(w_seq[0]), float(w_seq[1]), float(w_seq[2])  # type: ignore[index]
    else:
        l1, l2, l3 = float(weights[0]), float(weights[1]), float(weights[2])
    if l1 < 0.0 or l2 < 0.0 or l3 < 0.0:
        raise ValueError(f"Uncertainty calibration weights must be non-negative, got {(l1, l2, l3)}")

    orig_dtype = var_k.dtype
    dev_type = _autocast_device_type(var_k)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        v = torch.clamp(var_k.float(), min=0.0)
        r = torch.clamp(otf_res.to(device=v.device, dtype=torch.float32), min=0.0)
        s = torch.clamp(pg_sigma.to(device=v.device, dtype=torch.float32), min=0.0)
        u = l1 * v + l2 * r + l3 * s
    return u.to(dtype=orig_dtype)


@torch.no_grad()
def compute_unsupervised_uncertainty_3d(
    obs: torch.Tensor,
    psf: torch.Tensor,
    pred: torch.Tensor | None = None,
    trajectories: torch.Tensor | None = None,
    weights: Sequence[float] | Mapping[str, object] = (1.0, 1.0, 0.5),
    alpha_z: torch.Tensor | None = None,
    photon_scale: float = 100.0,
    read_sigma: float = 0.01,
    bg: float = 0.0,
    boundary: str = "reflect",
) -> dict[str, torch.Tensor]:
    """Compute strictly ground-truth-free physical 3D uncertainty components and calibrated map."""
    if trajectories is not None:
        if trajectories.ndim < 4:
            raise ValueError(f"Expected trajectories with leading K axis, got shape {tuple(trajectories.shape)}")
        dev_type = _autocast_device_type(trajectories)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            t_f = trajectories.float()
            pred_use = t_f.mean(dim=0) if pred is None else pred.float()
            var_k = t_f.var(dim=0, unbiased=False)
    elif pred is not None:
        pred_use = pred.float()
        var_k = torch.zeros_like(pred_use)
    else:
        raise ValueError("Provide either 'pred' or 'trajectories'.")

    dev_type = _autocast_device_type(obs)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        obs_f = obs.to(device=pred_use.device, dtype=torch.float32)
        reproj = fft_convolve_3d(pred_use, psf, boundary=boundary)
        otf_res = torch.abs(reproj - obs_f)
        pg_sigma = estimate_poisson_gaussian_sigma(
            obs_f,
            alpha_z=alpha_z,
            photon_scale=photon_scale,
            read_sigma=read_sigma,
            bg=bg,
        )
        uncertainty = combine_uncertainty_3d(var_k, otf_res, pg_sigma, weights)

    return {
        "pred": pred_use,
        "var_k": var_k,
        "otf_res": otf_res,
        "pg_sigma": pg_sigma,
        "uncertainty": uncertainty,
    }
