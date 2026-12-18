# AxialFlow-3D

**Physics-guided volumetric restoration overcomes axial truncation and flags hallucinations in fluorescence microscopy**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)

Official PyTorch implementation of **AxialFlow-3D** (2026) by Runlin Li, Rui Liu, Mingxu Yin, Qin Peng, and Qiang Wen (School of Intelligent Technology, Geely University of China).

<p align="center">
  <img src="assets/overview_teaser.png" alt="AxialFlow-3D Overview: Beyond the 2D Keyhole" width="92%">
</p>

---

## Overview

Modern fluorescence microscopy foundation models (e.g., **UniFMIR**, *Nature Methods* 2024; **FluoResFM**, *Nature Communications* 2026) pretrain on millions of images yet inspect 3D volumes through a flat 2D or narrow 5–6 slice 2.5D keyhole, while classical 3D CNNs (e.g., **CARE**, **3D-RCAN**) split stacks into 16-slice fragments for 24 GB GPUs. Real 3D optical point spread functions (PSFs) span dozens of axial slices with depth-dependent Beer-Lambert scattering attenuation, and neither foundation models nor deterministic 3D networks report calibrated 3D hallucination bounds.

**AxialFlow-3D** resolves this fundamental bottleneck through three tightly coupled optical and generative mechanisms:

1. **Full-Axial Volumetric Physics & 11.5x Train-to-Deploy Asymmetry**: Trains end-to-end across full 64-slice axial depth (`64 x 512 x 512`) using lateral `2x2` spatial folding (`spatial_fold=True`), continuous depth-position modulation (`z-FiLM`), multi-scale dilated axial convolutions, full-Z 1D axial self-attention, and 3D Fourier Neural Operator (`FNO-3D`) spectral mixing. Although full-axial training demands 44.83 GiB on 80 GB datacenter GPUs, the trained model executes **zero-tiling full-FOV `64 x 512 x 512` FP16 inference with K=8 calibrated 3D uncertainty in 3.89 GiB / 6.54 s** on a consumer 24 GB RTX 4090.
2. **4-Step 3D OTF-Projected Residual Flow Matching & Calibrated 3D Voxel Uncertainty**: Combines a deterministic full-axial anchor `x0_hat` with 4-step straight-path residual conditional flow matching, applying a closed-form 3D Fourier proximal Optical Transfer Function (OTF) projection and foreground Poisson gating at every ODE step. Across `K=8` posterior trajectories, AxialFlow-3D outputs a strictly ground-truth-free physical uncertainty map:
   ```text
   U(z, y, x) = lambda_1 * Var_K(x_hat^(k)) + lambda_2 * |H_3D * x_hat - y_cal| + lambda_3 * sigma_PG(z, y)
   ```
   achieving up to **66x speedup** over 500-step 3D diffusion and **4.5x faster / 4.1x lighter** RTX 4090 inference than single-sample 50-step DDPM-3D.
3. **Dual-Mode Synergy (Surpass Standalone & Empower Foundation Models)**:
   - **Standalone Native-3D**: Outperforms classical 3D baselines and fine-tuned 2D/2.5D foundation models on 8x Isotropic Liver, Planaria C3 severe low-photon confocal denoising, BioTISR 3D-SIM 2x lateral super-resolution, and zero-shot cross-organelle out-of-distribution (OOD) transfer (`MT -> Mitochondria / F-actin`), with a consistent epistemic uncertainty surge (`+9.6%` mean / `+21.1%` P95 on OOD Mitochondria).
   - **Plug-and-Play Foundation-Prior Empowerment (`AxialFlow-3D+FM`)**: On ultra-small-sample multiphoton Tribolium C3 embryos, our depth-aware 3D `FoundationPriorFusionHead3D` upgrades 2.5D UniFMIR priors with full-axial 3D OTF physics and calibrated 3D uncertainty (`24.74 +/- 0.54 dB`, exact ground-truth Nyquist XZ FRC `717.2 nm`, UQ AUROC `0.801`).

### Architecture & Physics Loop

<p align="center">
  <img src="assets/architecture.png" alt="AxialFlow-3D Two-Stage Architecture and 3D Fourier OTF Residual Flow Loop" width="92%">
</p>

```text
Raw 3D Stack y (Z,H,W) + Depth z_coords
   │
   ▼  [Stage 1: Full-Axial Physics Anchor]
┌─────────────────────────────────────────────────────────────────────────┐
│ Lateral Spatial Fold (opt.) -> 3D NAF U-Net (z-FiLM, no Z-downsampling) │
│ Bottleneck: Multi-Scale Axial Conv + Full-Z 1D Axial Attn + 3D FNO      │
│ Optional: Depth-Aware 3D Foundation-Prior Fusion (AxialFlow-3D+FM)      │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ x0_hat
                                     ▼  [Stage 2: 4-Step OTF-Projected Residual Flow]
┌─────────────────────────────────────────────────────────────────────────┐
│ For k = 1..K trajectories, step n = 1..4:                               │
│   r1_hat = ResidualVelocityNet3D(r_t, t, y_cal, x0_hat, z_coords)       │
│   x1_proj = ProximalOTF3D(x0_hat + scale * gate * r1_hat, y_cal, H_3D)  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
  Restored 3D Volume x_hat  +  Calibrated 3D Uncertainty Map U(z,y,x)
```

---

## Repository Layout

```text
AxialFlow-3D/
├── assets/                       # Scrubbed overview and architecture visual diagrams
├── axialflow3d/
│   ├── models/axialflow3d.py     # AxialFlow3D, z-FiLM, Axial Attn, 3D FNO, Prior Fusion, Residual Flow
│   ├── physics/
│   │   ├── otf_3d.py             # 3D PSF/OTF operators, FFT convolution, closed-form proximal OTF step
│   │   └── noise_3d.py           # Beer-Lambert depth attenuation & Poisson-Gaussian forward/variance model
│   ├── metrics/
│   │   ├── frc_3d.py             # 3D FSC & orthogonal XY/XZ/YZ 2D FRC resolution (1/7 & half-bit)
│   │   ├── squirrel_3d.py        # Ground-truth-free 3D SQUIRREL (RSP/RSE + spatially binned RSP)
│   │   ├── uncertainty_3d.py     # 3D AUSE, Gaussian NLL, error-interception AUROC, NLL/NNLS calibration
│   │   └── metrics_3d.py         # Unified 3D PSNR, 3D SSIM, MS-SSIM, depth-stratified & tile seam MAE
│   ├── data/dataset_3d.py        # Specimen-disjoint 3D dataset loader & synthetic 3D fluorescence phantoms
│   └── engine/
│       ├── train.py              # Trainer3D (VRAM probe, two-stage flow polish, zero-drift best-state)
│       └── infer.py              # Full-FOV & zero-Z-seam lateral Hann tiled 3D inference + UQ calibration
├── configs/                      # Reproducible YAML configs & multi-seed specifications for all 6 benchmarks
├── scripts/
│   ├── demo_synthetic.py         # Zero-external-data 3D training + 4-step OTF sampling + metrics (<15s CPU/MPS)
│   └── benchmark_vram.py         # Single-GPU / RTX 4090 FP16 inference & training VRAM benchmarker
├── tests/                        # Unit & integration test suite (physics conservation, model, UQ, CLI)
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Installation

Requires Python 3.10+ and PyTorch 2.1+.

```bash
git clone https://github.com/Arnold0824/AxialFlow-3D.git
cd AxialFlow-3D
pip install -r requirements.txt
pip install -e .
```

---

## Quickstart: Zero-External-Data 3D Synthetic Demo (<15s on CPU / MPS)

Run a complete end-to-end 3D workflow without downloading any external microscopy datasets—synthesizing anisotropic 3D fluorescent phantoms, running Stage-1 and Stage-2 flow training steps, performing 4-step OTF-projected residual flow sampling, calibrating 3D uncertainty, and printing the full 3D FRC / SQUIRREL / UQ metric report:

```bash
python3 scripts/demo_synthetic.py --synthetic
```

Optional architectural flags:

```bash
# Test lateral 2x2 spatial folding (full-axial memory compression)
python3 scripts/demo_synthetic.py --synthetic --spatial-fold

# Test depth-aware 3D Foundation-Prior Fusion (AxialFlow-3D+FM)
python3 scripts/demo_synthetic.py --synthetic --foundation-prior-fusion

# Force CPU or Apple Silicon MPS explicitly
python3 scripts/demo_synthetic.py --synthetic --device cpu
```

### Single-GPU / RTX 4090 FP16 Memory & Latency Benchmark

```bash
# Fast CPU verification dry-run
python3 scripts/benchmark_vram.py --dry-run --device cpu --include-x0 --probe-train-oom

# Full 64x384x384 and 64x512x512 FP16 inference + training OOM proof on a 24 GB GPU
python3 scripts/benchmark_vram.py \
  --models axialflow3d_spatial_fold,axialflow3d_native \
  --shapes 64x384x384,64x512x512 \
  --n-ode 4,8 --k-trajs 1,4,8 \
  --include-x0 --probe-train-oom \
  --output outputs/vram_benchmark.json
```

---

## Public Datasets & Download DOIs

All benchmarks use publicly archived, real 3D fluorescence microscopy volumes with strict specimen- and ROI-disjoint splits. Reproducible hyperparameters and random seeds for every benchmark are maintained in [`configs/`](configs/).

| Benchmark | Modality & Task | Public Archive / DOI | Config |
| :--- | :--- | :--- | :--- |
| **Isotropic Liver** | Confocal 8x axial isotropy restoration | MPI-CBG Edmond ([`doi:10.17617/3.FDFZOF`](https://doi.org/10.17617/3.FDFZOF)) | [`configs/isotropic_liver.yaml`](configs/isotropic_liver.yaml) |
| **Denoising Planaria** | Spinning-disk confocal severe low-photon (C3, dose transfer C3->C1) | MPI-CBG Edmond ([`doi:10.17617/3.FDFZOF`](https://doi.org/10.17617/3.FDFZOF)) | [`configs/planaria_c3.yaml`](configs/planaria_c3.yaml) |
| **Denoising Tribolium** | Multiphoton embryo low-photon (C3) + Foundation-Prior Fusion | MPI-CBG Edmond ([`doi:10.17617/3.FDFZOF`](https://doi.org/10.17617/3.FDFZOF)) | [`configs/tribolium_c3_foundation_prior_fusion.yaml`](configs/tribolium_c3_foundation_prior_fusion.yaml) |
| **BioTISR 3D-SIM** | Widefield-to-3D-SIM 2x lateral SR (Microtubules, WF-L1) & Zero-Shot OOD (Mitochondria, F-actin) | Zenodo ([`doi:10.5281/zenodo.13924483`](https://doi.org/10.5281/zenodo.13924483)) | [`configs/biotisr_3d_sim.yaml`](configs/biotisr_3d_sim.yaml) |
| **Isotropic Retina** | Unpaired self-supervised 10.2x axial restoration | MPI-CBG Edmond ([`doi:10.17617/3.FDFZOF`](https://doi.org/10.17617/3.FDFZOF)) | [`configs/isotropic_retina_self_supervised.yaml`](configs/isotropic_retina_self_supervised.yaml) |
| **CTC Fluo-N3DH-CE** | Live *C. elegans* 20x low-photon 3D nuclear segmentation | [Cell Tracking Challenge](https://celltrackingchallenge.net/3d-datasets/) | [`configs/ctc_3d_segmentation.yaml`](configs/ctc_3d_segmentation.yaml) |

---

## Headline Results Summary

### 1. Four-Modality 3-Seed Volumetric Restoration & Uncertainty Quantification

All primary comparisons report `mean +/- std` (sample SD) across three independent random initializations (exact seeds documented in `configs/`). Single-seed references are marked `(1-seed)`. Paired two-sided Wilcoxon tests over matched `(seed, volume)` pairs are reported transparently, including non-significant comparisons (`ns`).

| Benchmark | Method | 3D PSNR (dB) ↑ | Deep PSNR (dB) ↑ | 3D SSIM ↑ | XZ FRC (nm) ↓ | 3D AUSE ↓ | UQ AUROC ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isotropic Liver (8x)** | Raw Input | 29.47 ± 0.00 | 29.13 ± 0.00 | 0.7184 ± 0.0000 | 234.9 ± 0.0 | — | — |
| | CARE (Tiled Hann) | 30.33 ± 0.04 | 29.96 ± 0.04 | 0.7608 ± 0.0011 | 224.9 ± 3.5 | — | — |
| | 3D-RCAN | 30.31 ± 0.08 | 29.93 ± 0.08 | 0.7615 ± 0.0028 | **202.1 ± 0.7** | — | — |
| | 3D-NAFNet | 30.50 ± 0.06 | 30.11 ± 0.07 | 0.7657 ± 0.0018 | 224.0 ± 1.4 | — | — |
| | UniFMIR-FT (Zero-Leakage) | 29.75 ± 0.30 | 29.43 ± 0.31 | 0.7412 ± 0.0072 | 265.1 ± 2.8 | — | — |
| | FluoResFM-FT (Zero-Leakage) | 27.68 ± 0.99 | 27.51 ± 0.98 | 0.6624 ± 0.0346 | 384.7 ± 21.6 | — | — |
| | **AxialFlow-3D (Ours)** | **30.68 ± 0.02** | **30.31 ± 0.02** | **0.7721 ± 0.0006** | 211.9 ± 6.8 | **0.273 ± 0.002** | **0.807 ± 0.001** |
| **Planaria C3 (Low-Photon)** | Raw Input | 14.36 ± 0.00 | 14.24 ± 0.00 | 0.0763 ± 0.0000 | 4379.1 ± 0.0 | — | — |
| | CARE (Tiled Hann) | 24.66 ± 2.04 | 24.65 ± 2.29 | 0.4341 ± 0.0793 | 5302.5 ± 465.3 | — | — |
| | SwinIR-2.5D | 29.05 ± 2.84 | 29.66 ± 3.21 | 0.6574 ± 0.1349 | 6323.4 ± 155.0 | — | — |
| | 3D-NAFNet¹ | 32.09 ± 0.36 | **33.48 ± 0.20** | **0.7934 ± 0.0082** | 5848.6 ± 451.2 | — | — |
| | UniFMIR-FT² | 26.75 ± 1.57 | 27.92 ± 1.50 | 0.5518 ± 0.0574 | 5240.0 ± 1221.6 | — | — |
| | FluoResFM-FT¹ (ZS: 31.79) | 30.37 ± 3.46 | 31.66 ± 3.80 | 0.6784 ± 0.1167 | **3882.1 ± 494.4** | — | — |
| | **AxialFlow-3D (Spatial-Folded, Ours)** | **32.60 ± 0.21** | 33.25 ± 0.25 | 0.7709 ± 0.0071 | 5740.5 ± 546.2 | **0.415 ± 0.061** | **0.749 ± 0.055** |
| **Tribolium C3 (Multiphoton)** | Raw Input | 14.20 ± 0.00 | 15.35 ± 0.00 | 0.0484 ± 0.0000 | 1051.2 ± 0.0 | — | — |
| | 3D-NAFNet | 21.27 ± 0.68 | 26.54 ± 2.26 | 0.4634 ± 0.1157 | 783.2 ± 14.2 | — | — |
| | RLN-3D | 22.29 ± 0.88 | 25.64 ± 2.89 | 0.4704 ± 0.1167 | 740.2 ± 4.7 | — | — |
| | UniFMIR-FT³ | 24.42 ± 0.15 | 32.14 ± 0.16 | 0.7493 ± 0.0309 | **717.2 ± 0.0** | — | — |
| | FluoResFM-FT | 21.46 ± 0.33 | 28.41 ± 0.47 | 0.5732 ± 0.0813 | 833.1 ± 3.3 | — | — |
| | AxialFlow-3D (Scratch, Ours) | 20.63 ± 1.97 | 23.60 ± 3.45 | 0.3449 ± 0.1240 | 751.8 ± 25.5 | 0.253 ± 0.022 | **0.835 ± 0.042** |
| | **AxialFlow-3D+FM (Ours)** | **24.74 ± 0.54** | **32.25 ± 0.17** | **0.7684 ± 0.0089** | **717.2 ± 0.0** | **0.180 ± 0.033** | 0.801 ± 0.026 |
| **BioTISR 3D-SIM (2x SR, MT)** | Raw Input | 20.81 ± 0.00 | 20.62 ± 0.00 | 0.4619 ± 0.0000 | 402.2 ± 0.0 | — | — |
| | 3D-RCAN | 26.12 ± 0.13 | 27.38 ± 0.06 | 0.5615 ± 0.0131 | 328.0 ± 11.0 | — | — |
| | 3D-NAFNet | 26.43 ± 0.11 | 27.60 ± 0.10 | 0.5745 ± 0.0059 | 308.2 ± 13.4 | — | — |
| | UniFMIR-FT | 25.33 ± 0.26 | 26.55 ± 0.32 | 0.4895 ± 0.0141 | 378.9 ± 6.3 | — | — |
| | FluoResFM-FT | 25.72 ± 0.22 | 26.98 ± 0.34 | 0.5230 ± 0.0042 | 355.8 ± 4.9 | — | — |
| | **AxialFlow-3D (Ours)** | **26.68 ± 0.10** | **27.86 ± 0.12** | **0.5884 ± 0.0081** | **277.5 ± 7.9** | **0.463 ± 0.004** | **0.702 ± 0.004** |

> **Transparency Notes**:
> 1. On Planaria C3 (`n=21` matched pairs), AxialFlow-3D wins 3/3 seeds in 3D PSNR (`+0.52 dB` over 3D-NAFNet, borderline `p=0.0502 ns`; `+2.23 dB` over FluoResFM-FT, `p=0.0760 ns`) while uniquely providing calibrated 3D UQ; 3D-NAFNet retains a slight deterministic SSIM/Deep PSNR edge.
> 2. Under the matched 180-step Planaria fine-tuning budget, UniFMIR-FT averages `26.75 ± 1.57 dB`; under an extended 360-step reference run it reaches `32.00 dB` (still trailed by AxialFlow-3D `32.60 ± 0.21 dB`).
> 3. On small-sample Tribolium C3 (`n=4` matched pairs), AxialFlow-3D+FM leads in 3D PSNR, Deep PSNR, and 3D SSIM (`p=0.625 ns` vs UniFMIR-FT, `p=0.125 ns` vs other baselines) while matching the exact ground-truth Nyquist XZ FRC (`717.2 nm`) and adding calibrated 3D uncertainty (`AUROC 0.801`).
> 4. While all primary `mean +/- std` values span all three independent initializations, per-volume baseline logs were recorded for two of the three initializations on Isotropic Liver (`n=8`), Tribolium C3 (`n=4`), and BioTISR WF-L1 (`n=12` in-domain, `n=24` OOD), and for all three initializations on Planaria C3 (`n=21`).

### 2. Zero-Shot OOD Transfer, Self-Supervised Axial Restoration & Live 3D Segmentation

- **Zero-Shot Cross-Organelle OOD (Trained on BioTISR Microtubules only)**:
  - `MT -> Mitochondria`: **24.40 ± 0.09 dB** vs UniFMIR `21.15 dB` (`+3.25 dB`) & FluoResFM `21.51 dB` (`+2.89 dB`), accompanied by an epistemic uncertainty surge of **+9.6 ± 0.5% mean / +21.1 ± 1.7% P95** across all 3 seeds.
  - `MT -> F-actin`: **26.50 ± 0.21 dB** vs UniFMIR `21.54 dB` (`+4.95 dB`) & FluoResFM `20.85 dB` (`+5.65 dB`).
- **Unpaired Self-Supervised 10.2x Axial Restoration (Isotropic Retina)**: Improves axial gradient sharpness by **+48.5%** while preserving **100%** of lateral XY FRC resolution.
- **Downstream Live *C. elegans* 3D Nuclear Segmentation (CTC Fluo-N3DH-CE, 20x low-photon)**: Lifts `CTC-SEG` **3.08x** (`0.1308 -> 0.4023`, `93.2%` of the Clean High-SNR Oracle `0.4318`) and `CTC-DET` **3.18x** (`0.1961 -> 0.6240`, exceeding the Clean Oracle `0.5893`); deterministic 3D-NAFNet scores `SEG 0.4311` without uncertainty quantification.

### 3. Physical 24 GB RTX 4090 Full-FOV (`64 x 512 x 512`) FP16 Deployment

| Method | Mode | Tiling | Peak VRAM | Latency (s/vol) | Calibrated 3D UQ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CARE (*Nat. Methods* '18) | Det. | `16 x 64^2` Hann | 0.47 GiB | 0.727 s | No |
| 3D-NAFNet (*ECCV* '22) | Det. | Full-FOV | 11.84 GiB | 0.568 s | No |
| DDPM-3D (*NeurIPS* '20) | `N=50, K=1` | Full-FOV | 15.94 GiB | 29.424 s | No |
| **AxialFlow-3D (Spatial-Folded, Stage 1)** | `x0_hat` | **Full-FOV** | **3.25 GiB** | **0.356 s** | Det. |
| **AxialFlow-3D (Spatial-Folded, Default)** | **`N=4, K=8`** | **Full-FOV** | **3.89 GiB** | **6.542 s** | **Yes (`K=8`)** |

---

## Running Tests

```bash
pytest -q
```

The test suite verifies 3D PSF energy conservation (`<1e-6`), 3D FFT-OTF convolution equivalence against spatial `F.conv3d` (`<1e-5`), monotonic proximal OTF residual reduction, Beer-Lambert Poisson-Gaussian variance calibration, every AxialFlow-3D architectural ablation switch (`z-FiLM`, `AxialSelfAttention1D`, `SpectralFNO3DBlock`, `spatial_fold`, `foundation_prior_fusion`, activation checkpointing), zero-drift state reloading, all 6 YAML configs, and end-to-end CLI execution.

---

## Citation

If you find **AxialFlow-3D** useful in your research, please cite:

```bibtex
@misc{li2026axialflow3d,
  title        = {Physics-guided volumetric restoration overcomes axial truncation and flags hallucinations in fluorescence microscopy},
  author       = {Li, Runlin and Liu, Rui and Yin, Mingxu and Peng, Qin and Wen, Qiang},
  year         = {2026},
  howpublished = {\url{https://github.com/Arnold0824/AxialFlow-3D}},
  note         = {Accompanying manuscript under review}
}
```

Metadata is also provided in [`CITATION.cff`](CITATION.cff).

## License

This project is licensed under the [MIT License](LICENSE).
