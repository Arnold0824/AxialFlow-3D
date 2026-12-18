"""3D optical microscopy physics operators (PSF/OTF, FFT convolution, proximal step, PG noise)."""

from axialflow3d.physics.noise_3d import (
    depth_attenuation_profile,
    estimate_poisson_gaussian_sigma,
    simulate_depth_poisson_gaussian,
)
from axialflow3d.physics.otf_3d import (
    fft_convolve_3d,
    make_depth_varying_psf_bank,
    make_gaussian_psf_3d,
    normalize_psf_3d,
    proximal_otf_step_3d,
    psf_to_otf_3d,
)

__all__ = [
    "normalize_psf_3d",
    "make_gaussian_psf_3d",
    "make_depth_varying_psf_bank",
    "psf_to_otf_3d",
    "fft_convolve_3d",
    "proximal_otf_step_3d",
    "depth_attenuation_profile",
    "estimate_poisson_gaussian_sigma",
    "simulate_depth_poisson_gaussian",
]
