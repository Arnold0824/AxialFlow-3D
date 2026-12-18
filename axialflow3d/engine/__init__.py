"""Training and inference engines for AxialFlow-3D."""

from axialflow3d.engine.infer import (
    calibrate_uncertainty_weights,
    infer_volume_3d,
    tiled_infer_3d,
)
from axialflow3d.engine.train import (
    AffineCalibratedWrapper,
    TrainConfig,
    Trainer3D,
    atomic_torch_save,
    atomic_write_json,
    build_optimizer,
    build_warmup_cosine_scheduler,
    capture_best_state,
    compute_scaled_lr,
    detect_hardware,
    load_best_state,
    probe_vram_and_tune_batch,
    set_seed,
)

__all__ = [
    "TrainConfig",
    "Trainer3D",
    "AffineCalibratedWrapper",
    "set_seed",
    "detect_hardware",
    "compute_scaled_lr",
    "build_optimizer",
    "build_warmup_cosine_scheduler",
    "capture_best_state",
    "load_best_state",
    "probe_vram_and_tune_batch",
    "atomic_write_json",
    "atomic_torch_save",
    "tiled_infer_3d",
    "infer_volume_3d",
    "calibrate_uncertainty_weights",
]
