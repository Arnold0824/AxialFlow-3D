"""PyTorch 3D volumetric fluorescence microscopy datasets and synthetic phantom generator.

Supports:
  - Leak-free specimen- and ROI-disjoint dataset loading via ``split_index.json``;
  - Pre-extracted float16 ``.npy`` directories (memory-mapped) or uncompressed ``.tar`` shards;
  - Physical normalized depth coordinates ``z_coords`` in ``[0, 1]`` preserving asymmetric
    axial optical attenuation (Z-flip disabled by default);
  - Zero-external-data ``SyntheticMicroscopy3DDataset`` generating realistic 3D fluorescent
    filaments and puncta degraded by anisotropic 3D OTF blur and depth-attenuated
    Poisson-Gaussian noise.
"""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from axialflow3d.physics import (
    depth_attenuation_profile,
    fft_convolve_3d,
    make_gaussian_psf_3d,
    simulate_depth_poisson_gaussian,
)

# Physical voxel sizes (dx, dy, dz) in nm and analytical fallback 3D PSF parameters
DATASET_PHYSICS: dict[str, dict[str, Any]] = {
    "Isotropic_Liver": {
        "voxel_size_nm": (100.0, 100.0, 100.0),
        "psf_shape": (15, 11, 11),
        "sigma_z": 3.6,
        "sigma_xy": 0.9,
        "modality": "confocal_isotropic_8x",
        "organelle": "liver_tissue",
    },
    "Denoising_Planaria": {
        "voxel_size_nm": (100.0, 100.0, 300.0),
        "psf_shape": (11, 11, 11),
        "sigma_z": 2.2,
        "sigma_xy": 1.0,
        "modality": "spinning_disk_confocal",
        "organelle": "planaria_nuclei",
    },
    "Denoising_Tribolium": {
        "voxel_size_nm": (100.0, 100.0, 350.0),
        "psf_shape": (11, 11, 11),
        "sigma_z": 2.4,
        "sigma_xy": 1.0,
        "modality": "multiphoton",
        "organelle": "tribolium_nuclei",
    },
    "Isotropic_Retina": {
        "voxel_size_nm": (195.0, 195.0, 2000.0),
        "psf_shape": (15, 11, 11),
        "sigma_z": 4.2,
        "sigma_xy": 0.9,
        "modality": "confocal_isotropic_10p2x",
        "organelle": "retina_tissue",
    },
    "BioTISR_MT_3D": {
        "voxel_size_nm": (31.3, 31.3, 125.0),
        "psf_shape": (9, 11, 11),
        "sigma_z": 1.8,
        "sigma_xy": 1.1,
        "modality": "wf_to_3d_sim_2x",
        "organelle": "microtubules",
    },
    "BioTISR_Mito_3D": {
        "voxel_size_nm": (31.3, 31.3, 125.0),
        "psf_shape": (9, 11, 11),
        "sigma_z": 1.8,
        "sigma_xy": 1.1,
        "modality": "wf_to_3d_sim_2x_ood",
        "organelle": "mitochondria",
    },
    "BioTISR_Factin_3D": {
        "voxel_size_nm": (31.3, 31.3, 125.0),
        "psf_shape": (9, 11, 11),
        "sigma_z": 1.8,
        "sigma_xy": 1.1,
        "modality": "wf_to_3d_sim_2x_ood",
        "organelle": "f_actin",
    },
    "CTC_Fluo_N3DH_CE": {
        "voxel_size_nm": (90.0, 90.0, 1000.0),
        "psf_shape": (11, 11, 11),
        "sigma_z": 2.8,
        "sigma_xy": 1.0,
        "modality": "live_confocal_3d",
        "organelle": "celegans_embryo_nuclei",
    },
}


def get_default_psf(dataset_name: str, device: torch.device | str | None = None) -> torch.Tensor:
    """Return the analytical default 3D PSF tensor for a named benchmark dataset."""
    spec = DATASET_PHYSICS.get(dataset_name, DATASET_PHYSICS["Denoising_Planaria"])
    return make_gaussian_psf_3d(
        shape=tuple(spec["psf_shape"]),
        sigma_z=float(spec["sigma_z"]),
        sigma_xy=float(spec["sigma_xy"]),
        device=device,
    )


def get_voxel_size_nm(dataset_name: str) -> tuple[float, float, float]:
    """Return physical voxel spacing ``(dx, dy, dz)`` in nanometers."""
    spec = DATASET_PHYSICS.get(dataset_name, DATASET_PHYSICS["Denoising_Planaria"])
    vx, vy, vz = spec["voxel_size_nm"]
    return (float(vx), float(vy), float(vz))


@dataclass
class VolumeRecord:
    """Single paired or unpaired 3D microscopy volume entry from ``split_index.json``."""

    volume_id: str
    dataset: str
    split: str
    specimen_id: str
    roi_id: str
    condition: str
    organelle: str
    modality: str
    shard_name: str
    low_relpath: str
    gt_relpath: Optional[str]
    psf_relpath: Optional[str]
    seg_relpath: Optional[str]
    shape_zyx: tuple[int, int, int]
    is_ood: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VolumeRecord":
        shape = tuple(int(v) for v in d["shape_zyx"])
        if len(shape) != 3:
            raise ValueError(f"Expected 3D (Z, H, W) shape, got {shape}")
        return cls(
            volume_id=str(d["volume_id"]),
            dataset=str(d["dataset"]),
            split=str(d["split"]),
            specimen_id=str(d["specimen_id"]),
            roi_id=str(d["roi_id"]),
            condition=str(d.get("condition", "default")),
            organelle=str(d.get("organelle", "unknown")),
            modality=str(d.get("modality", "fluorescence_3d")),
            shard_name=str(d.get("shard_name", "")),
            low_relpath=str(d["low_relpath"]),
            gt_relpath=d.get("gt_relpath"),
            psf_relpath=d.get("psf_relpath"),
            seg_relpath=d.get("seg_relpath"),
            shape_zyx=(shape[0], shape[1], shape[2]),
            is_ood=bool(d.get("is_ood", False)),
            meta=dict(d.get("meta", {})),
        )


class _TarShardIndex:
    """Zero-copy byte-offset index for uncompressed ``.tar`` shards."""

    def __init__(self, tar_path: Path) -> None:
        self.tar_path = tar_path
        self.offsets: dict[str, tuple[int, int]] = {}
        with tarfile.open(tar_path, "r:") as tf:
            for member in tf.getmembers():
                if member.isfile():
                    clean_name = member.name.lstrip("./")
                    self.offsets[clean_name] = (member.offset_data, member.size)

    def read_npy(self, relpath: str) -> np.ndarray:
        key = relpath.lstrip("./")
        if key not in self.offsets:
            raise KeyError(f"Member '{key}' not found in tar shard {self.tar_path}")
        offset, size = self.offsets[key]
        with self.tar_path.open("rb") as f:
            f.seek(offset)
            buf = f.read(size)
        return np.load(io.BytesIO(buf), allow_pickle=False)


def pad_or_crop_3d(
    vol: np.ndarray,
    z0: int,
    y0: int,
    x0: int,
    crop_zyx: tuple[int, int, int],
) -> np.ndarray:
    """Extract ``(cz, cy, cx)`` subvolume starting at ``(z0, y0, x0)``, padding if smaller."""
    z, h, w = vol.shape
    cz, cy, cx = crop_zyx
    pad_z = max(0, (z0 + cz) - z)
    pad_y = max(0, (y0 + cy) - h)
    pad_x = max(0, (x0 + cx) - w)

    z1 = min(z, z0 + cz)
    y1 = min(h, y0 + cy)
    x1 = min(w, x0 + cx)
    patch = np.asarray(vol[z0:z1, y0:y1, x0:x1])

    if pad_z > 0 or pad_y > 0 or pad_x > 0:
        mode = "reflect" if min(patch.shape) > 1 else "edge"
        patch = np.pad(
            patch,
            ((0, pad_z), (0, pad_y), (0, pad_x)),
            mode=mode,
        )
    return patch


def compute_z_coords(z_start: int, crop_z: int, z_full: int) -> np.ndarray:
    """Compute normalized physical depth coordinates in ``[0, 1]`` relative to full stack depth."""
    denom = float(max(z_full - 1, 1))
    indices = np.clip(np.arange(z_start, z_start + crop_z, dtype=np.float32), 0, max(z_full - 1, 0))
    return (indices / denom).astype(np.float32)


def unpack_tar_shards(
    shard_dir: str | Path,
    dest_dir: str | Path,
    shard_names: Optional[Sequence[str]] = None,
) -> Path:
    """Unpack uncompressed ``.tar`` shards onto local SSD for zero-overhead mmap loading."""
    shard_dir = Path(shard_dir)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    targets = (
        [shard_dir / s for s in shard_names]
        if shard_names is not None
        else sorted(shard_dir.glob("*.tar"))
    )
    for tar_path in targets:
        marker = dest_dir / f".unpacked_{tar_path.name}.done"
        if marker.exists():
            continue
        with tarfile.open(tar_path, "r:") as tf:
            tf.extractall(path=dest_dir, filter="data")
        marker.write_text("ok\n", encoding="utf-8")
    return dest_dir


class Microscopy3DDataset(Dataset):
    """3D volumetric microscopy dataset reading float16 ``.npy`` volumes from disk or ``.tar`` shards."""

    def __init__(
        self,
        split_index_path: str | Path | dict[str, Any],
        data_root: str | Path,
        split: str = "train",
        datasets: Optional[Sequence[str]] = None,
        conditions: Optional[Sequence[str]] = None,
        crop_zyx: Optional[tuple[int, int, int]] = (64, 384, 384),
        samples_per_volume: Optional[int] = None,
        augment: Optional[bool] = None,
        allow_z_flip: bool = False,
        return_psf: bool = True,
        return_seg: bool = False,
        train_fg_prob: float = 0.75,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(train_fg_prob) <= 1.0):
            raise ValueError(f"train_fg_prob must be in [0.0, 1.0], got {train_fg_prob}")
        self.data_root = Path(data_root)
        self.split = split
        self.crop_zyx = tuple(int(v) for v in crop_zyx) if crop_zyx is not None else None
        self.samples_per_volume = (
            int(samples_per_volume)
            if samples_per_volume is not None
            else (4 if split == "train" else 1)
        )
        self.augment = (split == "train") if augment is None else bool(augment)
        self.allow_z_flip = bool(allow_z_flip)
        self.return_psf = bool(return_psf)
        self.return_seg = bool(return_seg)
        self.train_fg_prob = float(train_fg_prob)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        if isinstance(split_index_path, dict):
            payload = split_index_path
        else:
            payload = json.loads(Path(split_index_path).read_text(encoding="utf-8"))

        raw_records = payload.get("volumes", [])
        ds_filter = set(datasets) if datasets is not None else None
        cond_filter = set(conditions) if conditions is not None else None

        self.records: list[VolumeRecord] = []
        for item in raw_records:
            if item.get("split") != split:
                continue
            if ds_filter is not None and item.get("dataset") not in ds_filter:
                continue
            if cond_filter is not None and item.get("condition") not in cond_filter:
                continue
            self.records.append(VolumeRecord.from_dict(item))

        if not self.records:
            raise ValueError(
                f"No volumes matched split={split!r}, datasets={datasets}, conditions={conditions}"
            )

        self._tar_cache: dict[str, _TarShardIndex] = {}
        self._fg_grid_cache: dict[tuple[str, str], Optional[tuple[np.ndarray, int, int]]] = {}

    def __len__(self) -> int:
        return len(self.records) * self.samples_per_volume

    def _load_array(self, relpath: str, shard_name: str) -> np.ndarray:
        disk_path = self.data_root / relpath
        if disk_path.exists():
            return np.load(disk_path, mmap_mode="r")
        if shard_name:
            tar_path = self.data_root / shard_name
            if tar_path.exists():
                if shard_name not in self._tar_cache:
                    self._tar_cache[shard_name] = _TarShardIndex(tar_path)
                return self._tar_cache[shard_name].read_npy(relpath)
        raise FileNotFoundError(
            f"Could not find volume '{relpath}' unpacked at {disk_path} or inside shard '{shard_name}'"
        )

    def _get_fg_grid(
        self, rec: VolumeRecord, gt_full: np.ndarray
    ) -> Optional[tuple[np.ndarray, int, int]]:
        """Lazily build and cache a coarse foreground PMF from training ground truth."""
        assert self.split == "train", "Foreground sampling is restricted to split=='train'."
        assert rec.gt_relpath is not None
        cache_key = (rec.gt_relpath, rec.shard_name)
        if cache_key in self._fg_grid_cache:
            return self._fg_grid_cache[cache_key]

        z_gt, h_gt, w_gt = gt_full.shape
        gh = min(32, max(1, h_gt))
        gw = min(32, max(1, w_gt))
        bh = max(1, h_gt // gh)
        bw = max(1, w_gt // gw)
        gh = max(1, h_gt // bh)
        gw = max(1, w_gt // bw)
        h_trim = gh * bh
        w_trim = gw * bw

        n_z = min(8, z_gt)
        z_indices = np.linspace(0, z_gt - 1, n_z, dtype=int)
        slices = np.stack(
            [np.asarray(gt_full[zi, :h_trim, :w_trim], dtype=np.float32) for zi in z_indices],
            axis=0,
        )
        map_2d = slices.reshape(n_z, gh, bh, gw, bw).mean(axis=(0, 2, 4))

        p65 = float(np.percentile(map_2d, 65.0))
        weights = np.where(map_2d > p65, map_2d - p65, 0.0).astype(np.float64)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 1e-12:
            result = None
        else:
            probs = (weights / total).ravel()
            probs = probs / probs.sum()
            result = (probs, gh, gw)

        self._fg_grid_cache[cache_key] = result
        return result

    def _choose_crop_origin(
        self,
        vol_shape: tuple[int, int, int],
        deterministic: bool,
        rec: Optional[VolumeRecord] = None,
        gt_full: Optional[np.ndarray] = None,
    ) -> tuple[int, int, int]:
        assert self.crop_zyx is not None
        z, h, w = vol_shape
        cz, cy, cx = self.crop_zyx
        max_z = max(0, z - cz)
        max_y = max(0, h - cy)
        max_x = max(0, w - cx)
        if deterministic or self.split != "train":
            return max_z // 2, max_y // 2, max_x // 2

        z0 = int(self._rng.integers(0, max_z + 1)) if max_z > 0 else 0

        if (
            self.train_fg_prob > 0.0
            and rec is not None
            and rec.gt_relpath is not None
            and gt_full is not None
            and (max_y > 0 or max_x > 0)
            and float(self._rng.random()) < self.train_fg_prob
        ):
            fg = self._get_fg_grid(rec, gt_full)
            if fg is not None:
                probs, gh, gw = fg
                flat_idx = int(self._rng.choice(probs.size, p=probs))
                gy, gx = divmod(flat_idx, gw)
                yc = (gy + float(self._rng.random())) * (h / float(gh))
                xc = (gx + float(self._rng.random())) * (w / float(gw))
                y0 = int(np.clip(round(yc - 0.5 * cy), 0, max_y))
                x0 = int(np.clip(round(xc - 0.5 * cx), 0, max_x))
                return z0, y0, x0

        y0 = int(self._rng.integers(0, max_y + 1)) if max_y > 0 else 0
        x0 = int(self._rng.integers(0, max_x + 1)) if max_x > 0 else 0
        return z0, y0, x0

    def _apply_xy_augment(
        self, arrays: list[Optional[np.ndarray]]
    ) -> list[Optional[np.ndarray]]:
        flip_y = bool(self._rng.integers(0, 2))
        flip_x = bool(self._rng.integers(0, 2))
        k_rot = int(self._rng.integers(0, 4))
        flip_z = bool(self._rng.integers(0, 2)) if self.allow_z_flip else False

        out: list[Optional[np.ndarray]] = []
        for arr in arrays:
            if arr is None:
                out.append(None)
                continue
            a = arr
            if flip_y:
                a = np.flip(a, axis=1)
            if flip_x:
                a = np.flip(a, axis=2)
            if k_rot > 0:
                a = np.rot90(a, k=k_rot, axes=(1, 2))
            if flip_z:
                a = np.flip(a, axis=0)
            out.append(np.ascontiguousarray(a))
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx % len(self.records)]
        low_full = self._load_array(rec.low_relpath, rec.shard_name)
        gt_full = (
            self._load_array(rec.gt_relpath, rec.shard_name)
            if rec.gt_relpath is not None
            else None
        )
        seg_full = (
            self._load_array(rec.seg_relpath, rec.shard_name)
            if (self.return_seg and rec.seg_relpath is not None)
            else None
        )

        z_full, h_full, w_full = low_full.shape
        if self.crop_zyx is not None:
            deterministic = self.split != "train"
            gt_for_crop = gt_full if self.split == "train" else None
            z0, y0, x0 = self._choose_crop_origin(
                (z_full, h_full, w_full),
                deterministic=deterministic,
                rec=rec if self.split == "train" else None,
                gt_full=gt_for_crop,
            )
            low_patch = pad_or_crop_3d(low_full, z0, y0, x0, self.crop_zyx)
            if gt_full is not None:
                sy = max(1, gt_full.shape[1] // max(low_full.shape[1], 1))
                sx = max(1, gt_full.shape[2] // max(low_full.shape[2], 1))
                sz = max(1, gt_full.shape[0] // max(low_full.shape[0], 1))
                gt_crop = (
                    self.crop_zyx[0] * sz,
                    self.crop_zyx[1] * sy,
                    self.crop_zyx[2] * sx,
                )
                gt_patch = pad_or_crop_3d(gt_full, z0 * sz, y0 * sy, x0 * sx, gt_crop)
            else:
                gt_patch = None
            seg_patch = (
                pad_or_crop_3d(seg_full, z0, y0, x0, self.crop_zyx)
                if seg_full is not None
                else None
            )
            crop_z = self.crop_zyx[0]
        else:
            z0 = 0
            crop_z = z_full
            low_patch = np.asarray(low_full)
            gt_patch = np.asarray(gt_full) if gt_full is not None else None
            seg_patch = np.asarray(seg_full) if seg_full is not None else None

        if self.augment:
            low_patch, gt_patch, seg_patch = self._apply_xy_augment(
                [low_patch, gt_patch, seg_patch]
            )
        else:
            low_patch = np.ascontiguousarray(low_patch)
            gt_patch = np.ascontiguousarray(gt_patch) if gt_patch is not None else None
            seg_patch = np.ascontiguousarray(seg_patch) if seg_patch is not None else None

        z_coords = compute_z_coords(z_start=z0, crop_z=crop_z, z_full=z_full)

        sample: dict[str, Any] = {
            "low": torch.from_numpy(low_patch.astype(np.float32, copy=False)).unsqueeze(0),
            "z_coords": torch.from_numpy(z_coords),
            "z_start": int(z0),
            "z_full": int(z_full),
            "volume_id": rec.volume_id,
            "specimen_id": rec.specimen_id,
            "roi_id": rec.roi_id,
            "dataset": rec.dataset,
            "condition": rec.condition,
            "organelle": rec.organelle,
            "modality": rec.modality,
            "is_ood": rec.is_ood,
        }
        if gt_patch is not None:
            sample["gt"] = torch.from_numpy(gt_patch.astype(np.float32, copy=False)).unsqueeze(0)
        if seg_patch is not None:
            sample["seg"] = torch.from_numpy(seg_patch.astype(np.int64, copy=False))
        if self.return_psf and rec.psf_relpath is not None:
            psf_arr = self._load_array(rec.psf_relpath, rec.shard_name).astype(np.float32, copy=False)
            psf_sum = float(psf_arr.sum())
            if psf_sum > 0:
                psf_arr = psf_arr / psf_sum
            sample["psf"] = torch.from_numpy(np.ascontiguousarray(psf_arr))

        return sample


def make_synthetic_fluorescence_phantom(
    shape: tuple[int, int, int] = (16, 64, 64),
    seed: int = 0,
) -> torch.Tensor:
    """Create a structured 3D fluorescence phantom (filaments + puncta + cellular texture) in ``[0, 1]``.

    Returns a float32 tensor of shape ``(1, Z, H, W)``.
    """
    Z, H, W = shape
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    zz = torch.linspace(-1.0, 1.0, Z)[:, None, None]
    yy = torch.linspace(-1.0, 1.0, H)[None, :, None]
    xx = torch.linspace(-1.0, 1.0, W)[None, None, :]

    vol = torch.zeros((Z, H, W), dtype=torch.float32)

    for k in range(5):
        phase_y = (k - 2.0) * 0.30
        phase_z = (k - 2.0) * 0.24
        freq = 2.0 + 0.6 * k
        dy = yy - (phase_y + 0.32 * torch.sin(freq * xx + k))
        dz = zz - (phase_z + 0.22 * torch.cos(1.4 * xx - k))
        vol = vol + 0.65 * torch.exp(-(dy**2 / 0.0035 + dz**2 / 0.016))

    n_beads = 30
    z_lo, z_hi = (1, max(2, Z - 1)) if Z > 2 else (0, 1)
    h_lo, h_hi = (2, max(3, H - 2)) if H > 4 else (0, H)
    w_lo, w_hi = (2, max(3, W - 2)) if W > 4 else (0, W)
    bz = torch.randint(z_lo, z_hi, (n_beads,), generator=gen)
    by = torch.randint(h_lo, h_hi, (n_beads,), generator=gen)
    bx = torch.randint(w_lo, w_hi, (n_beads,), generator=gen)
    amps = 0.4 + 0.6 * torch.rand((n_beads,), generator=gen)
    for i in range(n_beads):
        vol[bz[i], by[i], bx[i]] += float(amps[i].item())

    speckle = torch.rand((1, 1, Z, H, W), generator=gen)
    k_small = make_gaussian_psf_3d(shape=(3, 3, 3), sigma_z=0.6, sigma_xy=0.6)
    speckle_s = fft_convolve_3d(speckle, k_small, boundary="reflect")[0, 0]
    vol = vol + 0.25 * speckle_s

    vol = vol - vol.min()
    vol = vol / torch.clamp(vol.max(), min=1e-6)
    return vol.unsqueeze(0)  # (1, Z, H, W)


class SyntheticMicroscopy3DDataset(Dataset):
    """Zero-external-data 3D fluorescence dataset degraded by anisotropic OTF + depth PG noise."""

    def __init__(
        self,
        num_samples: int = 4,
        volume_shape: tuple[int, int, int] = (16, 64, 64),
        psf_shape: tuple[int, int, int] = (7, 7, 7),
        sigma_z: float = 2.0,
        sigma_xy: float = 1.0,
        photon_scale: float = 80.0,
        read_sigma: float = 0.02,
        alpha_top: float = 1.0,
        alpha_bottom: float = 0.30,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.num_samples = int(num_samples)
        self.volume_shape = volume_shape
        self.psf = make_gaussian_psf_3d(shape=psf_shape, sigma_z=sigma_z, sigma_xy=sigma_xy)
        z = volume_shape[0]
        self.z_coords = torch.linspace(0.0, 1.0, steps=z, dtype=torch.float32)
        alpha_z = depth_attenuation_profile(z, alpha_top=alpha_top, alpha_bottom=alpha_bottom)

        gts: list[torch.Tensor] = []
        lows: list[torch.Tensor] = []
        for idx in range(self.num_samples):
            sample_seed = int(seed) + idx * 101
            gt = make_synthetic_fluorescence_phantom(volume_shape, seed=sample_seed)
            blurred = fft_convolve_3d(gt.unsqueeze(0), self.psf, boundary="reflect")
            gen = torch.Generator(device="cpu").manual_seed(sample_seed + 17)
            noisy = simulate_depth_poisson_gaussian(
                blurred,
                alpha_z=alpha_z,
                photon_scale=photon_scale,
                read_sigma=read_sigma,
                bg=0.02,
                generator=gen,
            )
            low = torch.clamp(noisy.squeeze(0), 0.0, 1.5)
            gts.append(gt)
            lows.append(low)

        self.x_gt = torch.stack(gts, dim=0)  # (N, 1, Z, H, W)
        self.y = torch.stack(lows, dim=0)    # (N, 1, Z, H, W)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "y": self.y[idx],
            "x_gt": self.x_gt[idx],
            "psf": self.psf,
            "z_coords": self.z_coords,
        }
