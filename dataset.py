"""PyTorch 3D Patch & Volume Datasets for BraTS 2020 Segmentation.

Reads preprocessed `.npz` files from `outputs/preprocessed/` and patient-level
splits from `outputs/splits.json` (zero patient leakage).
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import config

DEFAULT_PATCH = (96, 96, 96)


def load_split_ids(split: str, splits_path: Optional[Path] = None) -> List[str]:
    """Load patient IDs for a given split ('train', 'val', or 'test')."""
    path = splits_path or (config.OUT_DIR / "splits.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if split not in data["splits"]:
        raise ValueError(f"Unknown split '{split}'. Expected one of {list(data['splits'].keys())}.")
    return list(data["splits"][split])


def pad_if_needed(
    image: np.ndarray,
    label: np.ndarray,
    patch_size: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-pad (4, H, W, D) image and (H, W, D) label if any axis is smaller than patch_size."""
    _, h, w, d = image.shape
    ph, pw, pd_ = patch_size
    pad_h = max(ph - h, 0)
    pad_w = max(pw - w, 0)
    pad_d = max(pd_ - d, 0)
    if pad_h == 0 and pad_w == 0 and pad_d == 0:
        return image, label

    pad_dims = (
        (pad_h // 2, pad_h - pad_h // 2),
        (pad_w // 2, pad_w - pad_w // 2),
        (pad_d // 2, pad_d - pad_d // 2),
    )
    image = np.pad(image, ((0, 0),) + pad_dims, mode="constant", constant_values=0.0)
    label = np.pad(label, pad_dims, mode="constant", constant_values=0)
    return image, label


def sample_patch_coords(
    label: np.ndarray,
    patch_size: Tuple[int, int, int],
    fg_prob: float,
    rng: np.random.Generator,
) -> Tuple[int, int, int]:
    """Sample top-left-front (z0, y0, x0) crop coordinates, focusing on tumour with probability fg_prob."""
    h, w, d = label.shape
    ph, pw, pd_ = patch_size
    max_x, max_y, max_z = h - ph, w - pw, d - pd_

    if rng.random() < fg_prob:
        et_idx = np.argwhere(label == 3)
        if len(et_idx) > 0 and rng.random() < 0.40:
            fg_idx = et_idx
        else:
            fg_idx = np.argwhere(label > 0)
        if len(fg_idx) > 0:
            cx, cy, cz = fg_idx[rng.integers(0, len(fg_idx))]
            # Add jitter around selected tumour voxel so the tumour is not always dead-center
            jx = int(rng.integers(-ph // 4, ph // 4 + 1))
            jy = int(rng.integers(-pw // 4, pw // 4 + 1))
            jz = int(rng.integers(-pd_ // 4, pd_ // 4 + 1))
            x0 = int(np.clip(cx - ph // 2 + jx, 0, max_x))
            y0 = int(np.clip(cy - pw // 2 + jy, 0, max_y))
            z0 = int(np.clip(cz - pd_ // 2 + jz, 0, max_z))
            return x0, y0, z0

    x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
    y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
    z0 = int(rng.integers(0, max_z + 1)) if max_z > 0 else 0
    return x0, y0, z0


def augment_3d(
    image: np.ndarray,
    label: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply fast 3D spatial & intensity augmentations (preserves background == 0)."""
    # 1. Random flips along spatial axes (H, W, D)
    for axis in (1, 2, 3):
        if rng.random() < 0.5:
            image = np.flip(image, axis=axis)
            label = np.flip(label, axis=axis - 1)

    # 2. Random 90-degree rotation in the axial (H, W) plane
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        image = np.rot90(image, k=k, axes=(1, 2))
        label = np.rot90(label, k=k, axes=(0, 1))

    # Ensure contiguous arrays after flip/rot90
    image = np.ascontiguousarray(image, dtype=np.float32)
    label = np.ascontiguousarray(label, dtype=np.int64)

    # 3. Per-channel intensity scale & shift inside non-zero brain mask
    brain = (image != 0).any(axis=0)
    if brain.any():
        if rng.random() < 0.5:
            for c in range(image.shape[0]):
                scale = float(rng.uniform(0.90, 1.10))
                shift = float(rng.uniform(-0.10, 0.10))
                image[c, brain] = image[c, brain] * scale + shift

        # 4. Gamma / contrast adjustment inside brain mask
        if rng.random() < 0.35:
            gamma = float(rng.uniform(0.75, 1.35))
            for c in range(image.shape[0]):
                v = image[c, brain]
                v_min, v_max = float(v.min()), float(v.max())
                rng_span = v_max - v_min
                if rng_span > 1e-5:
                    v_norm = np.clip((v - v_min) / rng_span, 0.0, 1.0)
                    image[c, brain] = (np.power(v_norm, gamma) * rng_span) + v_min

        # 5. Smooth 3D bias-field intensity gradient
        if rng.random() < 0.25:
            ax = int(rng.integers(0, 3))
            dim_len = image.shape[ax + 1]
            ramp = np.linspace(float(rng.uniform(0.88, 1.0)), float(rng.uniform(1.0, 1.12)), dim_len, dtype=np.float32)
            shape = [1, 1, 1, 1]
            shape[ax + 1] = dim_len
            image[:, brain] *= ramp.reshape(shape).broadcast_to(image.shape)[:, brain] if False else 1.0
            field = np.broadcast_to(ramp.reshape(shape), image.shape)
            image[:, brain] *= field[:, brain]

        # 6. Mild Gaussian noise inside brain mask
        if rng.random() < 0.3:
            sigma = float(rng.uniform(0.01, 0.05))
            noise = rng.normal(0.0, sigma, size=image[:, brain].shape).astype(np.float32)
            image[:, brain] += noise

    return image, label


class BraTSPatchDataset(Dataset):
    """3D Patch Dataset for training/validation with tumour-focused sampling."""

    def __init__(
        self,
        split: str = "train",
        patch_size: Tuple[int, int, int] = DEFAULT_PATCH,
        patches_per_case: int = 1,
        fg_prob: float = 0.35,
        augment: Optional[bool] = None,
        prep_dir: Optional[Path] = None,
        splits_path: Optional[Path] = None,
        limit: int = 0,
        seed: int = config.SEED,
    ):
        self.split = split
        self.patch_size = tuple(patch_size)
        self.patches_per_case = max(1, int(patches_per_case))
        self.fg_prob = float(fg_prob) if split == "train" else 0.5
        self.augment = (split == "train") if augment is None else bool(augment)
        self.prep_dir = prep_dir or (config.OUT_DIR / "preprocessed")
        self.rng = np.random.default_rng(seed)

        ids = load_split_ids(split, splits_path)
        self.files = [self.prep_dir / f"{cid}.npz" for cid in ids if (self.prep_dir / f"{cid}.npz").exists()]
        if limit > 0:
            self.files = self.files[:limit]
        if not self.files:
            raise FileNotFoundError(f"No preprocessed .npz files found for split='{split}' in {self.prep_dir}")

    def __len__(self) -> int:
        return len(self.files) * self.patches_per_case

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_path = self.files[idx % len(self.files)]
        with np.load(case_path) as data:
            image = data["image"].astype(np.float32)
            label = data["label"].astype(np.int64)

        image, label = pad_if_needed(image, label, self.patch_size)
        x0, y0, z0 = sample_patch_coords(label, self.patch_size, self.fg_prob, self.rng)
        ph, pw, pd_ = self.patch_size

        img_patch = image[:, x0 : x0 + ph, y0 : y0 + pw, z0 : z0 + pd_]
        lbl_patch = label[x0 : x0 + ph, y0 : y0 + pw, z0 : z0 + pd_]

        if self.augment:
            img_patch, lbl_patch = augment_3d(img_patch, lbl_patch, self.rng)
        else:
            img_patch = np.ascontiguousarray(img_patch, dtype=np.float32)
            lbl_patch = np.ascontiguousarray(lbl_patch, dtype=np.int64)

        return {
            "image": torch.from_numpy(img_patch),
            "label": torch.from_numpy(lbl_patch),
            "id": case_path.stem,
        }


class BraTSVolumeDataset(Dataset):
    """Full-volume Dataset for sliding-window inference, evaluation, and volumetry."""

    def __init__(
        self,
        split: str = "val",
        prep_dir: Optional[Path] = None,
        splits_path: Optional[Path] = None,
        limit: int = 0,
    ):
        self.split = split
        self.prep_dir = prep_dir or (config.OUT_DIR / "preprocessed")
        ids = load_split_ids(split, splits_path)
        self.files = [self.prep_dir / f"{cid}.npz" for cid in ids if (self.prep_dir / f"{cid}.npz").exists()]
        if limit > 0:
            self.files = self.files[:limit]
        if not self.files:
            raise FileNotFoundError(f"No preprocessed .npz files found for split='{split}' in {self.prep_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        case_path = self.files[idx]
        with np.load(case_path) as data:
            image = data["image"].astype(np.float32)
            label = data["label"].astype(np.int64)
            bbox = data["bbox"].astype(np.int64)
            orig_shape = data["shape"].astype(np.int64)
            voxel = data["voxel"].astype(np.float32)

        return {
            "id": case_path.stem,
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "label": torch.from_numpy(np.ascontiguousarray(label)),
            "bbox": bbox,
            "shape": orig_shape,
            "voxel": voxel,
        }


def make_loaders(
    batch_size: int = 2,
    patch_size: Tuple[int, int, int] = DEFAULT_PATCH,
    patches_per_case: int = 2,
    fg_prob: float = 0.35,
    num_workers: int = 0,
    limit: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders ready for 4 GB VRAM training."""
    train_ds = BraTSPatchDataset(
        split="train",
        patch_size=patch_size,
        patches_per_case=patches_per_case,
        fg_prob=fg_prob,
        augment=True,
        limit=limit,
    )
    val_ds = BraTSPatchDataset(
        split="val",
        patch_size=patch_size,
        patches_per_case=1,
        fg_prob=0.5,
        augment=False,
        limit=limit,
    )
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
    )
    return train_loader, val_loader


if __name__ == "__main__":
    print("Running dataset.py sanity check...")
    tr_loader, va_loader = make_loaders(batch_size=2, patches_per_case=1, limit=4)
    batch = next(iter(tr_loader))
    print("Train batch image:", tuple(batch["image"].shape), batch["image"].dtype)
    print("Train batch label:", tuple(batch["label"].shape), batch["label"].dtype)
    print("Unique labels in batch:", torch.unique(batch["label"]).tolist())
    print("Case IDs:", batch["id"])

    vol_ds = BraTSVolumeDataset(split="val", limit=2)
    sample = vol_ds[0]
    print("Full volume sample:", sample["id"], tuple(sample["image"].shape), "voxel:", sample["voxel"].tolist())