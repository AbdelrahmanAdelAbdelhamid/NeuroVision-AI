"""
inference.py
------------
Full-brain 3D sliding-window inference with Test-Time Augmentation (TTA) for BraTS 2020.
Features:
  - Loads model architecture & weights directly from checkpoint (outputs/checkpoints/best.pt)
  - MONAI Gaussian-weighted sliding_window_inference over the full cropped brain (4 GB VRAM safe)
  - Optional 4-view 3D flip TTA (original + H/W/D flips) averaged in probability space
  - Uncrops predicted mask back to original MRI shape (e.g., 240x240x155)
  - Remaps internal label 3 -> 4 when saving final BraTS segmentation masks
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
from monai.inferers import sliding_window_inference

import config
from models import build_model


def load_checkpoint_model(
    checkpoint_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load trained 3D model and metadata from a checkpoint file."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(getattr(config, "OUT_DIR", "outputs"))
    ckpt_path = Path(checkpoint_path) if checkpoint_path else (out_dir / "checkpoints" / "best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config")
    if not model_cfg:
        raise KeyError(f"'model_config' missing from checkpoint: {ckpt_path}")

    model = build_model(**model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _sw_infer_probs(
    model: torch.nn.Module,
    x: torch.Tensor,
    patch_size: Tuple[int, int, int],
    overlap: float,
    sw_batch_size: int,
    use_amp: bool,
) -> torch.Tensor:
    """Run sliding window inference on [1, 4, H, W, D] and return softmax probabilities."""
    with torch.amp.autocast("cuda", enabled=use_amp):
        logits = sliding_window_inference(
            inputs=x,
            roi_size=patch_size,
            sw_batch_size=sw_batch_size,
            predictor=model,
            overlap=overlap,
            mode="gaussian",
            padding_mode="constant",
            cval=0.0,
        )
        if logits.shape[1] == 3:
            probs = torch.sigmoid(logits.float())
        else:
            probs = torch.softmax(logits.float(), dim=1)
    return probs


@torch.no_grad()
def predict_volume_probs(
    model: torch.nn.Module,
    image_4d: np.ndarray | torch.Tensor,
    patch_size: Tuple[int, int, int] = (96, 96, 96),
    overlap: float = 0.5,
    sw_batch_size: int = 2,
    use_tta: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    Predict 4-class probability map (4, H, W, D) for a full 3D brain volume.

    Parameters
    ----------
    image_4d : np.ndarray or torch.Tensor
        Preprocessed volume of shape (4, H, W, D).
    use_tta : bool
        If True, averages probabilities across original + 3 single-axis 3D flips.
    """
    if device is None:
        device = next(model.parameters()).device
    use_amp = device.type == "cuda"

    if isinstance(image_4d, np.ndarray):
        x = torch.from_numpy(np.ascontiguousarray(image_4d, dtype=np.float32))
    else:
        x = image_4d.float()

    if x.ndim == 4:
        x = x.unsqueeze(0)  # [1, 4, H, W, D]
    x = x.to(device, non_blocking=True)

    probs_sum = _sw_infer_probs(model, x, patch_size, overlap, sw_batch_size, use_amp)
    n_views = 1

    if use_tta:
        # Spatial axes for [B, C, H, W, D] are 2, 3, 4
        for axis in (2, 3, 4):
            x_flip = torch.flip(x, dims=(axis,))
            p_flip = _sw_infer_probs(model, x_flip, patch_size, overlap, sw_batch_size, use_amp)
            probs_sum += torch.flip(p_flip, dims=(axis,))
            n_views += 1

    probs_avg = (probs_sum / n_views).squeeze(0).cpu().numpy().astype(np.float32)
    return probs_avg


def postprocess_brats_mask(
    mask: np.ndarray,
    min_wt_voxels: int = 50,
    min_et_voxels: int = 50,
) -> np.ndarray:
    """Remove tiny isolated WT islands and convert tiny ET specks (< min_et_voxels) to NCR (1)."""
    from scipy.ndimage import label as cc_label

    out = mask.astype(np.uint8, copy=True)

    # 1. Filter tiny isolated Whole Tumor connected components
    if min_wt_voxels > 0:
        wt = out > 0
        labeled, num = cc_label(wt)
        if num > 0:
            counts = np.bincount(labeled.ravel())
            keep = counts >= min_wt_voxels
            keep[0] = False
            out[~keep[labeled]] = 0

    # 2. Convert tiny isolated Enhancing Tumor components to NCR/NET (1)
    if min_et_voxels > 0:
        et = out == 3
        if np.any(et):
            labeled_et, num_et = cc_label(et)
            if num_et > 0:
                counts_et = np.bincount(labeled_et.ravel())
                small_et = (counts_et > 0) & (counts_et < min_et_voxels)
                small_et[0] = False
                out[small_et[labeled_et]] = 1

    return out


def probs_to_mask(
    probs: np.ndarray,
    threshold: float = 0.5,
    postprocess: bool = True,
) -> np.ndarray:
    """Convert 3-channel (WT, TC, ET) or 4-channel probability map to {0, 1, 2, 3} mask."""
    if probs.shape[0] == 3:
        mask = np.zeros(probs.shape[1:], dtype=np.uint8)
        mask[probs[0] > threshold] = 2
        mask[probs[1] > threshold] = 1
        mask[probs[2] > threshold] = 3
    else:
        mask = np.argmax(probs, axis=0).astype(np.uint8)

    if postprocess:
        mask = postprocess_brats_mask(mask)
    return mask


def predict_mask(
    model: torch.nn.Module,
    image_4d: np.ndarray | torch.Tensor,
    patch_size: Tuple[int, int, int] = (96, 96, 96),
    overlap: float = 0.5,
    sw_batch_size: int = 2,
    use_tta: bool = True,
    device: Optional[torch.device] = None,
    postprocess: bool = True,
) -> np.ndarray:
    """Predict integer mask (H, W, D) with internal model labels {0, 1, 2, 3}."""
    probs = predict_volume_probs(
        model=model,
        image_4d=image_4d,
        patch_size=patch_size,
        overlap=overlap,
        sw_batch_size=sw_batch_size,
        use_tta=use_tta,
        device=device,
    )
    return probs_to_mask(probs, postprocess=postprocess)


def predict_ensemble_mask(
    checkpoints: list[str | Path],
    image_4d: np.ndarray | torch.Tensor,
    overlap: float = 0.5,
    sw_batch_size: int = 2,
    use_tta: bool = True,
    device: Optional[torch.device] = None,
    postprocess: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Average probabilities across multiple checkpoints; returns (mask_0123, uncertainty_std)."""
    prob_maps = []
    for ckpt_p in checkpoints:
        m, ckpt = load_checkpoint_model(ckpt_p, device=device)
        ps = tuple(ckpt.get("patch_size", (96, 96, 96)))
        p = predict_volume_probs(
            model=m,
            image_4d=image_4d,
            patch_size=ps,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            use_tta=use_tta,
            device=device,
        )
        prob_maps.append(p)
        del m
    stacked = np.stack(prob_maps, axis=0)
    mean_probs = stacked.mean(axis=0)
    uncertainty = stacked.std(axis=0).mean(axis=0)
    return probs_to_mask(mean_probs, postprocess=postprocess), uncertainty


def remap_labels_for_brats(mask_0123: np.ndarray) -> np.ndarray:
    """Remap internal label 3 -> 4 (BraTS Enhancing Tumor convention) for saved outputs."""
    out = mask_0123.astype(np.uint8, copy=True)
    out[out == 3] = 4
    return out


def _parse_bbox(
    bbox: Iterable[int] | np.ndarray,
    cropped_shape: Tuple[int, int, int],
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Parse bbox into ((x0, x1), (y0, y1), (z0, z1)) regardless of (3,2) or (6,) layout."""
    arr = np.asarray(bbox, dtype=np.int64)
    if arr.shape == (3, 2):
        return (
            (int(arr[0, 0]), int(arr[0, 1])),
            (int(arr[1, 0]), int(arr[1, 1])),
            (int(arr[2, 0]), int(arr[2, 1])),
        )
    flat = arr.reshape(-1)
    if flat.size != 6:
        raise ValueError(f"Unexpected bbox shape: {arr.shape}")

    h, w, d = cropped_shape
    # Check [x0, x1, y0, y1, z0, z1]
    if (flat[1] - flat[0] == h) and (flat[3] - flat[2] == w) and (flat[5] - flat[4] == d):
        return (int(flat[0]), int(flat[1])), (int(flat[2]), int(flat[3])), (int(flat[4]), int(flat[5]))
    # Check [x0, y0, z0, x1, y1, z1]
    if (flat[3] - flat[0] == h) and (flat[4] - flat[1] == w) and (flat[5] - flat[2] == d):
        return (int(flat[0]), int(flat[3])), (int(flat[1]), int(flat[4])), (int(flat[2]), int(flat[5]))

    raise ValueError(f"Bbox {flat.tolist()} does not match cropped shape {cropped_shape}")


def uncrop_to_original(
    cropped_mask: np.ndarray,
    bbox: Iterable[int] | np.ndarray,
    orig_shape: Iterable[int],
) -> np.ndarray:
    """Restore a cropped 3D mask back to the original MRI volume shape."""
    shape_tuple = tuple(int(s) for s in orig_shape)
    (x0, x1), (y0, y1), (z0, z1) = _parse_bbox(bbox, cropped_mask.shape)
    full_mask = np.zeros(shape_tuple, dtype=cropped_mask.dtype)
    full_mask[x0:x1, y0:y1, z0:z1] = cropped_mask
    return full_mask


if __name__ == "__main__":
    from dataset import BraTSVolumeDataset

    print("Running inference.py sanity check...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint_model(device=device)
    patch_size = tuple(ckpt.get("patch_size", (96, 96, 96)))
    print(f"Loaded {ckpt['model_config']['model_name']} (epoch {ckpt.get('epoch')}) on {device}")

    vol_ds = BraTSVolumeDataset(split="val", limit=1)
    sample = vol_ds[0]

    t0 = time.time()
    pred_0123 = predict_mask(
        model=model,
        image_4d=sample["image"],
        patch_size=patch_size,
        overlap=0.5,
        sw_batch_size=2,
        use_tta=True,
        device=device,
    )
    elapsed = time.time() - t0

    pred_full = uncrop_to_original(pred_0123, sample["bbox"], sample["shape"])
    pred_brats = remap_labels_for_brats(pred_full)

    print(f"Case ID        : {sample['id']}")
    print(f"Cropped shape  : {tuple(pred_0123.shape)} | internal labels: {np.unique(pred_0123).tolist()}")
    print(f"Original shape : {tuple(pred_brats.shape)} | BraTS labels   : {np.unique(pred_brats).tolist()}")
    print(f"Inference time (with 4-view TTA): {elapsed:.2f}s")