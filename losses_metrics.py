"""
losses_metrics.py
-----------------
Loss functions and BraTS evaluation metrics (WT / TC / ET) for 3D brain tumor segmentation.

Label convention inside PyTorch/MONAI models:
  0 = Background
  1 = NCR / NET (Necrotic & Non-Enhancing Tumor Core)
  2 = ED (Peritumoral Edema)
  3 = ET (Enhancing Tumor — remapped from BraTS label 4 during preprocessing)

BraTS Evaluation Regions:
  WT (Whole Tumor)     = {1, 2, 3}
  TC (Tumor Core)      = {1, 3}
  ET (Enhancing Tumor) = {3}

Empty-class rule (critical for LGG cases where ET may be absent):
  - If both GT and Pred are empty -> Dice = 1.0, HD95 = 0.0
  - If only one is empty         -> Dice = 0.0, HD95 = NaN
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from monai.losses import DiceCELoss, DiceFocalLoss, DiceLoss
from scipy.ndimage import binary_erosion, distance_transform_edt


SUPPORTED_LOSSES = ("region_dice_bce", "dice_ce", "dice", "dice_focal")


class RegionDiceBCELoss(nn.Module):
    """
    BraTS Region-Based Loss: predicts 3 overlapping sigmoid channels (WT, TC, ET)
    using batch-level Soft Dice + Binary Cross-Entropy with Logits.
    """

    def __init__(self, lambda_dice: float = 1.0, lambda_bce: float = 1.0) -> None:
        super().__init__()
        self.dice = DiceLoss(
            include_background=True,
            to_onehot_y=False,
            sigmoid=True,
            batch=True,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
        )
        self.bce = nn.BCEWithLogitsLoss()
        self.lambda_dice = float(lambda_dice)
        self.lambda_bce = float(lambda_bce)

    @staticmethod
    def _encode_regions(target: torch.Tensor) -> torch.Tensor:
        if target.ndim == 5 and target.shape[1] == 1:
            t = target[:, 0]
        else:
            t = target
        wt = (t > 0).float()
        tc = ((t == 1) | (t == 3)).float()
        et = (t == 3).float()
        return torch.stack([wt, tc, et], dim=1)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        regions = self._encode_regions(target)
        return self.lambda_dice * self.dice(logits, regions) + self.lambda_bce * self.bce(logits, regions)


def build_loss(
    loss_name: str = "dice_ce",
    include_background: bool = False,
    lambda_dice: float = 1.0,
    lambda_ce: float = 1.0,
) -> nn.Module:
    """
    Build segmentation loss for 4-class (0, 1, 2, 3) 3D logits + integer target masks.
    """
    name = loss_name.lower().strip()
    if name == "region_dice_bce":
        return RegionDiceBCELoss(lambda_dice=lambda_dice, lambda_bce=lambda_ce)
    if name == "dice_ce":
        return DiceCELoss(
            include_background=include_background,
            to_onehot_y=True,
            softmax=True,
            lambda_dice=lambda_dice,
            lambda_ce=lambda_ce,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
        )
    if name == "dice":
        return DiceLoss(
            include_background=include_background,
            to_onehot_y=True,
            softmax=True,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
        )
    if name == "dice_focal":
        return DiceFocalLoss(
            include_background=include_background,
            to_onehot_y=True,
            softmax=True,
            lambda_dice=lambda_dice,
            lambda_focal=lambda_ce,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
        )
    raise ValueError(
        f"Unsupported loss '{loss_name}'. Choose from: {SUPPORTED_LOSSES}"
    )


def get_brats_regions_np(mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract binary WT, TC, ET masks from a 3D integer label volume (0,1,2,3)."""
    return {
        "WT": (mask > 0),
        "TC": (mask == 1) | (mask == 3),
        "ET": (mask == 3),
    }


def get_brats_regions_torch(mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Extract binary WT, TC, ET masks from a torch integer tensor [B, D, H, W]."""
    return {
        "WT": (mask > 0),
        "TC": (mask == 1) | (mask == 3),
        "ET": (mask == 3),
    }


def compute_dice_binary(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """Compute Dice score for two binary numpy arrays with empty-class handling."""
    pred_sum = int(np.count_nonzero(pred_bin))
    gt_sum = int(np.count_nonzero(gt_bin))

    if gt_sum == 0 and pred_sum == 0:
        return 1.0
    if gt_sum == 0 or pred_sum == 0:
        return 0.0

    intersection = int(np.count_nonzero(pred_bin & gt_bin))
    return float((2.0 * intersection) / (pred_sum + gt_sum))


def _surface_voxels(mask_bin: np.ndarray) -> np.ndarray:
    """Extract 1-voxel surface boundary of a binary 3D mask."""
    eroded = binary_erosion(mask_bin, iterations=1, border_value=0)
    return mask_bin ^ eroded


def compute_hd95_binary(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """
    Compute 95th-percentile Hausdorff Distance (mm) between two 3D binary masks.
    Empty-class rule:
      - Both empty -> 0.0
      - Only one empty -> NaN
    """
    pred_sum = int(np.count_nonzero(pred_bin))
    gt_sum = int(np.count_nonzero(gt_bin))

    if gt_sum == 0 and pred_sum == 0:
        return 0.0
    if gt_sum == 0 or pred_sum == 0:
        return float("nan")

    pred_surf = _surface_voxels(pred_bin)
    gt_surf = _surface_voxels(gt_bin)

    # Fallback if a tiny mask vanishes under erosion
    if not np.any(pred_surf):
        pred_surf = pred_bin
    if not np.any(gt_surf):
        gt_surf = gt_bin

    dt_gt = distance_transform_edt(~gt_surf, sampling=voxel_spacing)
    dt_pred = distance_transform_edt(~pred_surf, sampling=voxel_spacing)

    d_pred_to_gt = dt_gt[pred_surf]
    d_gt_to_pred = dt_pred[gt_surf]
    all_distances = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    return float(np.percentile(all_distances, 95))


def evaluate_case_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    voxel_spacing: Iterable[float] = (1.0, 1.0, 1.0),
    compute_hd95: bool = True,
) -> Dict[str, float]:
    """
    Evaluate a single 3D patient prediction against ground truth.
    Returns keys matching outputs/eval/metrics.csv:
      dice_wt, dice_tc, dice_et, hd95_wt, hd95_tc, hd95_et
    """
    spacing = tuple(float(v) for v in voxel_spacing)
    pred_regs = get_brats_regions_np(pred_mask)
    gt_regs = get_brats_regions_np(gt_mask)

    metrics: Dict[str, float] = {}
    for region, key in (("WT", "wt"), ("TC", "tc"), ("ET", "et")):
        p = pred_regs[region]
        g = gt_regs[region]
        metrics[f"dice_{key}"] = compute_dice_binary(p, g)
        if compute_hd95:
            metrics[f"hd95_{key}"] = compute_hd95_binary(p, g, voxel_spacing=spacing)
    return metrics


@torch.no_grad()
def compute_batch_dice(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> Dict[str, float]:
    """
    Fast batch-level mean Dice across WT, TC, ET on GPU/CPU for training & validation logs.

    Parameters
    ----------
    logits : torch.Tensor
        Model output [B, 4, D, H, W].
    targets : torch.Tensor
        Ground truth labels [B, D, H, W] or [B, 1, D, H, W] with values {0,1,2,3}.
    """
    if targets.ndim == 5 and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    if logits.shape[1] == 3:
        probs = torch.sigmoid(logits)
        pred_regs = {
            "WT": probs[:, 0] > 0.5,
            "TC": probs[:, 1] > 0.5,
            "ET": probs[:, 2] > 0.5,
        }
    else:
        preds = torch.argmax(logits, dim=1)  # [B, D, H, W]
        pred_regs = get_brats_regions_torch(preds)
    gt_regs = get_brats_regions_torch(targets)

    batch_size = targets.shape[0]
    out: Dict[str, float] = {}
    region_means = []

    for region, key in (("WT", "wt"), ("TC", "tc"), ("ET", "et")):
        p = pred_regs[region].reshape(batch_size, -1)
        g = gt_regs[region].reshape(batch_size, -1)

        p_sum = p.sum(dim=1).float()
        g_sum = g.sum(dim=1).float()
        inter = (p & g).sum(dim=1).float()

        both_empty = (p_sum == 0) & (g_sum == 0)
        denom = p_sum + g_sum
        dice = torch.where(
            both_empty,
            torch.ones_like(denom),
            torch.where(denom > 0, (2.0 * inter) / denom.clamp(min=1e-6), torch.zeros_like(denom)),
        )
        val = float(dice.mean().item())
        out[f"dice_{key}"] = val
        region_means.append(val)

    out["dice_mean"] = float(sum(region_means) / len(region_means))
    return out


if __name__ == "__main__":
    print("Running losses_metrics.py sanity check...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Loss & gradient check
    criterion = build_loss("dice_ce")
    logits = torch.randn(2, 4, 32, 32, 32, device=device, requires_grad=True)
    targets = torch.randint(0, 4, (2, 1, 32, 32, 32), device=device)
    loss = criterion(logits, targets)
    loss.backward()
    print(f"DiceCE loss: {loss.item():.4f} | grad ok: {logits.grad is not None}")

    # 2) Batch Dice check
    batch_scores = compute_batch_dice(logits.detach(), targets)
    print("Batch Dice:", {k: round(v, 4) for k, v in batch_scores.items()})

    # 3) Empty-class rule check (ET = 0 in both GT and Pred)
    gt_empty_et = np.zeros((32, 32, 32), dtype=np.uint8)
    gt_empty_et[8:16, 8:16, 8:16] = 2  # Edema only (WT=1, TC=0, ET=0)
    pred_exact = gt_empty_et.copy()
    m_exact = evaluate_case_metrics(pred_exact, gt_empty_et)
    print("Empty ET (exact match):", m_exact)

    pred_fp_et = gt_empty_et.copy()
    pred_fp_et[10:12, 10:12, 10:12] = 3  # False positive ET
    m_fp = evaluate_case_metrics(pred_fp_et, gt_empty_et)
    print("Empty ET (false positive):", m_fp)

def compute_brats_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Tuple[float, float, float]:
    """Return (dice_wt, dice_tc, dice_et) for two 3D integer label volumes."""
    p_reg = get_brats_regions_np(pred_mask)
    g_reg = get_brats_regions_np(gt_mask)
    return (
        compute_dice_binary(p_reg["WT"], g_reg["WT"]),
        compute_dice_binary(p_reg["TC"], g_reg["TC"]),
        compute_dice_binary(p_reg["ET"], g_reg["ET"]),
    )