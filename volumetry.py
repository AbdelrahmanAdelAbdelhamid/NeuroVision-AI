"""
volumetry.py
------------
3D tumor volumetry (mL) and agreement analysis (Pearson/Spearman correlation + Bland-Altman)
comparing predicted segmentation volumes against Ground Truth.

Note: Uses standard csv + numpy + scipy (no pandas) for clean Windows compatibility.
Works with both internal model labels {0,1,2,3} and BraTS saved labels {0,1,2,4}.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

import config
from dataset import BraTSVolumeDataset
from inference import load_checkpoint_model, predict_mask


VOL_COLUMNS = [
    "id",
    "gt_wt_ml",
    "pred_wt_ml",
    "err_wt_ml",
    "gt_tc_ml",
    "pred_tc_ml",
    "err_tc_ml",
    "gt_et_ml",
    "pred_et_ml",
    "err_et_ml",
]


def compute_volumes_ml(
    mask: np.ndarray,
    voxel_spacing: Iterable[float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    """
    Compute tumor sub-region volumes in milliliters (1 mL = 1 cm^3 = 1000 mm^3).
    Supports both internal labels {0,1,2,3} and BraTS labels {0,1,2,4}.
    """
    vx, vy, vz = (float(v) for v in voxel_spacing)
    voxel_vol_ml = (vx * vy * vz) / 1000.0

    wt = int(np.count_nonzero(mask > 0))
    ncr = int(np.count_nonzero(mask == 1))
    ed = int(np.count_nonzero(mask == 2))
    et = int(np.count_nonzero((mask == 3) | (mask == 4)))
    tc = ncr + et

    return {
        "wt_ml": round(wt * voxel_vol_ml, 3),
        "tc_ml": round(tc * voxel_vol_ml, 3),
        "et_ml": round(et * voxel_vol_ml, 3),
        "ed_ml": round(ed * voxel_vol_ml, 3),
        "ncr_ml": round(ncr * voxel_vol_ml, 3),
        "voxel_vol_ml": round(voxel_vol_ml, 6),
    }


def _agreement_stats(gt: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    """Compute Pearson/Spearman correlation, MAE, RMSE, and Bland-Altman stats."""
    diff = pred - gt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    loa_upper = bias + 1.96 * sd
    loa_lower = bias - 1.96 * sd

    if len(gt) >= 3 and np.std(gt) > 0 and np.std(pred) > 0:
        pr, pp = pearsonr(gt, pred)
        sr, sp = spearmanr(gt, pred)
    else:
        pr, pp, sr, sp = float("nan"), float("nan"), float("nan"), float("nan")

    return {
        "count": int(len(gt)),
        "gt_mean_ml": round(float(np.mean(gt)), 3),
        "pred_mean_ml": round(float(np.mean(pred)), 3),
        "mae_ml": round(mae, 3),
        "rmse_ml": round(rmse, 3),
        "pearson_r": round(float(pr), 4) if not np.isnan(pr) else None,
        "pearson_p": float(f"{pp:.3e}") if not np.isnan(pp) else None,
        "spearman_r": round(float(sr), 4) if not np.isnan(sr) else None,
        "bland_altman_bias_ml": round(bias, 3),
        "bland_altman_sd_ml": round(sd, 3),
        "loa_lower_ml": round(loa_lower, 3),
        "loa_upper_ml": round(loa_upper, 3),
    }


def _plot_correlation(
    rows: List[Dict[str, Any]],
    stats: Dict[str, Dict[str, Any]],
    save_path: Path,
) -> None:
    """Save 3-panel scatter plot (Predicted vs Ground Truth volume in mL)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#0B1120")
    configs = [
        ("wt", "Whole Tumor (WT)", "#00F0FF"),
        ("tc", "Tumor Core (TC)", "#A855F7"),
        ("et", "Enhancing Tumor (ET)", "#FF8A00"),
    ]

    for ax, (key, title, color) in zip(axes, configs):
        ax.set_facecolor("#111827")
        gt = np.array([r[f"gt_{key}_ml"] for r in rows], dtype=np.float64)
        pr = np.array([r[f"pred_{key}_ml"] for r in rows], dtype=np.float64)
        st = stats[key]

        ax.scatter(gt, pr, color=color, alpha=0.82, edgecolors="#030712", s=45)
        lim = max(float(np.max(gt)) if len(gt) else 1.0, float(np.max(pr)) if len(pr) else 1.0, 1.0) * 1.05
        ax.plot([0, lim], [0, lim], "--", color="#94A3B8", linewidth=1.2, label="Identity (y=x)")

        r_txt = f"r = {st['pearson_r']}" if st["pearson_r"] is not None else "r = N/A"
        ax.set_title(f"{title}\n{r_txt} | MAE = {st['mae_ml']} mL", color="#E2E8F0", fontsize=11, pad=8)
        ax.set_xlabel("Ground Truth Volume (mL)", color="#CBD5E1", fontsize=9.5)
        ax.set_ylabel("Predicted Volume (mL)", color="#CBD5E1", fontsize=9.5)
        ax.tick_params(colors="#94A3B8")
        ax.grid(alpha=0.18, color="#475569")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.suptitle("3D Tumor Volumetry: Predicted vs Ground Truth (mL)", color="#38BDF8", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_bland_altman(
    rows: List[Dict[str, Any]],
    stats: Dict[str, Dict[str, Any]],
    save_path: Path,
) -> None:
    """Save 3-panel Bland-Altman agreement plot."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#0B1120")
    configs = [
        ("wt", "Whole Tumor (WT)", "#00F0FF"),
        ("tc", "Tumor Core (TC)", "#A855F7"),
        ("et", "Enhancing Tumor (ET)", "#FF8A00"),
    ]

    for ax, (key, title, color) in zip(axes, configs):
        ax.set_facecolor("#111827")
        gt = np.array([r[f"gt_{key}_ml"] for r in rows], dtype=np.float64)
        pr = np.array([r[f"pred_{key}_ml"] for r in rows], dtype=np.float64)
        mean_v = 0.5 * (gt + pr)
        diff_v = pr - gt
        st = stats[key]

        ax.scatter(mean_v, diff_v, color=color, alpha=0.82, edgecolors="#030712", s=45)
        ax.axhline(st["bland_altman_bias_ml"], color="#00F5A0", linestyle="-", linewidth=1.4,
                   label=f"Bias: {st['bland_altman_bias_ml']} mL")
        ax.axhline(st["loa_upper_ml"], color="#FF2E93", linestyle="--", linewidth=1.1,
                   label=f"+1.96 SD: {st['loa_upper_ml']} mL")
        ax.axhline(st["loa_lower_ml"], color="#FF2E93", linestyle="--", linewidth=1.1,
                   label=f"-1.96 SD: {st['loa_lower_ml']} mL")

        ax.set_title(title, color="#E2E8F0", fontsize=11, pad=8)
        ax.set_xlabel("Mean Volume (mL)", color="#CBD5E1", fontsize=9.5)
        ax.set_ylabel("Pred - GT (mL)", color="#CBD5E1", fontsize=9.5)
        ax.tick_params(colors="#94A3B8")
        ax.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")
        ax.grid(alpha=0.18, color="#475569")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.suptitle("Bland-Altman Volume Agreement Analysis", color="#38BDF8", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_volumetry(
    checkpoint_path: Optional[Path] = None,
    split: str = "test",
    use_tta: bool = True,
    overlap: float = 0.5,
    sw_batch_size: int = 2,
    limit: int = 0,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run volumetric comparison on a split and save CSV, JSON summary, and plots."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint_model(checkpoint_path=checkpoint_path, device=device)
    patch_size = tuple(ckpt.get("patch_size", (96, 96, 96)))

    out_root = Path(out_dir) if out_dir else (Path(getattr(config, "OUT_DIR", "outputs")) / "volumetry")
    out_root.mkdir(parents=True, exist_ok=True)

    ds = BraTSVolumeDataset(split=split, limit=limit)
    rows: List[Dict[str, Any]] = []

    print(f"Running 3D Volumetry on '{split}' split ({len(ds)} cases) | device={device}")
    for i in tqdm(range(len(ds)), desc=f"Volumetry [{split}]"):
        sample = ds[i]
        case_id = sample["id"]
        image_np = sample["image"].numpy()
        gt_np = sample["label"].numpy()
        voxel = sample["voxel"].tolist()

        pred_np = predict_mask(
            model=model,
            image_4d=image_np,
            patch_size=patch_size,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            use_tta=use_tta,
            device=device,
        )

        gt_vol = compute_volumes_ml(gt_np, voxel)
        pr_vol = compute_volumes_ml(pred_np, voxel)

        rows.append({
            "id": case_id,
            "gt_wt_ml": gt_vol["wt_ml"],
            "pred_wt_ml": pr_vol["wt_ml"],
            "err_wt_ml": round(pr_vol["wt_ml"] - gt_vol["wt_ml"], 3),
            "gt_tc_ml": gt_vol["tc_ml"],
            "pred_tc_ml": pr_vol["tc_ml"],
            "err_tc_ml": round(pr_vol["tc_ml"] - gt_vol["tc_ml"], 3),
            "gt_et_ml": gt_vol["et_ml"],
            "pred_et_ml": pr_vol["et_ml"],
            "err_et_ml": round(pr_vol["et_ml"] - gt_vol["et_ml"], 3),
        })

    vol_csv = out_root / "volumes.csv"
    with open(vol_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=VOL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    stats: Dict[str, Dict[str, Any]] = {}
    for key in ("wt", "tc", "et"):
        gt_arr = np.array([r[f"gt_{key}_ml"] for r in rows], dtype=np.float64)
        pr_arr = np.array([r[f"pred_{key}_ml"] for r in rows], dtype=np.float64)
        stats[key] = _agreement_stats(gt_arr, pr_arr)

    scatter_path = out_root / "correlation_scatter.png"
    ba_path = out_root / "bland_altman.png"
    _plot_correlation(rows, stats, scatter_path)
    _plot_bland_altman(rows, stats, ba_path)

    summary = {
        "split": split,
        "model_config": ckpt["model_config"],
        "regions": stats,
        "volumes_csv": str(vol_csv),
        "correlation_plot": str(scatter_path),
        "bland_altman_plot": str(ba_path),
    }
    summary_path = out_root / "volumetry_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Volumetry Summary ===")
    print(f"Saved CSV   : {vol_csv}")
    print(f"Saved Plots : {scatter_path}, {ba_path}")
    for key in ("wt", "tc", "et"):
        st = stats[key]
        print(
            f"[{key.upper()}] MAE: {st['mae_ml']} mL | r: {st['pearson_r']} | "
            f"Bias: {st['bland_altman_bias_ml']} mL "
            f"(LoA: {st['loa_lower_ml']} to {st['loa_upper_ml']})"
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute 3D tumor volumetry and agreement plots.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_volumetry(
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        split=args.split,
        use_tta=not args.no_tta,
        overlap=args.overlap,
        sw_batch_size=args.sw_batch_size,
        limit=args.limit,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )