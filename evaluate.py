"""
evaluate.py
-----------
Full test-set evaluation for BraTS 2020 3D segmentation.
Outputs:
  - outputs/eval/metrics.csv  (columns: id, grade, dice_wt, dice_tc, dice_et, hd95_wt, hd95_tc, hd95_et)
  - outputs/eval/summary.json (overall + HGG vs LGG breakdown + worst cases)
  - outputs/eval/overlays/*.png (MRI + Ground Truth vs Prediction overlay figures)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

import config
from dataset import BraTSVolumeDataset
from inference import load_checkpoint_model, predict_mask
from losses_metrics import evaluate_case_metrics


METRICS_COLUMNS = [
    "id",
    "grade",
    "dice_wt",
    "dice_tc",
    "dice_et",
    "hd95_wt",
    "hd95_tc",
    "hd95_et",
]


def _load_grade_map() -> Dict[str, str]:
    """Load HGG/LGG grade mapping from splits.json['grade'] or BraTS name_mapping.csv."""
    grade_map: Dict[str, str] = {}
    out_dir = Path(getattr(config, "OUT_DIR", "outputs"))

    splits_json = out_dir / "splits.json"
    if splits_json.exists():
        try:
            sp = json.loads(splits_json.read_text(encoding="utf-8"))
            if isinstance(sp.get("grade"), dict) and sp["grade"]:
                return {str(k): str(v) for k, v in sp["grade"].items()}
        except Exception:
            pass

    for attr in ("TRAIN_DIR", "DATA_DIR", "RAW_DIR", "BRATS_DIR"):
        data_dir = getattr(config, attr, None)
        if data_dir:
            nm = Path(data_dir) / "name_mapping.csv"
            if nm.exists():
                try:
                    with open(nm, "r", newline="", encoding="utf-8") as f:
                        reader = csv.DictReader(f)
                        for r in reader:
                            if "BraTS_2020_subject_ID" in r and "Grade" in r:
                                grade_map[str(r["BraTS_2020_subject_ID"])] = str(r["Grade"])
                    if grade_map:
                        return grade_map
                except Exception:
                    pass
    return grade_map


def _save_overlay_png(
    image_4d: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    case_id: str,
    grade: str,
    metrics: Dict[str, float],
    save_path: Path,
) -> None:
    """Save a 3-panel axial overlay figure (FLAIR | Ground Truth | Prediction)."""
    tumor_area = np.sum(gt_mask > 0, axis=(0, 1))
    if np.max(tumor_area) > 0:
        z = int(np.argmax(tumor_area))
    else:
        z = image_4d.shape[-1] // 2

    flair = image_4d[0, :, :, z]
    gt_sl = gt_mask[:, :, z]
    pr_sl = pred_mask[:, :, z]

    p1, p99 = np.percentile(flair, 1), np.percentile(flair, 99)
    bg = np.clip((flair - p1) / (p99 - p1 + 1e-6), 0, 1)

    def _colorize(mask_2d: np.ndarray) -> np.ndarray:
        rgba = np.zeros((*mask_2d.shape, 4), dtype=np.float32)
        rgba[mask_2d == 1] = [1.0, 0.25, 0.35, 0.65]  # NCR/NET
        rgba[mask_2d == 2] = [0.0, 0.90, 0.65, 0.50]  # Edema
        rgba[mask_2d == 3] = [1.0, 0.80, 0.10, 0.75]  # Enhancing Tumor
        return rgba

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), facecolor="#0B1120")
    titles = [
        f"FLAIR (Slice z={z})",
        "Ground Truth (Red:TC | Green:ED | Yellow:ET)",
        f"Prediction (WT:{metrics['dice_wt']:.2f} TC:{metrics['dice_tc']:.2f} ET:{metrics['dice_et']:.2f})",
    ]

    for idx, ax in enumerate(axes):
        ax.imshow(np.rot90(bg), cmap="gray")
        if idx == 1:
            ax.imshow(np.rot90(_colorize(gt_sl)))
        elif idx == 2:
            ax.imshow(np.rot90(_colorize(pr_sl)))
        ax.set_title(titles[idx], color="#E2E8F0", fontsize=10, pad=8)
        ax.axis("off")

    fig.suptitle(f"{case_id} ({grade})", color="#38BDF8", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean, std, and median for Dice and HD95 columns using NumPy."""
    stats: Dict[str, Any] = {"count": int(len(rows))}
    for col in ("dice_wt", "dice_tc", "dice_et", "hd95_wt", "hd95_tc", "hd95_et"):
        vals = []
        for r in rows:
            v = r.get(col)
            if v is not None and v != "":
                try:
                    fv = float(v)
                    if not np.isnan(fv):
                        vals.append(fv)
                except (TypeError, ValueError):
                    pass
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            stats[col] = {
                "mean": round(float(np.mean(arr)), 4),
                "std": round(float(np.std(arr)), 4),
                "median": round(float(np.median(arr)), 4),
            }
        else:
            stats[col] = {"mean": None, "std": None, "median": None}
    return stats


def evaluate_model(
    checkpoint_path: Optional[Path] = None,
    split: str = "test",
    use_tta: bool = True,
    overlap: float = 0.5,
    sw_batch_size: int = 2,
    limit: int = 0,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full-volume evaluation on a dataset split and save metrics.csv, summary.json, and overlays."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint_model(checkpoint_path=checkpoint_path, device=device)
    patch_size = tuple(ckpt.get("patch_size", (96, 96, 96)))

    out_root = Path(out_dir) if out_dir else (Path(getattr(config, "OUT_DIR", "outputs")) / "eval")
    out_root.mkdir(parents=True, exist_ok=True)
    overlays_dir = out_root / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    ds = BraTSVolumeDataset(split=split, limit=limit)
    grade_map = _load_grade_map()

    rows: List[Dict[str, Any]] = []
    cached_cases: List[Dict[str, Any]] = []

    print(
        f"Evaluating {ckpt['model_config']['model_name']} on '{split}' split "
        f"({len(ds)} cases) | TTA={use_tta} | device={device}"
    )

    for i in tqdm(range(len(ds)), desc=f"Eval [{split}]"):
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

        m = evaluate_case_metrics(pred_np, gt_np, voxel_spacing=voxel, compute_hd95=True)
        grade = grade_map.get(case_id, "Unknown")

        row = {
            "id": case_id,
            "grade": grade,
            "dice_wt": round(m["dice_wt"], 5),
            "dice_tc": round(m["dice_tc"], 5),
            "dice_et": round(m["dice_et"], 5),
            "hd95_wt": round(m["hd95_wt"], 3) if not np.isnan(m["hd95_wt"]) else "",
            "hd95_tc": round(m["hd95_tc"], 3) if not np.isnan(m["hd95_tc"]) else "",
            "hd95_et": round(m["hd95_et"], 3) if not np.isnan(m["hd95_et"]) else "",
        }
        rows.append(row)

        mean_dice = (m["dice_wt"] + m["dice_tc"] + m["dice_et"]) / 3.0
        cached_cases.append({
            "idx": i,
            "id": case_id,
            "grade": grade,
            "mean_dice": mean_dice,
            "metrics": m,
        })

    metrics_csv = out_root / "metrics.csv"
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    cached_sorted = sorted(cached_cases, key=lambda x: x["mean_dice"])
    selected_overlays: List[tuple[str, Dict[str, Any]]] = []
    if len(cached_sorted) > 0:
        for idx_o, c in enumerate(cached_sorted[:3]):
            selected_overlays.append((f"worst_{idx_o + 1}_{c['id']}.png", c))
        for idx_o, c in enumerate(cached_sorted[-3:][::-1]):
            selected_overlays.append((f"best_{idx_o + 1}_{c['id']}.png", c))
        if len(cached_sorted) >= 6:
            mid = len(cached_sorted) // 2
            selected_overlays.append((f"median_{cached_sorted[mid]['id']}.png", cached_sorted[mid]))

    for fname, c in selected_overlays:
        sample = ds[c["idx"]]
        image_np = sample["image"].numpy()
        gt_np = sample["label"].numpy()
        pred_np = predict_mask(
            model=model,
            image_4d=image_np,
            patch_size=patch_size,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            use_tta=use_tta,
            device=device,
        )
        _save_overlay_png(
            image_4d=image_np,
            gt_mask=gt_np,
            pred_mask=pred_np,
            case_id=c["id"],
            grade=c["grade"],
            metrics=c["metrics"],
            save_path=overlays_dir / fname,
        )

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[str(r["grade"])].append(r)

    summary: Dict[str, Any] = {
        "split": split,
        "checkpoint": str(checkpoint_path or (Path(getattr(config, "OUT_DIR", "outputs")) / "checkpoints" / "best.pt")),
        "model_config": ckpt["model_config"],
        "use_tta": use_tta,
        "overall": _summarize_rows(rows),
        "by_grade": {g: _summarize_rows(g_rows) for g, g_rows in grouped.items()},
        "worst_cases": [
            {
                "id": c["id"],
                "grade": c["grade"],
                "mean_dice": round(c["mean_dice"], 4),
                "dice_wt": round(c["metrics"]["dice_wt"], 4),
                "dice_tc": round(c["metrics"]["dice_tc"], 4),
                "dice_et": round(c["metrics"]["dice_et"], 4),
            }
            for c in cached_sorted[:5]
        ],
    }

    summary_json = out_root / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ov = summary["overall"]
    print("\n=== Evaluation Summary ===")
    print(f"Saved CSV     : {metrics_csv}")
    print(f"Saved Summary : {summary_json}")
    print(f"Saved Overlays: {overlays_dir} ({len(selected_overlays)} images)")
    print(
        f"Mean Dice -> WT: {ov['dice_wt']['mean']} | "
        f"TC: {ov['dice_tc']['mean']} | ET: {ov['dice_et']['mean']}"
    )
    print(
        f"Mean HD95 -> WT: {ov['hd95_wt']['mean']} mm | "
        f"TC: {ov['hd95_tc']['mean']} mm | ET: {ov['hd95_et']['mean']} mm"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 3D BraTS segmentation model.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--no-tta", action="store_true", help="Disable 4-view TTA for faster eval.")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Limit cases for a quick smoke test.")
    parser.add_argument("--out-dir", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        split=args.split,
        use_tta=not args.no_tta,
        overlap=args.overlap,
        sw_batch_size=args.sw_batch_size,
        limit=args.limit,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )