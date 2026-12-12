"""
experiments.py
--------------
Controlled ablation & architecture comparison runner for BraTS 2020:
  1. Architecture comparison: 3D U-Net vs 3D Attention U-Net vs 3D SegResNet
  2. Patch size ablation   : 96^3 vs 64^3
  3. Loss ablation         : DiceCE vs Dice vs DiceFocal
  4. Model width ablation  : base_channels=16 (1.47M) vs base_channels=8 (~0.37M)

Each experiment trains and evaluates in its own isolated folder under outputs/experiments/
so outputs/checkpoints/best.pt is never overwritten.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from evaluate import evaluate_model
from models import build_model, count_parameters
from train import train_model


EXPERIMENTS: List[Dict[str, Any]] = [
    # 1) Architecture Comparison
    {
        "name": "unet_p96_dicece_c16",
        "group": "Architecture",
        "model_name": "unet",
        "patch_size": 96,
        "loss_name": "dice_ce",
        "base_channels": 16,
    },
    {
        "name": "attunet_p96_dicece_c16",
        "group": "Architecture",
        "model_name": "attention_unet",
        "patch_size": 96,
        "loss_name": "dice_ce",
        "base_channels": 16,
    },
    {
        "name": "segresnet_p96_dicece_c16",
        "group": "Architecture",
        "model_name": "segresnet",
        "patch_size": 96,
        "loss_name": "dice_ce",
        "base_channels": 16,
    },
    # 2) Patch Size Ablation
    {
        "name": "attunet_p64_dicece_c16",
        "group": "PatchSize",
        "model_name": "attention_unet",
        "patch_size": 64,
        "loss_name": "dice_ce",
        "base_channels": 16,
    },
    # 3) Loss Function Ablation
    {
        "name": "attunet_p96_dice_c16",
        "group": "Loss",
        "model_name": "attention_unet",
        "patch_size": 96,
        "loss_name": "dice",
        "base_channels": 16,
    },
    {
        "name": "attunet_p96_focal_c16",
        "group": "Loss",
        "model_name": "attention_unet",
        "patch_size": 96,
        "loss_name": "dice_focal",
        "base_channels": 16,
    },
    # 4) Model Width / Capacity Ablation
    {
        "name": "attunet_p96_dicece_c8",
        "group": "ModelSize",
        "model_name": "attention_unet",
        "patch_size": 96,
        "loss_name": "dice_ce",
        "base_channels": 8,
    },
]


CSV_COLUMNS = [
    "name",
    "group",
    "model_name",
    "patch_size",
    "loss_name",
    "base_channels",
    "params_m",
    "best_val_dice",
    "test_dice_wt",
    "test_dice_tc",
    "test_dice_et",
    "test_dice_mean",
    "test_hd95_wt",
    "test_hd95_tc",
    "test_hd95_et",
    "time_sec",
]


def _plot_comparison(rows: List[Dict[str, Any]], save_path: Path) -> None:
    """Create a dark-theme grouped bar chart comparing WT/TC/ET/Mean Dice across experiments."""
    if not rows:
        return
    names = [r["name"] for r in rows]
    wt = [float(r["test_dice_wt"] or 0.0) for r in rows]
    tc = [float(r["test_dice_tc"] or 0.0) for r in rows]
    et = [float(r["test_dice_et"] or 0.0) for r in rows]
    mn = [float(r["test_dice_mean"] or 0.0) for r in rows]

    x = np.arange(len(names))
    w = 0.2

    fig, ax = plt.subplots(figsize=(max(10, len(names) * 1.6), 5.5), facecolor="#0B1120")
    ax.set_facecolor("#111827")

    ax.bar(x - 1.5 * w, wt, width=w, label="WT Dice", color="#00F0FF")
    ax.bar(x - 0.5 * w, tc, width=w, label="TC Dice", color="#A855F7")
    ax.bar(x + 0.5 * w, et, width=w, label="ET Dice", color="#FF8A00")
    ax.bar(x + 1.5 * w, mn, width=w, label="Mean Dice", color="#00F5A0")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", color="#E2E8F0", fontsize=9)
    ax.set_ylabel("Dice Score", color="#CBD5E1", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("BraTS 2020 Experiments Comparison (Test Split)", color="#38BDF8", fontsize=13, fontweight="bold")
    ax.tick_params(colors="#94A3B8")
    ax.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")
    ax.grid(axis="y", alpha=0.2, color="#475569")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_experiments(
    epochs: int = 15,
    batch_size: int = 2,
    accum_steps: int = 4,
    patches_per_case: int = 2,
    limit: int = 0,
    use_tta: bool = False,
    only: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Run all (or selected) experiments and save comparison CSV, JSON, and bar chart."""
    out_root = Path(getattr(config, "OUT_DIR", "outputs")) / "experiments"
    out_root.mkdir(parents=True, exist_ok=True)

    selected = [
        exp for exp in EXPERIMENTS
        if not only or exp["name"] in only
    ]
    if not selected:
        raise ValueError(f"No matching experiments found for filter: {only}")

    results: List[Dict[str, Any]] = []
    print(f"Running {len(selected)} experiments (epochs={epochs}, limit={limit}, TTA={use_tta})...")

    for idx, exp in enumerate(selected, 1):
        name = exp["name"]
        exp_dir = out_root / name
        ckpt_dir = exp_dir / "checkpoints"
        log_path = exp_dir / "train_log.csv"
        eval_dir = exp_dir / "eval"

        print(f"\n[{idx}/{len(selected)}] === Experiment: {name} ({exp['group']}) ===")
        t0 = time.time()

        tmp_model = build_model(
            model_name=exp["model_name"],
            base_channels=exp["base_channels"],
        )
        total_p, _ = count_parameters(tmp_model)
        del tmp_model

        tr_summary = train_model(
            model_name=exp["model_name"],
            epochs=epochs,
            batch_size=batch_size,
            accum_steps=accum_steps,
            patch_size=exp["patch_size"],
            patches_per_case=patches_per_case,
            loss_name=exp["loss_name"],
            base_channels=exp["base_channels"],
            limit=limit,
            checkpoint_dir=ckpt_dir,
            log_path=log_path,
        )

        ev_summary = evaluate_model(
            checkpoint_path=Path(tr_summary["best_checkpoint"]),
            split="test",
            use_tta=use_tta,
            limit=limit,
            out_dir=eval_dir,
        )
        elapsed = time.time() - t0
        ov = ev_summary["overall"]

        d_wt = ov["dice_wt"]["mean"] or 0.0
        d_tc = ov["dice_tc"]["mean"] or 0.0
        d_et = ov["dice_et"]["mean"] or 0.0
        d_mean = round((d_wt + d_tc + d_et) / 3.0, 4)

        results.append({
            "name": name,
            "group": exp["group"],
            "model_name": exp["model_name"],
            "patch_size": exp["patch_size"],
            "loss_name": exp["loss_name"],
            "base_channels": exp["base_channels"],
            "params_m": round(total_p / 1e6, 3),
            "best_val_dice": round(tr_summary["best_val_dice"], 4),
            "test_dice_wt": d_wt,
            "test_dice_tc": d_tc,
            "test_dice_et": d_et,
            "test_dice_mean": d_mean,
            "test_hd95_wt": ov["hd95_wt"]["mean"],
            "test_hd95_tc": ov["hd95_tc"]["mean"],
            "test_hd95_et": ov["hd95_et"]["mean"],
            "time_sec": round(elapsed, 1),
        })

    csv_path = out_root / "comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    json_path = out_root / "comparison.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    plot_path = out_root / "experiments_comparison.png"
    _plot_comparison(results, plot_path)

    print("\n=== Experiments Comparison Complete ===")
    print(f"Saved CSV  : {csv_path}")
    print(f"Saved JSON : {json_path}")
    print(f"Saved Plot : {plot_path}")
    for r in sorted(results, key=lambda x: x["test_dice_mean"], reverse=True):
        print(
            f"  {r['name']:26s} | Params:{r['params_m']:5.2f}M | "
            f"MeanDice:{r['test_dice_mean']:.4f} "
            f"(WT:{r['test_dice_wt']:.3f} TC:{r['test_dice_tc']:.3f} ET:{r['test_dice_et']:.3f})"
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BraTS 2020 model & ablation experiments.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--patches-per-case", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Limit cases for fast smoke testing.")
    parser.add_argument("--tta", action="store_true", help="Enable TTA during experiment evaluation.")
    parser.add_argument("--only", type=str, default=None,
                        help="Comma-separated experiment names to run (e.g., unet_p96_dicece_c16,attunet_p96_dicece_c16)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    only_list = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    run_experiments(
        epochs=args.epochs,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        patches_per_case=args.patches_per_case,
        limit=args.limit,
        use_tta=args.tta,
        only=only_list,
    )