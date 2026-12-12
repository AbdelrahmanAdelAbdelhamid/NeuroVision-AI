"""
train.py
--------
Full 3D training loop for BraTS 2020 on a 4 GB VRAM GPU (NVIDIA RTX 2050).
Features:
  - Mixed Precision (AMP) + Gradient Accumulation
  - AdamW optimizer + CosineAnnealingLR scheduler
  - Automatic best-model checkpointing (outputs/checkpoints/best.pt) with model_config
  - Epoch-by-epoch checkpointing (outputs/checkpoints/last.pt) with --resume support
  - CSV training & validation metric logging (outputs/logs/train_log.csv)
"""

from __future__ import annotations

import os

# Keep OpenBLAS / OMP thread pools compact on Windows to avoid memory allocation spikes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import copy
import csv
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

import config
from dataset import BraTSVolumeDataset, make_loaders
from inference import predict_mask
from losses_metrics import compute_brats_dice
from losses_metrics import build_loss, compute_batch_dice
from models import build_model, count_parameters, get_model_config


LOG_COLUMNS = [
    "epoch",
    "lr",
    "train_loss",
    "train_dice_wt",
    "train_dice_tc",
    "train_dice_et",
    "train_dice_mean",
    "val_loss",
    "val_dice_wt",
    "val_dice_tc",
    "val_dice_et",
    "val_dice_mean",
    "epoch_time_sec",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    accum_steps: int,
    epoch: int,
    total_epochs: int,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    loss_sum = 0.0
    wt_sum = 0.0
    tc_sum = 0.0
    et_sum = 0.0
    mean_sum = 0.0
    steps = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", leave=False)
    num_batches = len(loader)

    for idx, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        if labels.ndim == 4:
            labels_loss = labels.unsqueeze(1)
        else:
            labels_loss = labels

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels_loss)
            scaled_loss = loss / accum_steps

        scaler.scale(scaled_loss).backward()

        is_step = ((idx + 1) % accum_steps == 0) or (idx + 1 == num_batches)
        if is_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        metrics = compute_batch_dice(logits.detach(), labels)
        loss_val = float(loss.item())

        loss_sum += loss_val
        wt_sum += metrics["dice_wt"]
        tc_sum += metrics["dice_tc"]
        et_sum += metrics["dice_et"]
        mean_sum += metrics["dice_mean"]
        steps += 1

        pbar.set_postfix(
            loss=f"{loss_sum / steps:.4f}",
            dice=f"{mean_sum / steps:.4f}",
        )

    denom = max(steps, 1)
    return {
        "train_loss": loss_sum / denom,
        "train_dice_wt": wt_sum / denom,
        "train_dice_tc": tc_sum / denom,
        "train_dice_et": et_sum / denom,
        "train_dice_mean": mean_sum / denom,
    }


@torch.no_grad()
def _validate_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
) -> Dict[str, float]:
    model.eval()

    loss_sum = 0.0
    wt_sum = 0.0
    tc_sum = 0.0
    et_sum = 0.0
    mean_sum = 0.0
    steps = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Val]  ", leave=False)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        labels_loss = labels.unsqueeze(1) if labels.ndim == 4 else labels

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels_loss)

        metrics = compute_batch_dice(logits, labels)
        loss_sum += float(loss.item())
        wt_sum += metrics["dice_wt"]
        tc_sum += metrics["dice_tc"]
        et_sum += metrics["dice_et"]
        mean_sum += metrics["dice_mean"]
        steps += 1

    denom = max(steps, 1)
    return {
        "val_loss": loss_sum / denom,
        "val_dice_wt": wt_sum / denom,
        "val_dice_tc": tc_sum / denom,
        "val_dice_et": et_sum / denom,
        "val_dice_mean": mean_sum / denom,
    }


def _init_csv(log_path: Path, resume_epoch: int) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if resume_epoch > 0 and log_path.exists():
        # Preserve rows strictly before the resumed epoch
        kept_rows: List[Dict[str, str]] = []
        with open(log_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    if int(row["epoch"]) <= resume_epoch:
                        kept_rows.append(row)
                except (KeyError, ValueError):
                    continue
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(kept_rows)
    else:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            writer.writeheader()


def _append_csv_row(log_path: Path, row: Dict[str, Any]) -> None:
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writerow({k: row[k] for k in LOG_COLUMNS})


def train_model(
    model_name: str = "attention_unet",
    epochs: int = 250,
    batch_size: int = 2,
    accum_steps: int = 4,
    patch_size: int = 96,
    patches_per_case: int = 2,
    fg_prob: float = 0.35,
    lr: float = 3e-4,
    weight_decay: float = 1e-5,
    loss_name: str = "region_dice_bce",
    base_channels: int = 24,
    dropout: float = 0.1,
    num_workers: int = 0,
    limit: int = 0,
    seed: int = 42,
    resume: bool = False,
    checkpoint_dir: Optional[Path] = None,
    log_path: Optional[Path] = None,
    val_interval: int = 10,
) -> Dict[str, Any]:
    """Run full training and return summary dictionary."""
    set_seed(seed)

    output_root = Path(getattr(config, "OUT_DIR", "outputs"))
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else (output_root / "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(log_path) if log_path else (output_root / "logs" / "train_log.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    patch_tuple = (patch_size, patch_size, patch_size)
    train_loader, val_loader = make_loaders(
        batch_size=batch_size,
        patch_size=patch_tuple,
        patches_per_case=patches_per_case,
        fg_prob=fg_prob,
        num_workers=num_workers,
        limit=limit,
    )
    val_vol_ds = BraTSVolumeDataset(split="val", limit=limit)

    out_ch = 3 if loss_name.lower().strip() == "region_dice_bce" else 4
    model_cfg = get_model_config(
        model_name=model_name,
        in_channels=4,
        out_channels=out_ch,
        base_channels=base_channels,
        dropout=dropout,
    )
    model = build_model(**model_cfg).to(device)
    total_params, _ = count_parameters(model)

    criterion = build_loss(loss_name=loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda ep: max(1e-4, (1.0 - ep / max(epochs, 1)) ** 0.9)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"

    start_epoch = 1
    best_val_dice = -1.0

    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt.get("best_val_dice", -1.0))
        print(
            f"Resumed from {last_path} at epoch {start_epoch - 1} "
            f"(best_val_dice={best_val_dice:.4f})"
        )
    elif resume:
        print(f"Resume requested, but {last_path} not found. Starting from epoch 1.")

    _init_csv(csv_path, resume_epoch=start_epoch - 1)

    print(
        f"Training {model_cfg['model_name']} ({total_params / 1e6:.2f}M params) | "
        f"device={device} | AMP={use_amp} | batch={batch_size}x{accum_steps} | "
        f"patch={patch_tuple} | loss={loss_name}"
    )

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])

        tr_metrics = _train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            accum_steps=accum_steps,
            epoch=epoch,
            total_epochs=epochs,
        )
        with torch.no_grad():
            decay = 0.995
            for ema_p, mod_p in zip(ema_model.parameters(), model.parameters()):
                ema_p.data.mul_(decay).add_(mod_p.data, alpha=1.0 - decay)
            for ema_b, mod_b in zip(ema_model.buffers(), model.buffers()):
                ema_b.data.copy_(mod_b.data)
        eval_model = ema_model

        va_metrics = _validate_one_epoch(
            model=eval_model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            epoch=epoch,
            total_epochs=epochs,
        )

        scheduler.step()
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(tr_metrics["train_loss"], 5),
            "train_dice_wt": round(tr_metrics["train_dice_wt"], 5),
            "train_dice_tc": round(tr_metrics["train_dice_tc"], 5),
            "train_dice_et": round(tr_metrics["train_dice_et"], 5),
            "train_dice_mean": round(tr_metrics["train_dice_mean"], 5),
            "val_loss": round(va_metrics["val_loss"], 5),
            "val_dice_wt": round(va_metrics["val_dice_wt"], 5),
            "val_dice_tc": round(va_metrics["val_dice_tc"], 5),
            "val_dice_et": round(va_metrics["val_dice_et"], 5),
            "val_dice_mean": round(va_metrics["val_dice_mean"], 5),
            "epoch_time_sec": round(elapsed, 2),
        }
        _append_csv_row(csv_path, row)

        sw_str = ""
        is_best = False
        if (epoch % max(val_interval, 1) == 0) or (epoch == epochs):
            wt_list, tc_list, et_list = [], [], []
            for v_sample in val_vol_ds:
                pred_vol = predict_mask(
                    model=eval_model,
                    image_4d=v_sample["image"],
                    patch_size=patch_tuple,
                    overlap=0.5,
                    sw_batch_size=2,
                    use_tta=False,
                    device=device,
                    postprocess=True,
                )
                gt_vol = v_sample["label"].numpy().astype(np.int32)
                d_wt, d_tc, d_et = compute_brats_dice(pred_vol, gt_vol)
                wt_list.append(d_wt)
                tc_list.append(d_tc)
                et_list.append(d_et)
            full_wt = float(np.mean(wt_list)) if wt_list else 0.0
            full_tc = float(np.mean(tc_list)) if tc_list else 0.0
            full_et = float(np.mean(et_list)) if et_list else 0.0
            full_mean = (full_wt + full_tc + full_et) / 3.0
            sw_str = f" | FullVal WT:{full_wt:.3f} TC:{full_tc:.3f} ET:{full_et:.3f} Mean:{full_mean:.4f}"
            if full_mean > best_val_dice:
                best_val_dice = full_mean
                is_best = True

        ckpt_payload = {
            "epoch": epoch,
            "best_val_dice": best_val_dice,
            "model_config": model_cfg,
            "patch_size": patch_tuple,
            "loss_name": loss_name,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
        }
        torch.save(ckpt_payload, last_path)
        if is_best:
            best_payload = dict(ckpt_payload)
            best_payload["model_state_dict"] = ema_model.state_dict()
            torch.save(best_payload, best_path)

        star = " *BEST*" if is_best else ""
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"TrLoss {tr_metrics['train_loss']:.4f} | "
            f"ValLoss {va_metrics['val_loss']:.4f} | "
            f"ValDice WT:{va_metrics['val_dice_wt']:.3f} "
            f"TC:{va_metrics['val_dice_tc']:.3f} "
            f"ET:{va_metrics['val_dice_et']:.3f} "
            f"Mean:{va_metrics['val_dice_mean']:.4f} | "
            f"{elapsed:.1f}s{sw_str}{star}"
        )

    return {
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "log_csv": str(csv_path),
        "best_val_dice": float(best_val_dice),
        "model_config": model_cfg,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 3D BraTS segmentation model.")
    parser.add_argument("--model", type=str, default="attention_unet",
                        choices=["attention_unet", "unet", "segresnet"])
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--patches-per-case", type=int, default=2)
    parser.add_argument("--fg-prob", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--loss", type=str, default="region_dice_bce",
                        choices=["dice_ce", "dice", "dice_focal"])
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit cases per split (e.g., 4 for a quick smoke test).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-interval", type=int, default=10, help="Run full-volume sliding-window val every N epochs.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from outputs/checkpoints/last.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = train_model(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        patch_size=args.patch_size,
        patches_per_case=args.patches_per_case,
        fg_prob=args.fg_prob,
        lr=args.lr,
        weight_decay=args.weight_decay,
        loss_name=args.loss,
        base_channels=args.base_channels,
        dropout=args.dropout,
        num_workers=args.num_workers,
        limit=args.limit,
        seed=args.seed,
        resume=args.resume,
        val_interval=args.val_interval,
    )
    print("Training finished:", summary)