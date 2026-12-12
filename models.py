"""
models.py
---------
3D segmentation architectures for BraTS 2020 (4 MRI modalities -> 4 classes: 0, 1, 2, 3).
Designed to fit comfortably within 4 GB VRAM (NVIDIA RTX 2050) using 96x96x96 patches
and mixed precision (AMP).

Supported models:
  - "attention_unet" : Lightweight 3D Attention U-Net (primary model)
  - "unet"           : Lightweight 3D Residual U-Net (baseline for comparison)
  - "segresnet"      : Lightweight 3D SegResNet (for architecture comparison)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from monai.networks.nets import AttentionUnet, SegResNet, UNet


SUPPORTED_MODELS = ("attention_unet", "unet", "segresnet")


def _replace_bn_with_in(module: nn.Module) -> nn.Module:
    """Recursively replace BatchNorm3d with InstanceNorm3d(affine=True) for small-batch stability."""
    for child_name, child in module.named_children():
        if isinstance(child, nn.BatchNorm3d):
            setattr(module, child_name, nn.InstanceNorm3d(child.num_features, affine=True))
        else:
            _replace_bn_with_in(child)
    return module


def get_model_config(
    model_name: str = "attention_unet",
    in_channels: int = 4,
    out_channels: int = 4,
    base_channels: int = 16,
    dropout: float = 0.1,
) -> Dict[str, Any]:
    """Return a JSON/checkpoint-serializable configuration dictionary."""
    name = model_name.lower().strip()
    if name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from: {SUPPORTED_MODELS}"
        )
    return {
        "model_name": name,
        "in_channels": int(in_channels),
        "out_channels": int(out_channels),
        "base_channels": int(base_channels),
        "dropout": float(dropout),
    }


def build_model(
    model_name: str = "attention_unet",
    in_channels: int = 4,
    out_channels: int = 4,
    base_channels: int = 16,
    dropout: float = 0.1,
) -> nn.Module:
    """
    Instantiate a 3D brain tumor segmentation model.

    Parameters
    ----------
    model_name : str
        One of {"attention_unet", "unet", "segresnet"}.
    in_channels : int
        Number of input MRI modalities (4 for BraTS: FLAIR, T1, T1ce, T2).
    out_channels : int
        Number of segmentation classes (4: background=0, NCR/NET=1, ED=2, ET=3).
    base_channels : int
        Base feature width (16 is ideal for 4 GB VRAM; 24/32 for larger GPUs).
    dropout : float
        Dropout probability for regularization.
    """
    cfg = get_model_config(
        model_name=model_name,
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        dropout=dropout,
    )
    name = cfg["model_name"]
    c = cfg["base_channels"]
    channels = (c, c * 2, c * 4, c * 8)  # e.g., (16, 32, 64, 128)
    strides = (2, 2, 2)

    if name == "attention_unet":
        net = AttentionUnet(
            spatial_dims=3,
            in_channels=cfg["in_channels"],
            out_channels=cfg["out_channels"],
            channels=channels,
            strides=strides,
            dropout=cfg["dropout"],
        )
        return _replace_bn_with_in(net)

    if name == "unet":
        return UNet(
            spatial_dims=3,
            in_channels=cfg["in_channels"],
            out_channels=cfg["out_channels"],
            channels=channels,
            strides=strides,
            num_res_units=2,
            norm="INSTANCE",
            dropout=cfg["dropout"],
        )

    if name == "segresnet":
        return SegResNet(
            spatial_dims=3,
            init_filters=c,
            in_channels=cfg["in_channels"],
            out_channels=cfg["out_channels"],
            dropout_prob=cfg["dropout"],
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        )

    raise ValueError(f"Unsupported model: {name}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing 3D models on device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    dummy_x = torch.randn(1, 4, 96, 96, 96, device=device)

    for name in SUPPORTED_MODELS:
        model = build_model(model_name=name, base_channels=16).to(device)
        model.eval()
        total_p, train_p = count_parameters(model)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out = model(dummy_x)
            else:
                out = model(dummy_x)

        vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )
        print(
            f"[{name:14s}] params: {total_p / 1e6:5.2f}M | "
            f"out: {tuple(out.shape)} | peak VRAM (eval AMP): {vram_mb:6.1f} MB"
        )
        del model, out
        if device.type == "cuda":
            torch.cuda.empty_cache()