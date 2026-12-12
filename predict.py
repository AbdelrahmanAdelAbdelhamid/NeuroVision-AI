"""
predict.py
----------
End-to-end single-patient inference pipeline for any new BraTS-style MRI folder.
Takes a patient directory containing FLAIR, T1, T1ce, T2 (.nii or .nii.gz) and outputs:
  1. pred_mask.nii.gz     (3D mask in original MRI space with BraTS labels 0, 1, 2, 4)
  2. summary_slices.png   (Dark-theme clinical overlay & volumetric breakdown)
  3. volumes_report.json  (Structured volumetric & ratio metrics in mL)
  4. volumes_report.txt   (Human-readable clinical volumetry summary)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

import config
from inference import (
    load_checkpoint_model,
    predict_mask,
    remap_labels_for_brats,
    uncrop_to_original,
)
from volumetry import compute_volumes_ml


def _find_modality_files(patient_dir: Path) -> Dict[str, Path]:
    """Locate FLAIR, T1, T1ce, T2 NIfTI files inside a patient directory."""
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")

    nii_files = sorted(
        [p for p in patient_dir.iterdir() if p.is_file() and (p.name.endswith(".nii") or p.name.endswith(".nii.gz"))]
    )
    if not nii_files:
        raise FileNotFoundError(f"No .nii or .nii.gz files found in {patient_dir}")

    found: Dict[str, Path] = {}
    for p in nii_files:
        low = p.name.lower()
        if "seg" in low:
            continue
        if "flair" in low:
            found["flair"] = p
        elif "t1ce" in low or "t1gd" in low or "t1c" in low:
            found["t1ce"] = p
        elif "t2" in low:
            found["t2"] = p
        elif "t1" in low:
            found["t1"] = p

    required = ("flair", "t1", "t1ce", "t2")
    missing = [m for m in required if m not in found]
    if missing:
        raise FileNotFoundError(
            f"Missing modalities {missing} in {patient_dir}. Found: {list(found.keys())}"
        )
    return found


def _preprocess_patient(
    mod_files: Dict[str, Path],
    patch_size: Tuple[int, int, int] = (96, 96, 96),
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int], np.ndarray, Tuple[float, float, float], np.ndarray]:
    """
    Load 4 MRI modalities, crop to brain bounding box, Z-score normalize inside brain,
    and pad if smaller than patch_size.
    Returns:
      padded_4d, bbox_6, orig_shape, flair_orig, voxel_spacing, affine
    """
    vols = []
    ref_img = None
    for key in ("flair", "t1", "t1ce", "t2"):
        img = nib.load(str(mod_files[key]))
        if ref_img is None:
            ref_img = img
        arr = img.get_fdata(dtype=np.float32)
        vols.append(arr)

    assert ref_img is not None
    affine = ref_img.affine
    zooms = ref_img.header.get_zooms()[:3]
    voxel_spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))

    raw_4d = np.stack(vols, axis=0).astype(np.float32)  # (4, H, W, D)
    flair_orig = raw_4d[0].copy()
    orig_shape = flair_orig.shape

    from preprocessing import brain_bbox, normalise

    brain = (raw_4d != 0).any(axis=0)
    if np.any(brain):
        box = brain_bbox(brain)
        x0, x1 = int(box[0].start), int(box[0].stop)
        y0, y1 = int(box[1].start), int(box[1].stop)
        z0, z1 = int(box[2].start), int(box[2].stop)
        cropped = normalise(raw_4d, brain)[(slice(None),) + box].astype(np.float32)
    else:
        x0, y0, z0 = 0, 0, 0
        x1, y1, z1 = orig_shape
        cropped = np.zeros_like(raw_4d, dtype=np.float32)

    bbox = np.array([x0, x1, y0, y1, z0, z1], dtype=np.int64)

    # Pad if any cropped dimension < patch_size
    _, ch, cw, cd = cropped.shape
    ph, pw, pd_ = patch_size
    pad_h = max(ph - ch, 0)
    pad_w = max(pw - cw, 0)
    pad_d = max(pd_ - cd, 0)
    pad_dims = (
        (pad_h // 2, pad_h - pad_h // 2),
        (pad_w // 2, pad_w - pad_w // 2),
        (pad_d // 2, pad_d - pad_d // 2),
    )
    if pad_h > 0 or pad_w > 0 or pad_d > 0:
        padded = np.pad(cropped, ((0, 0),) + pad_dims, mode="constant", constant_values=0.0)
    else:
        padded = cropped

    return padded, bbox, orig_shape, flair_orig, voxel_spacing, affine, pad_dims


def _save_prediction_figure(
    flair_orig: np.ndarray,
    t1ce_orig: np.ndarray,
    pred_brats: np.ndarray,
    volumes: Dict[str, float],
    patient_id: str,
    save_path: Path,
) -> None:
    """Save a 4-panel clinical summary image (FLAIR | T1ce | Overlay | Volumes)."""
    tumor_area = np.sum(pred_brats > 0, axis=(0, 1))
    z = int(np.argmax(tumor_area)) if np.max(tumor_area) > 0 else flair_orig.shape[-1] // 2

    def _norm_sl(vol: np.ndarray) -> np.ndarray:
        sl = vol[:, :, z]
        p1, p99 = np.percentile(sl, 1), np.percentile(sl, 99)
        return np.clip((sl - p1) / (p99 - p1 + 1e-6), 0, 1)

    fl_sl = _norm_sl(flair_orig)
    t1c_sl = _norm_sl(t1ce_orig)
    m_sl = pred_brats[:, :, z]

    rgba = np.zeros((*m_sl.shape, 4), dtype=np.float32)
    rgba[m_sl == 1] = [1.0, 0.25, 0.35, 0.65]  # NCR/NET
    rgba[m_sl == 2] = [0.0, 0.90, 0.65, 0.50]  # ED
    rgba[m_sl == 4] = [1.0, 0.80, 0.10, 0.75]  # ET

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5), facecolor="#0B1120")

    axes[0].imshow(np.rot90(fl_sl), cmap="gray")
    axes[0].set_title(f"FLAIR (z={z})", color="#E2E8F0", fontsize=10.5)
    axes[0].axis("off")

    axes[1].imshow(np.rot90(t1c_sl), cmap="gray")
    axes[1].set_title(f"T1ce (z={z})", color="#E2E8F0", fontsize=10.5)
    axes[1].axis("off")

    axes[2].imshow(np.rot90(fl_sl), cmap="gray")
    axes[2].imshow(np.rot90(rgba))
    axes[2].set_title("AI Segmentation (Red:NCR | Grn:ED | Ylw:ET)", color="#E2E8F0", fontsize=10)
    axes[2].axis("off")

    ax_bar = axes[3]
    ax_bar.set_facecolor("#111827")
    labels = ["WT", "TC", "ET", "ED", "NCR"]
    vals = [volumes["wt_ml"], volumes["tc_ml"], volumes["et_ml"], volumes["ed_ml"], volumes["ncr_ml"]]
    colors = ["#00F0FF", "#A855F7", "#FF8A00", "#00F5A0", "#FF2E93"]
    bars = ax_bar.bar(labels, vals, color=colors, edgecolor="#030712")
    for b, v in zip(bars, vals):
        ax_bar.text(b.get_x() + b.get_width() / 2, v + max(vals + [1.0]) * 0.02,
                    f"{v:.1f}", ha="center", va="bottom", color="#E2E8F0", fontsize=8.5)
    ax_bar.set_title("Tumor Volumes (mL)", color="#E2E8F0", fontsize=10.5)
    ax_bar.set_ylabel("mL", color="#CBD5E1")
    ax_bar.tick_params(colors="#94A3B8")
    ax_bar.grid(axis="y", alpha=0.18, color="#475569")
    for s in ax_bar.spines.values():
        s.set_color("#334155")

    fig.suptitle(f"NeuroVision AI Report — {patient_id}", color="#38BDF8", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def predict_patient_folder(
    patient_dir: Path,
    out_dir: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
    use_tta: bool = True,
) -> Dict[str, Any]:
    """Run full end-to-end segmentation + volumetry on a single patient MRI folder."""
    patient_dir = Path(patient_dir)
    patient_id = patient_dir.name

    out_root = Path(out_dir) if out_dir else (Path(getattr(config, "OUT_DIR", "outputs")) / "predictions" / patient_id)
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint_model(checkpoint_path=checkpoint_path, device=device)
    patch_size = tuple(ckpt.get("patch_size", (96, 96, 96)))

    mod_files = _find_modality_files(patient_dir)
    padded_4d, bbox, orig_shape, flair_orig, voxel_spacing, affine, pad_dims = _preprocess_patient(
        mod_files, patch_size=patch_size
    )
    t1ce_orig = nib.load(str(mod_files["t1ce"])).get_fdata(dtype=np.float32)

    t0 = time.time()
    pred_padded = predict_mask(
        model=model,
        image_4d=padded_4d,
        patch_size=patch_size,
        overlap=0.5,
        sw_batch_size=2,
        use_tta=use_tta,
        device=device,
    )
    elapsed = time.time() - t0

    # Unpad back to cropped shape
    (ph0, ph1), (pw0, pw1), (pd0, pd1) = pad_dims
    h_p, w_p, d_p = pred_padded.shape
    pred_cropped = pred_padded[ph0 : h_p - ph1, pw0 : w_p - pw1, pd0 : d_p - pd1]

    pred_orig_0123 = uncrop_to_original(pred_cropped, bbox, orig_shape)
    pred_brats = remap_labels_for_brats(pred_orig_0123)

    # Save NIfTI mask
    mask_path = out_root / "pred_mask.nii.gz"
    nib.save(nib.Nifti1Image(pred_brats.astype(np.uint8), affine), str(mask_path))

    volumes = compute_volumes_ml(pred_brats, voxel_spacing=voxel_spacing)
    wt = volumes["wt_ml"]
    tc = volumes["tc_ml"]
    et = volumes["et_ml"]

    report: Dict[str, Any] = {
        "patient_id": patient_id,
        "input_dir": str(patient_dir),
        "model": ckpt["model_config"]["model_name"],
        "orig_shape": list(orig_shape),
        "voxel_spacing_mm": [round(v, 4) for v in voxel_spacing],
        "inference_time_sec": round(elapsed, 2),
        "use_tta": use_tta,
        "volumes_ml": volumes,
        "ratios": {
            "et_to_wt": round(et / wt, 4) if wt > 0 else 0.0,
            "tc_to_wt": round(tc / wt, 4) if wt > 0 else 0.0,
        },
        "files": {
            "mask_nifti": str(mask_path),
            "summary_png": str(out_root / "summary_slices.png"),
            "report_json": str(out_root / "volumes_report.json"),
            "report_txt": str(out_root / "volumes_report.txt"),
        },
    }

    fig_path = out_root / "summary_slices.png"
    _save_prediction_figure(flair_orig, t1ce_orig, pred_brats, volumes, patient_id, fig_path)

    json_path = out_root / "volumes_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    txt_lines = [
        f"NeuroVision AI — Clinical Volumetry Report",
        f"==========================================",
        f"Patient ID       : {patient_id}",
        f"Model            : {report['model']} (TTA={use_tta})",
        f"Original Shape   : {tuple(orig_shape)}",
        f"Voxel Spacing    : {report['voxel_spacing_mm']} mm",
        f"Inference Time   : {report['inference_time_sec']} s",
        f"",
        f"Tumor Sub-Region Volumes (mL):",
        f"  - Whole Tumor (WT)     : {volumes['wt_ml']:.3f} mL",
        f"  - Tumor Core (TC)      : {volumes['tc_ml']:.3f} mL",
        f"  - Enhancing Tumor (ET) : {volumes['et_ml']:.3f} mL",
        f"  - Peritumoral Edema    : {volumes['ed_ml']:.3f} mL",
        f"  - Necrotic Core (NCR)  : {volumes['ncr_ml']:.3f} mL",
        f"",
        f"Clinical Ratios:",
        f"  - ET / WT : {report['ratios']['et_to_wt']:.4f}",
        f"  - TC / WT : {report['ratios']['tc_to_wt']:.4f}",
    ]
    txt_path = out_root / "volumes_report.txt"
    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")

    print("\n".join(txt_lines))
    print(f"\nSaved outputs to: {out_root}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict 3D brain tumor mask & volumes for a new patient folder.")
    parser.add_argument("--input", type=str, required=True, help="Path to patient folder with FLAIR/T1/T1ce/T2 NIfTI files.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: outputs/predictions/<id>).")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--no-tta", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_patient_folder(
        patient_dir=Path(args.input),
        out_dir=Path(args.out_dir) if args.out_dir else None,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        use_tta=not args.no_tta,
    )