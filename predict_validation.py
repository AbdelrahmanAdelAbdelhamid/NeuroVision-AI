"""
predict_validation.py
---------------------
Run inference and volumetry on the 125 unlabeled BraTS 2020 Validation cases
(no ground truth masks, so no Dice/HD95 — outputs predicted masks, volumes CSV,
and sample dark-theme axial overlay figures).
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

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

import config
from inference import (
    load_checkpoint_model,
    predict_mask,
    remap_labels_for_brats,
    uncrop_to_original,
)
from predict import _find_modality_files, _preprocess_patient, _save_prediction_figure
from volumetry import compute_volumes_ml


VAL_CSV_COLS = [
    "id",
    "wt_ml",
    "tc_ml",
    "et_ml",
    "ed_ml",
    "ncr_ml",
    "et_to_wt",
    "tc_to_wt",
    "time_sec",
]


def _find_validation_dir() -> Path:
    for attr in ("VAL_DIR", "VALIDATION_DIR"):
        d = getattr(config, attr, None)
        if d and Path(d).exists():
            return Path(d)
    default_p = Path("archive/BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData")
    if default_p.exists():
        return default_p
    raise FileNotFoundError("Could not locate MICCAI_BraTS2020_ValidationData directory.")


def run_validation_125(
    val_dir: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    use_tta: bool = True,
    save_nifti: bool = False,
    save_figures_limit: int = 12,
    limit: int = 0,
) -> Dict[str, Any]:
    """Run batch inference on all unlabeled BraTS 2020 validation cases."""
    val_root = Path(val_dir) if val_dir else _find_validation_dir()
    out_root = Path(out_dir) if out_dir else (Path(getattr(config, "OUT_DIR", "outputs")) / "validation_125")
    out_root.mkdir(parents=True, exist_ok=True)
    figs_dir = out_root / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    if save_nifti:
        masks_dir = out_root / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)

    patient_dirs = sorted([p for p in val_root.iterdir() if p.is_dir()])
    if limit > 0:
        patient_dirs = patient_dirs[:limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint_model(checkpoint_path=checkpoint_path, device=device)
    patch_size = tuple(ckpt.get("patch_size", (96, 96, 96)))

    print(
        f"Running validation inference on {len(patient_dirs)} unlabeled cases "
        f"| model={ckpt['model_config']['model_name']} | TTA={use_tta}"
    )

    rows: List[Dict[str, Any]] = []
    for idx, pdir in enumerate(tqdm(patient_dirs, desc="Val-125")):
        cid = pdir.name
        try:
            mod_files = _find_modality_files(pdir)
            padded_4d, bbox, orig_shape, flair_orig, voxel_spacing, affine, pad_dims = _preprocess_patient(
                mod_files, patch_size=patch_size
            )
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

            (ph0, ph1), (pw0, pw1), (pd0, pd1) = pad_dims
            h_p, w_p, d_p = pred_padded.shape
            pred_cropped = pred_padded[ph0 : h_p - ph1, pw0 : w_p - pw1, pd0 : d_p - pd1]
            pred_orig_0123 = uncrop_to_original(pred_cropped, bbox, orig_shape)
            pred_brats = remap_labels_for_brats(pred_orig_0123)

            if save_nifti:
                nib.save(
                    nib.Nifti1Image(pred_brats.astype(np.uint8), affine),
                    str(out_root / "masks" / f"{cid}_seg.nii.gz"),
                )

            vols = compute_volumes_ml(pred_brats, voxel_spacing=voxel_spacing)
            wt, tc, et = vols["wt_ml"], vols["tc_ml"], vols["et_ml"]

            rows.append({
                "id": cid,
                "wt_ml": wt,
                "tc_ml": tc,
                "et_ml": et,
                "ed_ml": vols["ed_ml"],
                "ncr_ml": vols["ncr_ml"],
                "et_to_wt": round(et / wt, 4) if wt > 0 else 0.0,
                "tc_to_wt": round(tc / wt, 4) if wt > 0 else 0.0,
                "time_sec": round(elapsed, 2),
            })

            if idx < save_figures_limit:
                t1ce_orig = nib.load(str(mod_files["t1ce"])).get_fdata(dtype=np.float32)
                _save_prediction_figure(
                    flair_orig, t1ce_orig, pred_brats, vols, cid, figs_dir / f"{cid}.png"
                )
        except Exception as exc:
            print(f"[WARN] Skipped {cid}: {exc}")

    csv_path = out_root / "validation_volumes.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=VAL_CSV_COLS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "n_processed": len(rows),
        "model_config": ckpt["model_config"],
        "use_tta": use_tta,
        "mean_wt_ml": round(float(np.mean([r["wt_ml"] for r in rows])), 2) if rows else 0.0,
        "mean_tc_ml": round(float(np.mean([r["tc_ml"] for r in rows])), 2) if rows else 0.0,
        "mean_et_ml": round(float(np.mean([r["et_ml"] for r in rows])), 2) if rows else 0.0,
        "csv_path": str(csv_path),
        "figures_dir": str(figs_dir),
    }
    (out_root / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Validation-125 Summary ===")
    print(f"Processed : {len(rows)} cases")
    print(f"Mean Vol  : WT={summary['mean_wt_ml']} mL | TC={summary['mean_tc_ml']} mL | ET={summary['mean_et_ml']} mL")
    print(f"Saved CSV : {csv_path}")
    print(f"Saved Figs: {figs_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on 125 unlabeled BraTS 2020 validation cases.")
    parser.add_argument("--val-dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--save-nifti", action="store_true")
    parser.add_argument("--figures", type=int, default=12, help="Number of sample PNGs to save.")
    parser.add_argument("--limit", type=int, default=0, help="Limit cases for a quick smoke test.")
    args = parser.parse_args()

    run_validation_125(
        val_dir=Path(args.val_dir) if args.val_dir else None,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        use_tta=not args.no_tta,
        save_nifti=args.save_nifti,
        save_figures_limit=args.figures,
        limit=args.limit,
    ) 