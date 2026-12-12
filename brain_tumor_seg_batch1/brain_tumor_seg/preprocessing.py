"""Preprocessing: raw BraTS case folders -> compact, normalised .npz files.

For each case:
  1. load the 4 MRI modalities (FLAIR, T1, T1ce, T2) and the segmentation,
  2. brain mask = voxels that are non-zero in any modality (BraTS is skull-stripped),
  3. crop to the brain bounding box (+ margin)  -> ~70% less memory, bbox saved for undoing it,
  4. per-modality normalisation INSIDE the brain only: clip to the 0.5-99.5 percentile of
     non-zero voxels, then z-score; background stays exactly 0,
  5. remap label 4 -> 3 so classes are 0,1,2,3,
  6. save float16 image + uint8 label (compressed).

    python preprocessing.py --root <...>/MICCAI_BraTS2020_TrainingData --out outputs/preprocessed
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import config
from niio import list_cases, load_case


def brain_bbox(mask: np.ndarray, margin: int = config.CROP_MARGIN):
    idx = np.where(mask)
    lo = [max(int(i.min()) - margin, 0) for i in idx]
    hi = [min(int(i.max()) + 1 + margin, s) for i, s in zip(idx, mask.shape)]
    return tuple(slice(l, h) for l, h in zip(lo, hi))


def normalise(image: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """image: (C,H,W,D) float32; brain: (H,W,D) bool. Returns z-scored image, background = 0."""
    out = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[0]):
        vals = image[c][brain]
        if vals.size == 0:
            continue
        lo, hi = np.percentile(vals, config.CLIP_PERCENTILES)
        v = np.clip(vals, lo, hi)
        mu, sd = float(v.mean()), float(v.std())
        out[c][brain] = (v - mu) / (sd if sd > 1e-6 else 1.0)
    return out


def remap_labels(seg: np.ndarray) -> np.ndarray:
    out = seg.astype(np.uint8).copy()
    out[seg == 4] = 3
    return out


def preprocess_case(args):
    case_dir, out_dir = args
    out_path = Path(out_dir) / f"{Path(case_dir).name}.npz"
    if out_path.exists():
        return Path(case_dir).name, "skipped", 0.0
    t0 = time.time()
    case = load_case(case_dir)
    image, seg = case["image"], case["seg"]
    brain = (image != 0).any(axis=0)
    box = brain_bbox(brain)
    crop = (slice(None),) + box
    img = normalise(image, brain)[crop].astype(np.float16)
    lab = remap_labels(seg)[box] if seg is not None else np.zeros(img.shape[1:], np.uint8)
    np.savez_compressed(
        out_path, image=img, label=lab,
        bbox=np.array([[s.start, s.stop] for s in box], dtype=np.int16),
        shape=np.array(image.shape[1:], dtype=np.int16),
        voxel=np.asarray(case["voxel"], dtype=np.float32),
        affine=np.asarray(case["affine"], dtype=np.float64),
        has_label=np.array(seg is not None))
    return Path(case_dir).name, "ok", time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder that contains the BraTS20_* case folders")
    ap.add_argument("--out", default="outputs/preprocessed")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="only first N cases (quick test)")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    cases = list_cases(a.root)
    if a.limit:
        cases = cases[: a.limit]
    print(f"{len(cases)} cases -> {a.out}")
    t0 = time.time()
    jobs = [(c, a.out) for c in cases]
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, status, sec in ex.map(preprocess_case, jobs):
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] {name} {status} ({sec:.1f}s)  elapsed {time.time() - t0:.0f}s", flush=True)
    sizes = [p.stat().st_size for p in Path(a.out).glob("*.npz")]
    info = {"n_cases": len(sizes), "total_MB": round(sum(sizes) / 1e6, 1),
            "clip_percentiles": config.CLIP_PERCENTILES, "margin": config.CROP_MARGIN}
    Path(a.out, "preprocess_info.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
