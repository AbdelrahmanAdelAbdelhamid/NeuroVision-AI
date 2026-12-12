import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import config
from utils_io import list_cases, load_case

OUT = config.OUT_DIR / "preprocessed"
OUT.mkdir(exist_ok=True)

LIMIT = 0              # 0 = all cases | set 3 for a quick test
WORKERS = 2            # parallel processes (raise to 3-4 if your PC is strong)
MARGIN = 4             # voxels kept around the brain when cropping
CLIP = (0.5, 99.5)     # intensity clipping percentiles


def brain_bbox(brain, margin=MARGIN):
    idx = np.where(brain)
    lo = [max(int(i.min()) - margin, 0) for i in idx]
    hi = [min(int(i.max()) + 1 + margin, s) for i, s in zip(idx, brain.shape)]
    return tuple(slice(l, h) for l, h in zip(lo, hi))


def normalise(img, brain):
    """Per-modality clip + z-score computed inside the brain only; background stays 0."""
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[0]):
        v = img[c][brain]
        lo, hi = np.percentile(v, CLIP)
        v = np.clip(v, lo, hi)
        sd = v.std()
        out[c][brain] = (v - v.mean()) / (sd if sd > 1e-6 else 1.0)
    return out


def process(case_dir):
    name = case_dir.name
    out_path = OUT / f"{name}.npz"
    if out_path.exists():
        return name, "skipped"
    try:
        img, seg, vox = load_case(case_dir)
        brain = (img != 0).any(axis=0)
        box = brain_bbox(brain)
        crop = (slice(None),) + box
        image = normalise(img, brain)[crop].astype(np.float16)
        label = seg.copy()
        label[seg == 4] = 3                      # remap 4 -> 3
        label = label[box].astype(np.uint8)
        tmp = OUT / f"{name}.tmp.npz"            # write to a temp file, then rename
        np.savez_compressed(
            tmp, image=image, label=label,
            bbox=np.array([[s.start, s.stop] for s in box], dtype=np.int16),
            shape=np.array(seg.shape, dtype=np.int16),
            voxel=np.array(vox, dtype=np.float32))
        os.replace(tmp, out_path)
        return name, "ok"
    except Exception as e:
        return name, f"FAILED: {e}"


def main():
    cases = list_cases()
    if LIMIT:
        cases = cases[:LIMIT]
    print(f"{len(cases)} cases -> {OUT}")
    t0 = time.time()
    failed = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, (name, status) in enumerate(ex.map(process, cases), 1):
            if status.startswith("FAILED"):
                failed.append((name, status))
                print(name, status, flush=True)
            if i % 10 == 0 or i == len(cases):
                print(f"[{i}/{len(cases)}] {name} {status}  elapsed {time.time() - t0:.0f}s", flush=True)

    files = sorted(OUT.glob("BraTS*.npz"))
    files = [f for f in files if ".tmp" not in f.name]
    total_mb = sum(f.stat().st_size for f in files) / 1e6
    print(f"\ndone: {len(files)} files, {total_mb:.0f} MB, failed: {len(failed)}")

    # sanity check on the first file
    if files:
        d = np.load(files[0])
        im, lb = d["image"].astype(np.float32), d["label"]
        brain = (im != 0).any(axis=0)
        print("check", files[0].name)
        print("  image shape:", im.shape, "| label shape:", lb.shape)
        print("  label values:", np.unique(lb))
        print("  mean/std inside brain per channel:",
              [(round(float(im[c][brain].mean()), 2), round(float(im[c][brain].std()), 2)) for c in range(4)])


if __name__ == "__main__":
    main()