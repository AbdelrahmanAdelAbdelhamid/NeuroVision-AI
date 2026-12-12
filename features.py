"""Per-case tumour features + tumour atlas + per-slice profiles.

Outputs (in outputs/):
  features.csv   one row per patient: volumes, ratios, shape, location, intensity statistics
  atlas.npz      how often each voxel is tumour, per grade and class (half resolution)
  profiles.npz   tumour area on every axial slice, per patient and class
"""
import gc
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import config
from utils_io import list_cases, load_case

OUT_CSV = config.OUT_DIR / "features.csv"
OUT_ATLAS = config.OUT_DIR / "atlas.npz"
OUT_PROF = config.OUT_DIR / "profiles.npz"
CACHE = config.OUT_DIR / "features_cache"      # one small file per finished patient (resume)
CACHE.mkdir(exist_ok=True)

LIMIT = 0          # 0 = all cases | set 3 for a quick test
WORKERS = 1        # keep 1 on PCs with limited RAM
DS = 2             # atlas downsampling factor
CLIP = (0.5, 99.5)  # must match preprocessing.py
STRUCT = np.ones((3, 3, 3), dtype=bool)   # 26-connectivity
CLASSES = ("wt", "ncr", "ed", "et")       # atlas / profile order


def channel_stats(v):
    """Clip bounds and mean/std of the clipped brain voxels (same rule as preprocessing.py)."""
    lo, p99, hi = np.percentile(v, [CLIP[0], 99.0, CLIP[1]])
    c = np.clip(v, lo, hi)
    sd = float(c.std())
    return float(lo), float(hi), float(c.mean()), (sd if sd > 1e-6 else 1.0), float(p99)


def zmean(chan, mask, st):
    """Mean z-score of a region without building a full normalised volume (saves ~140 MB)."""
    lo, hi, mu, sd, _ = st
    return float((np.clip(chan[mask], lo, hi).mean() - mu) / sd)


def zstd(chan, mask, st):
    lo, hi, _, sd, _ = st
    return float(np.clip(chan[mask], lo, hi).std() / sd)


def compute(case_dir):
    img, seg, vox = load_case(case_dir)
    vox = np.asarray(vox, dtype=np.float64)
    vmm3 = float(np.prod(vox))
    vml = vmm3 / 1000.0
    brain = (img != 0).any(axis=0)
    n_brain = int(brain.sum())

    wt = seg > 0
    masks = {"wt": wt, "tc": (seg == 1) | (seg == 4),
             "ncr": seg == 1, "ed": seg == 2, "et": seg == 4}
    row = {"id": case_dir.name}

    # ---- volumes and ratios
    row["brain_ml"] = n_brain * vml
    for k, m in masks.items():
        row[f"{k}_ml"] = float(m.sum() * vml)
    n_wt = int(wt.sum())
    row["tumor_brain_pct"] = 100.0 * n_wt / max(n_brain, 1)
    for k in ("tc", "ncr", "ed", "et"):
        row[f"{k}_wt"] = masks[k].sum() / n_wt if n_wt else np.nan

    # ---- shape, extent, location
    if n_wt:
        idx = np.where(wt)
        lo = np.array([i.min() for i in idx])
        hi = np.array([i.max() for i in idx])
        size_vox = hi - lo + 1
        size_mm = size_vox * vox
        row["bbox_x_mm"], row["bbox_y_mm"], row["bbox_z_mm"] = [float(v) for v in size_mm]
        row["bbox_fill"] = n_wt / float(np.prod(size_vox))
        row["equiv_diameter_mm"] = float((6.0 * n_wt * vmm3 / np.pi) ** (1 / 3))
        surf = int((wt & ~ndi.binary_erosion(wt)).sum())
        row["surface_irregularity"] = surf / (n_wt ** (2 / 3))     # larger = more irregular
        lab, n_cc = ndi.label(wt, STRUCT)
        sizes = np.bincount(lab[lab > 0])[1:]                      # only tumour voxels (low memory)
        row["n_cc"] = int(n_cc)
        row["n_cc_big"] = int((sizes >= 500).sum())                # components >= 0.5 mL
        row["largest_cc_frac"] = float(sizes.max() / n_wt)
        del lab
        area_z = wt.sum(axis=(0, 1))
        row["z_extent_slices"] = int((area_z > 0).sum())
        row["max_slice_area_mm2"] = float(area_z.max() * vox[0] * vox[1])
        row["max_slice_z"] = int(area_z.argmax())
        cen = np.array([i.mean() for i in idx]) * vox
        bidx = np.where(brain)
        bcen = np.array([i.mean() for i in bidx]) * vox
        del bidx
        row["cent_x_mm"], row["cent_y_mm"], row["cent_z_mm"] = [float(v) for v in cen]
        row["x_offset_mm"] = float(cen[0] - bcen[0])               # sign depends on image orientation
        row["dist_from_center_mm"] = float(np.linalg.norm(cen - bcen))

    # ---- intensity statistics (z-scored per region and modality), one channel at a time
    regions = {"ncr": masks["ncr"], "ed": masks["ed"], "et": masks["et"], "nab": brain & ~wt}
    sub = (slice(None, None, DS),) * 3
    tmpl = None
    for k, mod in enumerate(config.MODALITIES):
        chan = img[k]
        v = chan[brain]
        st = channel_stats(v)
        row[f"raw_{mod}_mean"] = float(v.mean())
        row[f"raw_{mod}_std"] = float(v.std())
        row[f"raw_{mod}_p99"] = st[4]
        del v
        for rn, rm in regions.items():
            row[f"{mod}_{rn}"] = zmean(chan, rm, st) if rm.any() else np.nan
        if mod == "t1ce" and masks["tc"].any():
            row["t1ce_tc_std"] = zstd(chan, masks["tc"], st)
        if mod == "flair" and n_wt:
            row["flair_wt_std"] = zstd(chan, wt, st)
        if mod == "t1":                                            # anatomical template for the atlas
            tmpl = (np.clip(chan[sub], 0, st[4]) / max(st[4], 1e-6) * brain[sub]).astype(np.float16)
    row["t1ce_et_contrast"] = row["t1ce_et"] - row["t1ce_nab"]
    row["flair_ed_contrast"] = row["flair_ed"] - row["flair_nab"]
    row.setdefault("t1ce_tc_std", np.nan)
    row.setdefault("flair_wt_std", np.nan)
    row["labels"] = "".join(str(v) for v in np.unique(seg))

    # ---- per-slice profile + atlas contributions
    prof = np.stack([masks[c].sum(axis=(0, 1)) for c in CLASSES]).astype(np.uint32)
    amask = np.stack([masks[c][sub] for c in CLASSES]).astype(np.uint8)
    return row, prof, amask, brain[sub].astype(np.uint8), tmpl


def process(args):
    case_dir, grade = args
    cp = CACHE / f"{case_dir.name}.npz"
    try:
        if cp.exists():                                            # resume: this patient is already done
            try:
                d = np.load(cp)
                return (json.loads(str(d["row"])), d["prof"], d["amask"], d["bsub"],
                        d["tmpl"].astype(np.float32), grade, None)
            except Exception:
                pass                                               # damaged cache file: recompute
        row, prof, amask, bsub, tmpl = compute(case_dir)
        tmp = CACHE / f"{case_dir.name}.tmp.npz"
        np.savez_compressed(tmp, row=json.dumps(row, default=float), prof=prof, amask=amask,
                            bsub=bsub, tmpl=tmpl)
        os.replace(tmp, cp)
        gc.collect()
        return row, prof, amask, bsub, tmpl.astype(np.float32), grade, None
    except Exception as e:
        gc.collect()
        return {"id": case_dir.name}, None, None, None, None, grade, str(e)


def main():
    cases = list_cases()
    if LIMIT:
        cases = cases[:LIMIT]
    mp = pd.read_csv(config.TRAIN_DIR / "name_mapping.csv")
    gmap = dict(zip(mp["BraTS_2020_subject_ID"], mp["Grade"]))
    jobs = [(c, gmap.get(c.name, "HGG")) for c in cases]
    print(f"{len(jobs)} cases, {WORKERS} workers")

    rows, profs, pids, pgrades, failed = [], [], [], [], []
    atlas = brain_f = tmpl_sum = None
    counts = np.zeros(2, dtype=np.int32)             # [HGG, LGG]
    t0 = time.time()
    consecutive = 0
    with ProcessPoolExecutor(max_workers=WORKERS, max_tasks_per_child=15) as ex:
        for i, (row, prof, amask, bsub, tmpl, grade, err) in enumerate(ex.map(process, jobs), 1):
            if err:
                failed.append((row["id"], err))
                print("FAILED", row["id"], err, flush=True)
                consecutive += 1
                if consecutive >= 5:
                    print("\nSTOPPED: 5 failures in a row (usually out of memory). Close other programs "
                          "(Chrome, the web app) and run again; finished patients are saved and will be skipped.")
                    ex.shutdown(wait=False, cancel_futures=True)
                    return
                continue
            consecutive = 0
            gi = 0 if grade == "HGG" else 1
            if atlas is None:
                atlas = np.zeros((2,) + amask.shape, dtype=np.uint16)
                brain_f = np.zeros(bsub.shape, dtype=np.uint16)
                tmpl_sum = np.zeros(tmpl.shape, dtype=np.float32)
            atlas[gi] += amask
            brain_f += bsub
            tmpl_sum += tmpl
            counts[gi] += 1
            rows.append(row); profs.append(prof); pids.append(row["id"]); pgrades.append(grade)
            if i % 20 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {row['id']}  elapsed {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    np.savez_compressed(OUT_ATLAS, freq=atlas, counts=counts, brain_freq=brain_f,
                        template=tmpl_sum / max(int(counts.sum()), 1), ds=DS)
    np.savez_compressed(OUT_PROF, ids=np.array(pids), grade=np.array(pgrades),
                        area=np.stack(profs), classes=np.array(CLASSES))

    print("\n--- done ---")
    print("patients:", len(df), "| failed:", len(failed), "| columns:", df.shape[1])
    print("patients per grade [HGG, LGG]:", counts.tolist())
    print("columns with missing values (e.g. no enhancing tumour):")
    miss = df.isna().sum()
    print(miss[miss > 0].to_string() if (miss > 0).any() else "none")
    print("saved:", OUT_CSV.name, OUT_ATLAS.name, OUT_PROF.name)


if __name__ == "__main__":
    main()