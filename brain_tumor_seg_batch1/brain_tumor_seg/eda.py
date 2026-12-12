"""Exploratory data analysis over all cases (CPU only, no GPU needed).

For every case it measures: image size, voxel size, per-modality intensity statistics,
brain bounding box, volume of each tumour sub-region (mL), tumour centroid. Then it joins
grade (name_mapping.csv) and survival (survival_info.csv) and writes:

  outputs/eda/eda_stats.csv        one row per case
  outputs/eda/summary.json         dataset-level numbers used in the report
  outputs/eda/figures/*.png        8 figures

    python eda.py --root <...>/MICCAI_BraTS2020_TrainingData \
                  --mapping <...>/name_mapping.csv --survival <...>/survival_info.csv
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config
from niio import list_cases, load_case

REGION_NAMES = {1: "NCR", 2: "ED", 4: "ET"}


def analyse(case_dir):
    c = load_case(case_dir)
    img, seg, vox = c["image"], c["seg"], c["voxel"]
    ml = float(np.prod(vox)) / 1000.0
    brain = (img != 0).any(axis=0)
    row = {"id": c["id"], "shape": "x".join(map(str, img.shape[1:])),
           "voxel_mm3": float(np.prod(vox)), "brain_ml": float(brain.sum()) * ml}
    idx = np.where(brain)
    for ax, i in zip("xyz", idx):
        row[f"brain_{ax}"] = int(i.max() - i.min() + 1)
    for k, m in enumerate(config.MODALITIES):
        v = img[k][brain]
        row[f"{m}_mean"], row[f"{m}_std"] = float(v.mean()), float(v.std())
        row[f"{m}_p50"], row[f"{m}_p99"] = float(np.median(v)), float(np.percentile(v, 99))
    proj = None
    if seg is not None:
        cnt = np.bincount(seg.ravel().astype(np.int64), minlength=5)
        row.update(ncr_ml=cnt[1] * ml, ed_ml=cnt[2] * ml, et_ml=cnt[4] * ml)
        row["wt_ml"] = row["ncr_ml"] + row["ed_ml"] + row["et_ml"]
        row["tc_ml"] = row["ncr_ml"] + row["et_ml"]
        row["tumor_frac_of_brain"] = row["wt_ml"] / max(row["brain_ml"], 1e-6)
        row["has_et"] = bool(cnt[4] > 0)
        wt = seg > 0
        if wt.any():
            ti = np.where(wt)
            for ax, i in zip("xyz", ti):
                row[f"tumor_c{ax}"] = float(i.mean()) / seg.shape["xyz".index(ax)]
        proj = tuple(wt.sum(axis=a).astype(np.float32) for a in range(3))
        row["labels_present"] = ",".join(str(int(u)) for u in np.unique(seg))
    return row, proj


def load_tables(mapping, survival):
    meta = pd.DataFrame()
    if mapping:
        m = pd.read_csv(mapping)
        meta = m[["BraTS_2020_subject_ID", "Grade"]].rename(columns={"BraTS_2020_subject_ID": "id", "Grade": "grade"})
    if survival:
        s = pd.read_csv(survival).rename(columns={"Brats20ID": "id", "Age": "age", "Survival_days": "survival_raw",
                                                  "Extent_of_Resection": "resection"})
        s["alive_censored"] = s["survival_raw"].astype(str).str.contains("ALIVE", case=False)
        s["survival_days"] = pd.to_numeric(s["survival_raw"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        meta = s[["id", "age", "survival_days", "alive_censored", "resection"]] if meta.empty else \
            meta.merge(s[["id", "age", "survival_days", "alive_censored", "resection"]], on="id", how="left")
    return meta


def figures(df, proj, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 110})
    B, O, T, P = config.BLUE, config.ORANGE, config.TEAL, config.PURPLE
    out.mkdir(parents=True, exist_ok=True)
    has_grade = "grade" in df.columns and df["grade"].notna().any()
    grades = sorted(df["grade"].dropna().unique()) if has_grade else []
    gcol = {"HGG": O, "LGG": B}

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=130)
        plt.close(fig)

    # 1 grade balance
    if has_grade:
        fig, ax = plt.subplots(figsize=(4.5, 3.4))
        n = df["grade"].value_counts().reindex(grades)
        ax.bar(grades, n.values, color=[gcol.get(g, T) for g in grades])
        for i, v in enumerate(n.values):
            ax.text(i, v, f"{v}  ({100 * v / n.sum():.0f}%)", ha="center", va="bottom")
        ax.set_title("Cases per tumour grade"); ax.set_ylabel("patients")
        save(fig, "01_grade_balance")

    # 2 tumour volume distribution
    if "wt_ml" in df:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        bins = np.linspace(0, df["wt_ml"].max(), 30)
        if has_grade:
            for g in grades:
                ax.hist(df.loc[df.grade == g, "wt_ml"], bins=bins, alpha=.65, color=gcol.get(g, T), label=g)
            ax.legend(frameon=False)
        else:
            ax.hist(df["wt_ml"], bins=bins, color=B)
        ax.set_title("Whole-tumour volume per patient"); ax.set_xlabel("mL"); ax.set_ylabel("patients")
        save(fig, "02_tumor_volume")

        # 3 sub-region volumes
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        parts = [("ncr_ml", "NCR/NET", P), ("ed_ml", "Edema", B), ("et_ml", "Enhancing", O)]
        pos = np.arange(len(parts)); w = .36 if has_grade else .6
        groups = grades if has_grade else [None]
        for gi, g in enumerate(groups):
            sub = df if g is None else df[df.grade == g]
            bp = ax.boxplot([sub[c].values for c, _, _ in parts], positions=pos + (gi - (len(groups) - 1) / 2) * w,
                            widths=w * .85, patch_artist=True, showfliers=False)
            for patch, (_, _, col) in zip(bp["boxes"], parts):
                patch.set_facecolor(col); patch.set_alpha(.35 + .4 * gi)
            for m in bp["medians"]:
                m.set_color("black")
        ax.set_xticks(pos); ax.set_xticklabels([n for _, n, _ in parts])
        ax.set_ylabel("volume (mL)"); ax.set_title("Sub-region volumes" + (f" ({' | '.join(groups)})" if has_grade else ""))
        save(fig, "03_subregion_volumes")

        # 4 class imbalance
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        tot = df["brain_ml"].sum()
        vals = [1 - df["wt_ml"].sum() / tot, df["ncr_ml"].sum() / tot, df["ed_ml"].sum() / tot, df["et_ml"].sum() / tot]
        ax.bar(["Background", "NCR/NET", "Edema", "Enhancing"], vals, color=["#9aa7b8", P, B, O])
        ax.set_yscale("log"); ax.set_ylabel("share of brain voxels (log)")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{100 * v:.2f}%", ha="center", va="bottom", fontsize=9)
        ax.set_title("Class imbalance inside the brain")
        save(fig, "04_class_imbalance")

    # 5 brain bounding box
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, k in zip(axs, "xyz"):
        ax.hist(df[f"brain_{k}"], bins=20, color=T)
        ax.axvline(df[f"brain_{k}"].max(), color=O, ls="--"); ax.set_title(f"brain extent {k.upper()} (voxels)")
    axs[0].set_ylabel("patients")
    save(fig, "05_brain_extent")

    # 6 intensity per modality
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    mods = list(config.MODALITIES)
    ax.boxplot([df[f"{m}_p50"] for m in mods], patch_artist=True,
               boxprops=dict(facecolor=B, alpha=.4), medianprops=dict(color="black"), showfliers=False)
    ax.set_xticks(range(1, len(mods) + 1)); ax.set_xticklabels(mods)
    ax.set_ylabel("median brain intensity (raw)"); ax.set_title("Raw intensity varies across scans -> per-scan z-score needed")
    save(fig, "06_intensity_by_modality")

    # 7 tumour location
    if proj is not None:
        fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
        for ax, p, t in zip(axs, proj, ("axial (sum over z)", "coronal (sum over y)", "sagittal (sum over x)")):
            ax.imshow(np.rot90(p / max(len(df), 1)), cmap="magma"); ax.set_title(t); ax.axis("off")
        fig.suptitle("Where tumours occur (mean whole-tumour projection)", fontweight="bold")
        save(fig, "07_tumor_location")

    # 8 survival / age
    if "survival_days" in df and df["survival_days"].notna().any():
        d = df.dropna(subset=["survival_days"])
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
        if "wt_ml" in d:
            axs[0].scatter(d["wt_ml"], d["survival_days"], s=16, color=O, alpha=.7)
            axs[0].set_xlabel("whole-tumour volume (mL)"); axs[0].set_ylabel("survival (days)")
            axs[0].set_title(f"Survival vs tumour size (n={len(d)})")
        axs[1].scatter(d["age"], d["survival_days"], s=16, color=B, alpha=.7)
        axs[1].set_xlabel("age (years)"); axs[1].set_ylabel("survival (days)"); axs[1].set_title("Survival vs age")
        save(fig, "08_survival")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--mapping", default=None)
    ap.add_argument("--survival", default=None)
    ap.add_argument("--out", default="outputs/eda")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cases = list_cases(a.root)
    if a.limit:
        cases = cases[: a.limit]
    print(f"analysing {len(cases)} cases ...")
    rows, proj, t0 = [], None, time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (row, p) in enumerate(ex.map(analyse, cases), 1):
            rows.append(row)
            if p is not None:
                proj = p if proj is None else tuple(x + y for x, y in zip(proj, p))
            if i % 20 == 0 or i == len(cases):
                print(f"[{i}/{len(cases)}] {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    meta = load_tables(a.mapping, a.survival)
    if not meta.empty:
        df = df.merge(meta, on="id", how="left")
    df.to_csv(out / "eda_stats.csv", index=False)

    summary = {"n_cases": int(len(df)), "shapes": df["shape"].value_counts().to_dict(),
               "voxel_mm3": sorted(df["voxel_mm3"].round(3).unique().tolist())}
    if "wt_ml" in df:
        summary.update(
            wt_ml_median=float(df.wt_ml.median()), wt_ml_min=float(df.wt_ml.min()), wt_ml_max=float(df.wt_ml.max()),
            patients_without_enhancing=int((~df.has_et).sum()),
            labels_seen=sorted({int(x) for s in df.labels_present for x in s.split(",")}))
    if "grade" in df:
        summary["grades"] = df["grade"].value_counts().to_dict()
    summary["brain_extent_max"] = {k: int(df[f"brain_{k}"].max()) for k in "xyz"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    figures(df, proj, out / "figures")
    print(json.dumps(summary, indent=1))
    print("saved ->", out)


if __name__ == "__main__":
    main()
