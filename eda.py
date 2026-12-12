import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config
from utils_io import list_cases, load_case

LIMIT = 0        # 0 = all cases | set 5 for a quick test
EDA_DIR = config.OUT_DIR / "eda"
EDA_DIR.mkdir(exist_ok=True)
BLUE, ORANGE, TEAL, PURPLE = "#2A5CAA", "#E8730C", "#2A9D8F", "#8E5BB5"


def analyse(case_dir):
    img, seg, vox = load_case(case_dir)
    vml = float(np.prod(vox)) / 1000.0            # voxel volume in mL
    brain = (img != 0).any(axis=0)
    idx = np.where(brain)
    row = {"id": case_dir.name,
           "ext_x": int(idx[0].max() - idx[0].min() + 1),
           "ext_y": int(idx[1].max() - idx[1].min() + 1),
           "ext_z": int(idx[2].max() - idx[2].min() + 1),
           "brain_ml": brain.sum() * vml,
           "wt_ml": (seg > 0).sum() * vml,
           "ncr_ml": (seg == 1).sum() * vml,
           "edema_ml": (seg == 2).sum() * vml,
           "enh_ml": (seg == 4).sum() * vml}
    nb = brain.sum()
    row["frac_bg"] = ((seg == 0) & brain).sum() / nb
    row["frac_ncr"] = (seg == 1).sum() / nb
    row["frac_edema"] = (seg == 2).sum() / nb
    row["frac_enh"] = (seg == 4).sum() / nb
    if (seg > 0).any():                            # tumour centre relative to image size
        c = [np.where(seg > 0)[i].mean() / seg.shape[i] for i in range(3)]
    else:
        c = [np.nan] * 3
    row["cx"], row["cy"], row["cz"] = c
    for k, m in enumerate(config.MODALITIES):
        row[f"{m}_mean"] = float(img[k][brain].mean())
    return row


def main():
    cases = list_cases()
    if LIMIT:
        cases = cases[:LIMIT]
    rows, failed = [], []
    for i, c in enumerate(cases, 1):
        try:
            rows.append(analyse(c))
        except Exception as e:                     # keep going, report at the end
            failed.append((c.name, str(e)))
            print(f"FAILED {c.name}: {e}", flush=True)
        if i % 20 == 0 or i == len(cases):
            print(f"[{i}/{len(cases)}] {c.name}", flush=True)
    df = pd.DataFrame(rows)

    # merge grade (HGG/LGG), age and survival
    mp = pd.read_csv(config.TRAIN_DIR / "name_mapping.csv")[["BraTS_2020_subject_ID", "Grade"]]
    df = df.merge(mp, left_on="id", right_on="BraTS_2020_subject_ID", how="left").drop(columns="BraTS_2020_subject_ID")
    sv = pd.read_csv(config.TRAIN_DIR / "survival_info.csv")
    sv["Survival_days"] = pd.to_numeric(sv["Survival_days"], errors="coerce")
    df = df.merge(sv, left_on="id", right_on="Brats20ID", how="left")
    df.to_csv(EDA_DIR / "eda_stats.csv", index=False)

    # 1) grade balance
    fig, ax = plt.subplots(figsize=(5, 4))
    df["Grade"].value_counts().plot.bar(ax=ax, color=[BLUE, ORANGE])
    ax.set_title("HGG vs LGG"); ax.set_ylabel("patients")
    fig.tight_layout(); fig.savefig(EDA_DIR / "01_grade_balance.png", dpi=150); plt.close(fig)

    # 2) whole tumour volume
    fig, ax = plt.subplots(figsize=(6, 4))
    for g, col in (("HGG", BLUE), ("LGG", ORANGE)):
        ax.hist(df.loc[df.Grade == g, "wt_ml"].dropna(), bins=25, alpha=.7, color=col, label=g)
    ax.set_xlabel("whole tumour volume (mL)"); ax.set_ylabel("patients"); ax.legend()
    fig.tight_layout(); fig.savefig(EDA_DIR / "02_tumor_volume.png", dpi=150); plt.close(fig)

    # 3) sub-region volumes
    fig, ax = plt.subplots(figsize=(6, 4))
    cols = ["ncr_ml", "edema_ml", "enh_ml"]
    ax.boxplot([df[c].dropna() for c in cols])
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["NCR/NET", "Edema", "Enhancing"])
    ax.set_ylabel("volume (mL)"); ax.set_title("Sub-region volumes")
    fig.tight_layout(); fig.savefig(EDA_DIR / "03_subregion_volumes.png", dpi=150); plt.close(fig)

    # 4) class imbalance (fraction of brain voxels)
    fig, ax = plt.subplots(figsize=(6, 4))
    fr = df[["frac_bg", "frac_ncr", "frac_edema", "frac_enh"]].mean()
    ax.bar(["background", "NCR/NET", "edema", "enhancing"], fr.values,
           color=[TEAL, PURPLE, BLUE, ORANGE])
    ax.set_yscale("log"); ax.set_ylabel("fraction of brain voxels (log)")
    ax.set_title("Class imbalance")
    fig.tight_layout(); fig.savefig(EDA_DIR / "04_class_imbalance.png", dpi=150); plt.close(fig)

    # 5) brain extent (decides the patch size)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([df.ext_x, df.ext_y, df.ext_z])
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["x", "y", "z"])
    ax.set_ylabel("brain extent (voxels)")
    fig.tight_layout(); fig.savefig(EDA_DIR / "05_brain_extent.png", dpi=150); plt.close(fig)

    # 6) mean intensity per modality
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([df[f"{m}_mean"] for m in config.MODALITIES])
    ax.set_xticks(range(1, 5)); ax.set_xticklabels([m.upper() for m in config.MODALITIES])
    ax.set_ylabel("mean brain intensity"); ax.set_title("Intensity varies between scans -> normalise")
    fig.tight_layout(); fig.savefig(EDA_DIR / "06_intensity_by_modality.png", dpi=150); plt.close(fig)

    # 7) tumour location
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df.cx, df.cy, s=10, color=BLUE, alpha=.6)
    ax.set_xlabel("x (relative)"); ax.set_ylabel("y (relative)"); ax.set_title("Tumour centre")
    fig.tight_layout(); fig.savefig(EDA_DIR / "07_tumor_location.png", dpi=150); plt.close(fig)

    # 8) age vs survival
    s = df.dropna(subset=["Age", "Survival_days"])
    if len(s):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(s.Age, s.Survival_days, s=14, color=TEAL)
        ax.set_xlabel("age"); ax.set_ylabel("survival (days)")
        fig.tight_layout(); fig.savefig(EDA_DIR / "08_survival.png", dpi=150); plt.close(fig)

    print("\n--- summary ---")
    print("cases analysed:", len(df), "| failed:", len(failed))
    print(df[["wt_ml", "ncr_ml", "edema_ml", "enh_ml", "ext_x", "ext_y", "ext_z"]].describe().round(1).to_string())
    print("\nclass fractions:\n", fr.round(5).to_string())
    print("\nsaved to:", EDA_DIR)


if __name__ == "__main__":
    main()