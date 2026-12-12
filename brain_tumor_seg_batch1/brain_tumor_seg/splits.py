"""Patient-level, grade-stratified train/val/test split.

Every BraTS case is a different patient, so splitting by case is splitting by patient:
no slice or scan of one patient can leak between sets. The split is stratified by tumour
grade (HGG/LGG) so each set keeps the same grade ratio, and saved to splits.json so every
later script (training, evaluation, report) uses exactly the same test set.

    python splits.py --mapping name_mapping.csv --out outputs/splits.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import config


def make_splits(mapping_csv, seed=config.SEED, fractions=None):
    fractions = fractions or config.SPLIT
    by_grade = defaultdict(list)
    with open(mapping_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_grade[row["Grade"]].append(row["BraTS_2020_subject_ID"])
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for grade, ids in sorted(by_grade.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * fractions["test"])) if n >= 3 else 0
        n_val = max(1, round(n * fractions["val"])) if n >= 3 else 0
        out["test"] += ids[:n_test]
        out["val"] += ids[n_test:n_test + n_val]
        out["train"] += ids[n_test + n_val:]
    for k in out:
        out[k] = sorted(out[k])
    grades = {i: g for g, ids in by_grade.items() for i in ids}
    summary = {k: {"n": len(v), **{g: sum(grades[i] == g for i in v) for g in sorted(by_grade)}}
               for k, v in out.items()}
    return {"seed": seed, "splits": out, "summary": summary, "grade": grades}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mapping", required=True, help="path to name_mapping.csv")
    ap.add_argument("--out", default="outputs/splits.json")
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args()
    res = make_splits(a.mapping, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res["summary"].items():
        print(f"{k:5s} {v}")
    print("saved", a.out)


if __name__ == "__main__":
    main()
