import json
import random
from collections import defaultdict

import pandas as pd
import config

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def make_splits(seed=config.SEED):
    mp = pd.read_csv(config.TRAIN_DIR / "name_mapping.csv")
    by_grade = defaultdict(list)
    for sid, grade in zip(mp["BraTS_2020_subject_ID"], mp["Grade"]):
        by_grade[grade].append(sid)

    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for grade, ids in sorted(by_grade.items()):     # split each grade separately
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        n_test = round(n * FRACTIONS["test"])
        n_val = round(n * FRACTIONS["val"])
        out["test"] += ids[:n_test]
        out["val"] += ids[n_test:n_test + n_val]
        out["train"] += ids[n_test + n_val:]
    for k in out:
        out[k] = sorted(out[k])
    grades = {sid: g for g, ids in by_grade.items() for sid in ids}
    return out, grades


def main():
    splits, grades = make_splits()
    all_ids = [i for v in splits.values() for i in v]
    assert len(all_ids) == len(set(all_ids)), "a patient appears in two splits!"

    for name, ids in splits.items():
        counts = {g: sum(grades[i] == g for i in ids) for g in sorted(set(grades.values()))}
        print(f"{name:5s} n={len(ids):3d}  {counts}")

    path = config.OUT_DIR / "splits.json"
    path.write_text(json.dumps({"seed": config.SEED, "splits": splits, "grade": grades}, indent=1))
    print("saved to:", path)


if __name__ == "__main__":
    main()