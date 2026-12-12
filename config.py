"""Central configuration for BraTS 2020 NeuroVision AI pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "archive" / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
VAL_DIR = BASE_DIR / "archive" / "BraTS2020_ValidationData" / "MICCAI_BraTS2020_ValidationData"

OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

SEED = 42
MODALITIES = ("flair", "t1", "t1ce", "t2")