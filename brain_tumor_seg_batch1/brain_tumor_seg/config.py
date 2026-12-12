"""Project-wide constants (labels, regions, colours, defaults)."""

SEED = 42

# BraTS 2020 label ids in the raw segmentation files.
RAW_LABELS = {0: "background", 1: "NCR/NET (necrotic + non-enhancing core)", 2: "ED (edema)", 4: "ET (enhancing tumour)"}

# Training labels after remapping 4 -> 3 so classes are contiguous (0,1,2,3).
CLASSES = ("background", "NCR/NET", "edema", "enhancing")
NUM_CLASSES = 4

# BraTS evaluation regions, expressed on the REMAPPED labels.
REGIONS = {
    "WT": (1, 2, 3),   # whole tumour
    "TC": (1, 3),      # tumour core
    "ET": (3,),        # enhancing tumour
}

MODALITIES = ("flair", "t1", "t1ce", "t2")

# Intensity normalisation: clip to these percentiles of non-zero voxels, then z-score.
CLIP_PERCENTILES = (0.5, 99.5)

# Brain bounding-box margin (voxels) kept around the brain when cropping.
CROP_MARGIN = 4

# Patient-level split.
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}

# Chart palette (validated colour-blind-safe categorical set).
BLUE, ORANGE, TEAL, PURPLE = "#2A5CAA", "#E8730C", "#2A9D8F", "#8E5BB5"
NAVY = "#0B1F3A"
CLASS_COLORS = (None, PURPLE, BLUE, ORANGE)  # NCR, edema, enhancing
