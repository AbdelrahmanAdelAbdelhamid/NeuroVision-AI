from pathlib import Path
import numpy as np
import nibabel as nib
import config


def list_cases(root=config.TRAIN_DIR):
    """Sorted list of all case folders."""
    return sorted(p for p in Path(root).iterdir()
                  if p.is_dir() and p.name.startswith("BraTS"))


def find_seg(case_dir):
    """Find the mask file. In BraTS 2020 case 355 it is named differently."""
    case_dir = Path(case_dir)
    exact = case_dir / f"{case_dir.name}_seg.nii"
    if exact.exists():
        return exact
    for p in sorted(case_dir.glob("*.nii")):
        if "seg" in p.name.lower():          # e.g. W39_1998.09.19_Segm.nii
            return p
    raise FileNotFoundError(f"no mask found in {case_dir}")


def load_case(case_dir):
    """Returns image (4,H,W,D), seg (H,W,D), voxel size in mm."""
    case_dir = Path(case_dir)
    cid = case_dir.name
    chans = []
    for m in config.MODALITIES:
        f = nib.load(case_dir / f"{cid}_{m}.nii")
        chans.append(np.asanyarray(f.dataobj).astype(np.float32))
        voxel = tuple(float(v) for v in f.header.get_zooms()[:3])
    seg = np.asanyarray(nib.load(find_seg(case_dir)).dataobj).astype(np.uint8)
    return np.stack(chans), seg, voxel


if __name__ == "__main__":      # quick self-test
    cases = list_cases()
    print("number of cases:", len(cases))
    img, seg, voxel = load_case(cases[0])
    print("case:", cases[0].name)
    print("image shape:", img.shape)
    print("mask values:", np.unique(seg))
    print("voxel size (mm):", voxel)