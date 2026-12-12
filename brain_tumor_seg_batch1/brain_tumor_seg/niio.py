"""NIfTI input/output.

Uses nibabel when it is installed. If it is not, falls back to a small pure-numpy
reader/writer (enough for the uncompressed/gzipped NIfTI-1 files used by BraTS), so the
data pipeline runs anywhere.
"""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

try:  # preferred path
    import nibabel as nib
except Exception:  # pragma: no cover - fallback path is tested instead
    nib = None

_DT = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64,
       256: np.int8, 512: np.uint16, 768: np.uint32}
_DT_CODE = {np.dtype(v): k for k, v in _DT.items()}


def _read_bytes(path: Path) -> bytes:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def _manual_read(path: Path):
    raw = _read_bytes(path)
    end = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dim = struct.unpack(end + "8h", raw[40:56])
    dtype = _DT[struct.unpack(end + "h", raw[70:72])[0]]
    pix = struct.unpack(end + "8f", raw[76:108])
    offset = int(struct.unpack(end + "f", raw[108:112])[0])
    slope, inter = struct.unpack(end + "2f", raw[112:120])
    shape = tuple(dim[1:1 + dim[0]])
    data = np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder(end), offset=offset,
                         count=int(np.prod(shape))).reshape(shape, order="F")
    data = data.astype(dtype, copy=False)
    if slope not in (0.0, 1.0) or inter != 0.0:
        data = data.astype(np.float32) * (slope if slope else 1.0) + inter
    affine = np.eye(4)
    rows = struct.unpack(end + "12f", raw[280:328])
    if struct.unpack(end + "h", raw[254:256])[0] > 0:  # sform_code
        affine[:3, :] = np.array(rows).reshape(3, 4)
    else:
        affine[0, 0], affine[1, 1], affine[2, 2] = pix[1:4]
    return data, np.array(pix[1:4], dtype=np.float32), affine


def read_nifti(path):
    """Return (array, voxel_size_mm[3], affine[4x4])."""
    path = Path(path)
    if nib is not None:
        img = nib.load(str(path))
        data = np.asanyarray(img.dataobj)
        return data, np.array(img.header.get_zooms()[:3], dtype=np.float32), img.affine
    return _manual_read(path)


def write_nifti(path, array, affine=None, voxel_size=(1.0, 1.0, 1.0)):
    """Write a 3-D array as NIfTI-1 (.nii or .nii.gz)."""
    path = Path(path)
    array = np.asarray(array)
    if affine is None:
        affine = np.diag([*voxel_size, 1.0])
    if nib is not None:
        nib.save(nib.Nifti1Image(array, affine), str(path))
        return
    dt = np.dtype(array.dtype)
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, *array.shape, 1, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, _DT_CODE[dt])
    struct.pack_into("<h", hdr, 72, dt.itemsize * 8)
    zooms = [float(np.linalg.norm(affine[:3, i])) for i in range(3)]
    struct.pack_into("<8f", hdr, 76, 1.0, *zooms, 1, 1, 1, 1)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<f", hdr, 112, 1.0)
    struct.pack_into("<h", hdr, 254, 1)  # sform_code
    struct.pack_into("<12f", hdr, 280, *np.asarray(affine)[:3, :].ravel())
    hdr[344:348] = b"n+1\x00"
    payload = bytes(hdr) + np.asfortranarray(array).tobytes(order="F")
    if str(path).endswith(".gz"):
        with gzip.open(path, "wb") as f:
            f.write(payload)
    else:
        path.write_bytes(payload)


MODALITIES = ("flair", "t1", "t1ce", "t2")


def find_file(case_dir: Path, case_id: str, tag: str) -> Path:
    for ext in (".nii", ".nii.gz"):
        p = case_dir / f"{case_id}_{tag}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{case_id}_{tag}.nii[.gz] not found in {case_dir}")


def load_case(case_dir, with_seg=True):
    """Load one BraTS case folder.

    Returns dict(image=(4,H,W,D) float32, seg=(H,W,D) uint8 | None, voxel, affine, id).
    """
    case_dir = Path(case_dir)
    cid = case_dir.name
    chans, voxel, affine = [], None, None
    for m in MODALITIES:
        a, voxel, affine = read_nifti(find_file(case_dir, cid, m))
        chans.append(a.astype(np.float32))
    seg = None
    if with_seg:
        try:
            seg = read_nifti(find_file(case_dir, cid, "seg"))[0].astype(np.uint8)
        except FileNotFoundError:
            seg = None
    return {"image": np.stack(chans), "seg": seg, "voxel": voxel, "affine": affine, "id": cid}


def list_cases(root):
    """Case folders (BraTS20_Training_XXX / BraTS20_Validation_XXX) under root, sorted."""
    root = Path(root)
    cases = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("BraTS")]
    return sorted(cases, key=lambda p: p.name)
