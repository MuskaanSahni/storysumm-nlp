"""Dataset loading for CK+ (test) and FER-2013 (deep-learning training).

`torch` is imported lazily so that the FACS branch, the rule engine and the
report generator all work in a plain NumPy environment.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import (
    CKPLUS_CODE_TO_EMOTION,
    CKPLUS_EXPECTED_COUNTS,
    EMOTIONS,
    EMOTION_TO_INDEX,
    EXCLUDED_EMOTIONS,
    FER2013_FOLDER_TO_EMOTION,
)


@dataclass
class ImageDataset:
    """A tiny in-memory image dataset.

    Attributes:
        images: uint8 array [n, h, w], grayscale.
        labels: int array [n] indexing `config.EMOTIONS`.
        names:  emotion name per row (convenience mirror of `labels`).
    """

    images: np.ndarray
    labels: np.ndarray
    names: List[str]

    def __len__(self) -> int:
        return len(self.labels)

    def class_counts(self) -> Dict[str, int]:
        c = Counter(self.names)
        return {e: c.get(e, 0) for e in EMOTIONS}

    def summary_rows(self) -> List[List[str]]:
        counts = self.class_counts()
        total = max(len(self), 1)
        rows = [
            [e.capitalize(), str(counts[e]), f"{100.0 * counts[e] / total:.1f}%"]
            for e in EMOTIONS
        ]
        rows.append(["Total", str(len(self)), "100.0%"])
        return rows


# --------------------------------------------------------------------------
# CK+
# --------------------------------------------------------------------------
def infer_ckplus_label_map(codes: np.ndarray) -> Tuple[Dict[int, str], bool, str]:
    """Verify (and if necessary repair) the CK+ integer code -> emotion map.

    The Kaggle CSV conversion ships no label legend, and different mirrors of
    CK+ have used different orderings. Rather than trusting a constant, we
    exploit the fact that the 920-image release has a highly distinctive class
    histogram (593/83/69/59/45/28/25/18). Matching observed counts to that
    fingerprint by rank recovers the mapping unambiguously.

    Returns:
        (code -> emotion map, whether it matched the documented default,
         human-readable note for the report).
    """
    observed = Counter(int(c) for c in codes)
    expected_sorted = sorted(
        CKPLUS_EXPECTED_COUNTS.items(), key=lambda kv: -kv[1]
    )
    observed_sorted = sorted(observed.items(), key=lambda kv: -kv[1])

    default_ok = all(
        CKPLUS_CODE_TO_EMOTION.get(code) is not None
        and observed[code] == CKPLUS_EXPECTED_COUNTS[CKPLUS_CODE_TO_EMOTION[code]]
        for code in observed
    )
    if default_ok:
        return dict(CKPLUS_CODE_TO_EMOTION), True, (
            "Documented CK+ coding verified against the published per-class "
            "image counts; no remapping needed."
        )

    if len(observed_sorted) != len(expected_sorted):
        return dict(CKPLUS_CODE_TO_EMOTION), False, (
            f"Found {len(observed_sorted)} label codes but expected "
            f"{len(expected_sorted)}; fell back to the documented CK+ coding. "
            "Verify the class histogram printed above before trusting results."
        )

    inferred = {
        code: emotion
        for (code, _), (emotion, _) in zip(observed_sorted, expected_sorted)
    }
    return inferred, False, (
        "Observed class histogram did not match the documented CK+ coding; the "
        "code->emotion map was recovered by matching class frequencies to the "
        "published CK+ counts: "
        + ", ".join(f"{c}->{e}" for c, e in sorted(inferred.items()))
    )


def load_ckplus(csv_path: str, drop_excluded: bool = True) -> Tuple[ImageDataset, str]:
    """Load the CK+ pixel CSV (`ckextended.csv`) and drop Contempt.

    The CSV has columns `emotion,pixels,Usage`; `pixels` is a space-separated
    string of 48*48 grayscale intensities, exactly as in FER-2013.

    Returns:
        (dataset restricted to the seven assignment emotions, provenance note).
    """
    import pandas as pd

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"CK+ CSV not found at {csv_path}. On Kaggle, add the dataset "
            "'davilsena/ckdataset' to the notebook and point "
            "Paths.ckplus_csv at the mounted ckextended.csv."
        )

    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}
    emotion_col = cols.get("emotion")
    pixel_col = cols.get("pixels")
    if emotion_col is None or pixel_col is None:
        raise ValueError(f"Unexpected CK+ columns: {list(df.columns)}")

    codes = df[emotion_col].to_numpy()
    code_map, matched, note = infer_ckplus_label_map(codes)
    note = f"Loaded {len(df)} rows from {os.path.basename(csv_path)}. " + note

    names_all = [code_map.get(int(c), "unknown") for c in codes]
    keep = np.array(
        [
            (n in EMOTION_TO_INDEX) and not (drop_excluded and n in EXCLUDED_EMOTIONS)
            for n in names_all
        ]
    )

    dropped = int((~keep).sum())
    note += (
        f" Excluded {dropped} image(s) "
        f"({', '.join(EXCLUDED_EMOTIONS)} / unmapped); "
        f"{int(keep.sum())} images retained as the test set."
    )

    pixel_strings = df[pixel_col].to_numpy()[keep]
    images = np.stack(
        [
            np.asarray(p.split(), dtype=np.uint8).reshape(48, 48)
            if isinstance(p, str)
            else np.asarray(p, dtype=np.uint8).reshape(48, 48)
            for p in pixel_strings
        ]
    )
    names = [n for n, k in zip(names_all, keep) if k]
    labels = np.array([EMOTION_TO_INDEX[n] for n in names], dtype=np.int64)

    return ImageDataset(images=images, labels=labels, names=names), note


# --------------------------------------------------------------------------
# FER-2013
# --------------------------------------------------------------------------
def find_fer2013_splits(root: str) -> Dict[str, str]:
    """Locate FER-2013's train/test directories under an arbitrary mount point.

    Kaggle mirrors nest the class folders at different depths, so we search for
    a directory that directly contains the emotion folder names.
    """
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"FER-2013 root not found at {root}. On Kaggle, add the dataset "
            "'msambare/fer2013' to the notebook."
        )

    wanted = set(FER2013_FOLDER_TO_EMOTION)
    found: Dict[str, str] = {}
    for dirpath, dirnames, _ in os.walk(root):
        if wanted.issubset({d.lower() for d in dirnames}):
            split = os.path.basename(dirpath).lower()
            if split in ("train", "training"):
                found["train"] = dirpath
            elif split in ("test", "validation", "val", "public_test"):
                found["test"] = dirpath
            else:
                found.setdefault(split, dirpath)

    if "train" not in found:
        raise FileNotFoundError(
            f"No FER-2013 train split with class folders found under {root}; "
            f"discovered: {found}"
        )
    return found


def fer2013_class_index() -> List[str]:
    """torchvision.ImageFolder sorts class folders alphabetically.

    This returns our canonical emotion name for each ImageFolder index, so the
    network's output units line up with `config.EMOTIONS` after remapping.
    """
    folders = sorted(FER2013_FOLDER_TO_EMOTION)
    return [FER2013_FOLDER_TO_EMOTION[f] for f in folders]


def fer2013_index_remap() -> np.ndarray:
    """Map ImageFolder class index -> index into `config.EMOTIONS`."""
    return np.array(
        [EMOTION_TO_INDEX[e] for e in fer2013_class_index()], dtype=np.int64
    )
