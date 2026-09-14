"""CK+ test-set loader.

The CK+ distribution used here is the peak-frame image set (920 PNG images,
640x490, 8-bit) laid out one directory per emotion label.  The per-class counts
match the CSV redistribution of CK+ on Kaggle (davilsena/ckdataset) exactly:

    anger 45 | contempt 18 | disgust 59 | fear 25
    happiness 69 | neutral 593 | sadness 28 | surprise 83   ->  920

Per the assignment brief the "contempt" class is dropped, leaving 902 images
over the seven target states.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Canonical label order used everywhere (metrics, confusion matrices, plots).
EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]

# Directory name -> canonical label.  "contempt" is deliberately absent.
DIR_TO_LABEL = {
    "anger": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happiness": "happiness",
    "neutral": "neutral",
    "sadness": "sadness",
    "surprise": "surprise",
}

DROPPED_CLASSES = ["contempt"]


@dataclass(frozen=True)
class Sample:
    path: str
    label: str
    subject: str  # e.g. "S132" -- CK+ encodes the subject in the file name


def load_ckplus(root: str) -> list[Sample]:
    """Return every retained CK+ image as a Sample, sorted for reproducibility."""
    samples: list[Sample] = []
    for dirname in sorted(os.listdir(root)):
        subdir = os.path.join(root, dirname)
        if not os.path.isdir(subdir):
            continue
        if dirname in DROPPED_CLASSES:
            continue
        label = DIR_TO_LABEL.get(dirname)
        if label is None:
            continue
        for fname in sorted(os.listdir(subdir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            samples.append(
                Sample(
                    path=os.path.join(subdir, fname),
                    label=label,
                    subject=fname.split("_")[0],
                )
            )
    return samples


def class_counts(samples: list[Sample]) -> dict[str, int]:
    counts = {e: 0 for e in EMOTIONS}
    for s in samples:
        counts[s.label] += 1
    return counts


if __name__ == "__main__":
    import sys

    data = load_ckplus(sys.argv[1] if len(sys.argv) > 1 else "data/CK+")
    print(f"{len(data)} images retained")
    for k, v in class_counts(data).items():
        print(f"  {k:<10} {v}")
    print(f"{len({s.subject for s in data})} distinct subjects")
