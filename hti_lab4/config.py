"""Central configuration: label spaces, dataset paths, submission identity.

Every tunable value used by either approach lives here so that the generated
report can quote the exact settings that produced the numbers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List

# --------------------------------------------------------------------------
# Submission identity
# --------------------------------------------------------------------------
AUTHOR_NAME = "Vaibhav Dabas"
AUTHOR_UID = "U20230099"
ASSIGNMENT_TITLE = "HTI Lab Assignment 4"
ASSIGNMENT_SUBTITLE = (
    "FACS (Action-Unit) vs. Deep-Learning Emotion Recognition on the CK+ Dataset"
)

# --------------------------------------------------------------------------
# Emotion label space
# --------------------------------------------------------------------------
# The seven states required by the assignment. Contempt is deliberately absent.
EMOTIONS: List[str] = [
    "anger",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]
EMOTION_TO_INDEX: Dict[str, int] = {e: i for i, e in enumerate(EMOTIONS)}
NUM_CLASSES = len(EMOTIONS)

# Canonical CK+ emotion coding (as published with the Cohn-Kanade+ release and
# preserved by the Kaggle CSV conversion `davilsena/ckdataset`).
#   0 neutral, 1 anger, 2 contempt, 3 disgust, 4 fear, 5 happy, 6 sadness, 7 surprise
CKPLUS_CODE_TO_EMOTION: Dict[int, str] = {
    0: "neutral",
    1: "anger",
    2: "contempt",
    3: "disgust",
    4: "fear",
    5: "happy",
    6: "sad",
    7: "surprise",
}

# Per-emotion image counts of the 920-image extended CK+ CSV. Used as a
# fingerprint to *verify* the code->emotion mapping at load time rather than
# trusting it blindly (see data.infer_ckplus_label_map).
CKPLUS_EXPECTED_COUNTS: Dict[str, int] = {
    "neutral": 593,
    "surprise": 83,
    "happy": 69,
    "disgust": 59,
    "anger": 45,
    "sad": 28,
    "fear": 25,
    "contempt": 18,
}

# FER-2013 ships as one directory per class; these are the on-disk folder names.
FER2013_FOLDER_TO_EMOTION: Dict[str, str] = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "surprise": "surprise",
}

EXCLUDED_EMOTIONS = ("contempt",)


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
@dataclass
class Paths:
    """Filesystem layout. Defaults match Kaggle's `/kaggle/input` mounts."""

    ckplus_csv: str = "/kaggle/input/ckdataset/ckextended.csv"
    fer2013_root: str = "/kaggle/input/fer2013"
    output_dir: str = "/kaggle/working/outputs"

    def artefact(self, name: str) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        return os.path.join(self.output_dir, name)


# --------------------------------------------------------------------------
# Deep-learning hyperparameters
# --------------------------------------------------------------------------
@dataclass
class DLConfig:
    """Hyperparameters for the FER-2013 emotion CNN.

    Reported verbatim in the PDF so the run is reproducible.
    """

    arch: str = "minivgg"           # "minivgg" (from scratch) | "resnet18" (transfer)
    image_size: int = 48            # native FER-2013 / CK+ CSV resolution
    in_channels: int = 1            # grayscale
    batch_size: int = 64
    epochs: int = 40
    optimizer: str = "Adam"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_scheduler: str = "ReduceLROnPlateau(factor=0.5, patience=3)"
    lr_factor: float = 0.5
    lr_patience: int = 3
    label_smoothing: float = 0.05
    dropout: float = 0.5
    class_weighting: bool = True    # FER-2013 'disgust' has only 436 train images
    early_stopping_patience: int = 8
    seed: int = 42

    # Augmentation (train split only)
    aug_hflip_p: float = 0.5
    aug_rotation_deg: float = 10.0
    aug_translate: float = 0.10
    aug_scale: tuple = (0.90, 1.10)

    # Normalisation (FER-2013 grayscale statistics)
    norm_mean: float = 0.5077
    norm_std: float = 0.2550

    def as_rows(self) -> List[List[str]]:
        """Flatten to (name, value) rows for the PDF hyperparameter table."""
        return [[k, str(v)] for k, v in asdict(self).items()]


# --------------------------------------------------------------------------
# Run-level configuration
# --------------------------------------------------------------------------
@dataclass
class RunConfig:
    paths: Paths = field(default_factory=Paths)
    dl: DLConfig = field(default_factory=DLConfig)
    seed: int = 42
    # Cap FACS batch size when memory is tight; None = all images.
    facs_max_images: int | None = None
