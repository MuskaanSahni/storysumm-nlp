"""FACS (Action-Unit) approach to emotion recognition.

Pipeline
--------
image -> MediaPipe Face Landmarker (478 landmarks + 52 blendshape scores)
      -> AU intensity proxies in [0, 1]
      -> per-AU activation test against a fixed threshold
      -> prototype matching against the FACS emotion/AU table
      -> predicted emotion

No training data is used anywhere in this path: the AU -> emotion table is
taken from the literature and the thresholds are set a priori.

AU -> emotion table
-------------------
Wikipedia, "Facial Action Coding System", `Codes for emotion` section (the
table reproduced in the assignment brief), which itself follows the EMFACS /
Friesen & Ekman prototype descriptions:

    happiness  6 + 12
    sadness    1 + 4 + 15
    surprise   1 + 2 + 5B + 26
    fear       1 + 2 + 4 + 5 + 7 + 20 + 26
    anger      4 + 5 + 7 + 23
    disgust    9 + 15 + 17
    neutral    none

AU intensity proxies
--------------------
MediaPipe's blendshape head regresses 52 ARKit-style expression coefficients,
each in [0, 1] and each trained to sit near 0 on a resting face.  They are not
FACS intensities, but every AU required by the table above has a direct
blendshape counterpart, so each AU is read off as the mean of its (bilateral)
blendshape channels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --------------------------------------------------------------------------
# Configuration -- every number here is quoted in the report.
# --------------------------------------------------------------------------

#: AU -> MediaPipe blendshape channels.  Bilateral AUs average left and right.
AU_TO_BLENDSHAPES: dict[int, tuple[str, ...]] = {
    1: ("browInnerUp",),                              # inner brow raiser
    2: ("browOuterUpLeft", "browOuterUpRight"),       # outer brow raiser
    4: ("browDownLeft", "browDownRight"),             # brow lowerer
    5: ("eyeWideLeft", "eyeWideRight"),               # upper lid raiser
    6: ("cheekSquintLeft", "cheekSquintRight"),       # cheek raiser
    7: ("eyeSquintLeft", "eyeSquintRight"),           # lid tightener
    9: ("noseSneerLeft", "noseSneerRight"),           # nose wrinkler
    12: ("mouthSmileLeft", "mouthSmileRight"),        # lip corner puller
    15: ("mouthFrownLeft", "mouthFrownRight"),        # lip corner depressor
    17: ("mouthShrugLower",),                         # chin raiser
    20: ("mouthStretchLeft", "mouthStretchRight"),    # lip stretcher
    23: ("mouthPressLeft", "mouthPressRight"),        # lip tightener
    26: ("jawOpen",),                                 # jaw drop
}

AU_NAMES: dict[int, str] = {
    1: "Inner Brow Raiser", 2: "Outer Brow Raiser", 4: "Brow Lowerer",
    5: "Upper Lid Raiser", 6: "Cheek Raiser", 7: "Lid Tightener",
    9: "Nose Wrinkler", 12: "Lip Corner Puller", 15: "Lip Corner Depressor",
    17: "Chin Raiser", 20: "Lip Stretcher", 23: "Lip Tightener", 26: "Jaw Drop",
}

#: FACS emotion prototypes (see module docstring for the citation).
EMOTION_PROTOTYPES: dict[str, tuple[int, ...]] = {
    "happiness": (6, 12),
    "sadness": (1, 4, 15),
    "surprise": (1, 2, 5, 26),
    "fear": (1, 2, 4, 5, 7, 20, 26),
    "anger": (4, 5, 7, 23),
    "disgust": (9, 15, 17),
    # "neutral" is the explicit fallback -- no prototype AUs.
}

#: Global AU activation threshold.  Blendshape coefficients are trained to be
#: ~0 at rest and ~1 at full activation, so 0.30 is the "clearly moving, not
#: tracker noise" operating point.
TAU_AU = 0.30

#: The Wikipedia table asks for AU5 at intensity *B* (slight) in `surprise`
#: only.  FACS intensity letters A-E partition the activation range into five
#: bands, so a B-level requirement is a *lower* bar than a plain activation:
#: band B is the second fifth of the range, i.e. >= 0.20.
TAU_AU5B = 0.20
PER_EMOTION_AU_THRESHOLD: dict[tuple[str, int], float] = {("surprise", 5): TAU_AU5B}

#: Neutral gate 1: if no AU at all clears this, the face is resting.
TAU_NEUTRAL = 0.20

#: Neutral gate 2: minimum prototype-match score for a non-neutral call.
S_MIN = 0.50

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


# --------------------------------------------------------------------------
# AU extraction
# --------------------------------------------------------------------------

@dataclass
class AUReading:
    """Per-image AU intensities, plus whether a face was found at all."""
    intensities: dict[int, float] = field(default_factory=dict)
    face_found: bool = True

    def activated(self, au: int, threshold: float) -> bool:
        return self.intensities.get(au, 0.0) >= threshold


class AUExtractor:
    """Wraps MediaPipe Face Landmarker and exposes AU intensity proxies."""

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"{model_path} not found -- download it from {MODEL_URL}"
            )
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                # CK+ frames are stills, so no temporal smoothing is wanted.
                running_mode=vision.RunningMode.IMAGE,
                min_face_detection_confidence=0.3,
                min_face_presence_confidence=0.3,
            )
        )

    def read(self, image_path: str) -> AUReading:
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return AUReading(face_found=False)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        )
        if not result.face_blendshapes:
            return AUReading(face_found=False)

        scores = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
        missing = [
            ch for chans in AU_TO_BLENDSHAPES.values() for ch in chans
            if ch not in scores
        ]
        if missing:
            raise KeyError(f"blendshape channels absent from model output: {missing}")

        intensities = {
            au: float(np.mean([scores[ch] for ch in chans]))
            for au, chans in AU_TO_BLENDSHAPES.items()
        }
        return AUReading(intensities=intensities, face_found=True)


# --------------------------------------------------------------------------
# AU -> emotion decision rule
# --------------------------------------------------------------------------

def _au_threshold(emotion: str, au: int, tau_au: float) -> float:
    return PER_EMOTION_AU_THRESHOLD.get((emotion, au), tau_au)


def prototype_scores(
    reading: AUReading, tau_au: float = TAU_AU
) -> dict[str, float]:
    """Graded prototype-match score in [0, 1] for each non-neutral emotion.

    A hard "all prototype AUs must fire" rule is unusable for the longer
    prototypes (`fear` needs seven simultaneous AUs), so each emotion is scored
    by how much of its prototype is present:

        score(e) = mean over a in P(e) of  min(1, I(a) / tau(e, a))

    which credits both coverage (how many of the prototype AUs fired) and
    intensity (how hard each one fired), and equals 1.0 only when every AU in
    the prototype is at or above its threshold.
    """
    scores: dict[str, float] = {}
    for emotion, aus in EMOTION_PROTOTYPES.items():
        ratios = [
            min(1.0, reading.intensities.get(au, 0.0) / _au_threshold(emotion, au, tau_au))
            for au in aus
        ]
        scores[emotion] = float(np.mean(ratios))
    return scores


def classify(
    reading: AUReading,
    tau_au: float = TAU_AU,
    tau_neutral: float = TAU_NEUTRAL,
    s_min: float = S_MIN,
) -> str:
    """Map one AU reading to one of the seven emotional states."""
    # No face -> no AU evidence -> the only defensible call is `neutral`.
    if not reading.face_found or not reading.intensities:
        return "neutral"

    # Neutral gate 1: nothing on the face is moving.
    if max(reading.intensities.values()) < tau_neutral:
        return "neutral"

    scores = prototype_scores(reading, tau_au=tau_au)
    best = max(scores, key=lambda e: scores[e])

    # Neutral gate 2: some AUs fired, but no prototype is matched well enough.
    if scores[best] < s_min:
        return "neutral"
    return best


# --------------------------------------------------------------------------
# Decision rule B: obligatory emotion-specific AU
# --------------------------------------------------------------------------
#
# Rule A above needs an arbitrary evidence gate (`S_MIN`), and because the
# prototypes have very different lengths (`happiness` has 2 AUs, `fear` has 7)
# that single gate is not equally strict for every emotion.  Rule B replaces it
# with a requirement taken straight out of the FACS table: an emotion may only
# be predicted if the AU(s) that are *specific* to it are actually activated.
#
# "Specific" is derived from the table itself, with no reference to the test
# data: for each emotion, the obligatory AUs are those members of its prototype
# that occur in the fewest prototypes overall.  For the table in this report
# that yields
#
#     happiness -> {6, 12}    sadness  -> {15}     surprise -> {2, 26}
#     fear      -> {20}       anger    -> {23}     disgust  -> {9, 17}
#
# and AUs the tracker cannot observe at all (see `unobservable_aus`) are then
# removed, so `happiness -> {12}` and `disgust -> {17}` in practice.


def derive_core_aus(
    prototypes: dict[str, tuple[int, ...]] | None = None,
    excluded_aus: frozenset[int] = frozenset(),
) -> dict[str, tuple[int, ...]]:
    """Obligatory AUs per emotion: the rarest AUs of each prototype."""
    prototypes = prototypes or EMOTION_PROTOTYPES
    occurrences: dict[int, int] = {}
    for aus in prototypes.values():
        for au in aus:
            occurrences[au] = occurrences.get(au, 0) + 1

    core: dict[str, tuple[int, ...]] = {}
    for emotion, aus in prototypes.items():
        usable = [au for au in aus if au not in excluded_aus]
        if not usable:
            core[emotion] = ()
            continue
        rarest = min(occurrences[au] for au in usable)
        core[emotion] = tuple(au for au in usable if occurrences[au] == rarest)
    return core


def unobservable_aus(
    au_matrix: np.ndarray, aus: list[int], eps: float = 1e-4
) -> frozenset[int]:
    """AUs whose proxy channel never moves on the whole test set.

    Measured, not assumed: an AU is flagged when its maximum intensity over
    every image stays below `eps`, i.e. the tracker provides no signal for it.
    """
    maxima = au_matrix.max(axis=0)
    return frozenset(au for au, m in zip(aus, maxima) if m < eps)


def classify_core_gated(
    reading: AUReading,
    core_aus: dict[str, tuple[int, ...]],
    tau_au: float = TAU_AU,
    tau_neutral: float = TAU_NEUTRAL,
) -> str:
    """Rule B: argmax prototype score over emotions whose core AUs all fired."""
    if not reading.face_found or not reading.intensities:
        return "neutral"
    if max(reading.intensities.values()) < tau_neutral:
        return "neutral"

    scores = prototype_scores(reading, tau_au=tau_au)
    candidates = [
        e for e, aus in core_aus.items()
        if aus and all(reading.activated(au, _au_threshold(e, au, tau_au)) for au in aus)
    ]
    if not candidates:
        return "neutral"
    return max(candidates, key=lambda e: scores[e])
