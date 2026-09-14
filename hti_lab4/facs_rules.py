"""FACS Action-Unit -> emotion rule engine.

Prototype AU combinations follow the EMFACS / Ekman-Friesen table reproduced on
the Wikipedia "Facial Action Coding System" page, which the assignment cites:

    Happiness  6 + 12
    Sadness    1 + 4 + 15
    Surprise   1 + 2 + 5B + 26
    Fear       1 + 2 + 4 + 5 + 7 + 20 + 26
    Anger      4 + 5 + 7 + 23
    Disgust    9 + 15 + 17
    Neutral    (no AU active)

Two design decisions are worth stating explicitly, because both change the
numbers materially and both are choices the assignment leaves to us:

1.  *Intensity suffixes.*  "5B" denotes AU05 at B-level (slight) on the FACS
    A-E intensity scale, not a distinct AU.  AU detectors of the kind used here
    emit one activation score per AU, not a letter grade, so AU05 inside the
    Surprise prototype is given a **lower** threshold than AU05 elsewhere -
    "at least slightly raised" rather than "clearly raised".

2.  *Strict conjunction is unusable.*  Requiring all seven Fear AUs to fire
    simultaneously yields near-zero recall on real detector output: a single
    missed AU kills the whole prototype, and the prototypes are nested
    (Fear's AU set is a superset of Surprise's).  We therefore score each
    prototype with a graded partial-match and take the arg-max, which is the
    standard way rule-based FACS classifiers are made to work in practice.
    `strict=True` is still available and is reported as an ablation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .config import EMOTIONS

# --------------------------------------------------------------------------
# Prototypes
# --------------------------------------------------------------------------
# AU numbers per emotion. Neutral is handled separately (absence of evidence).
AU_PROTOTYPES: Dict[str, Tuple[int, ...]] = {
    "happy": (6, 12),
    "sad": (1, 4, 15),
    "surprise": (1, 2, 5, 26),
    "fear": (1, 2, 4, 5, 7, 20, 26),
    "anger": (4, 5, 7, 23),
    "disgust": (9, 15, 17),
}

# Human-readable prototype strings for the report (keeps the 5B notation).
AU_PROTOTYPE_LABELS: Dict[str, str] = {
    "happy": "6 + 12",
    "sad": "1 + 4 + 15",
    "surprise": "1 + 2 + 5B + 26",
    "fear": "1 + 2 + 4 + 5 + 7 + 20 + 26",
    "anger": "4 + 5 + 7 + 23",
    "disgust": "9 + 15 + 17",
    "neutral": "no AU above threshold",
}

# AUs that are *diagnostic* rather than merely present: hitting these counts for
# more than hitting a widely-shared AU such as AU01 or AU04, which appear in
# four and three prototypes respectively. Weights are relative within a
# prototype and are normalised away, so only the ratios matter.
AU_WEIGHTS: Dict[Tuple[str, int], float] = {
    ("happy", 12): 2.0,     # lip-corner pull is the signature of a smile
    ("happy", 6): 1.5,      # cheek raise separates felt from posed smiles
    ("disgust", 9): 2.0,    # nose wrinkle is near-unique to disgust
    ("surprise", 26): 1.5,  # jaw drop
    ("surprise", 2): 1.5,   # outer brow raise (absent in sadness/anger)
    ("anger", 23): 2.0,     # lip tightener is anger's most specific AU
    ("fear", 20): 2.0,      # lip stretch separates fear from surprise
    ("sad", 15): 2.0,       # lip-corner depressor
    ("sad", 4): 1.2,
}

# --------------------------------------------------------------------------
# Thresholds
# --------------------------------------------------------------------------
# Detector activation scores are assumed to be in [0, 1] (py-feat's AU models
# emit a per-AU probability; OpenFace's *_r intensities are rescaled from the
# 0-5 FACS scale by facs_pipeline before reaching this module).
DEFAULT_AU_THRESHOLD = 0.50

# Per-AU overrides. Rationale for each deviation from 0.50 is given in the
# report; they encode how reliably each AU is detected, not how important it is.
AU_THRESHOLD_OVERRIDES: Dict[int, float] = {
    1: 0.45,   # inner brow raise - subtle, frequently under-scored
    2: 0.45,   # outer brow raise - same
    5: 0.40,   # upper-lid raise - weak signal at 48x48 resolution
    7: 0.55,   # lid tightener - fires spuriously on squinting/low-res faces
    20: 0.45,  # lip stretch - subtle
    23: 0.45,  # lip tightener - subtle
    26: 0.40,  # jaw drop - conservative detectors under-score open mouths
    43: 0.70,  # eye closure - blinks are not emotions; demand high confidence
}

# Context-sensitive threshold: AU05 at "B" (slight) level inside the Surprise
# prototype, per the 5B notation in the cited mapping.
CONTEXT_THRESHOLDS: Dict[Tuple[str, int], float] = {
    ("surprise", 5): 0.30,
}

# An image is called Neutral when no AU clears this bar, i.e. the face carries
# no action-unit evidence at all.
NEUTRAL_MAX_AU_THRESHOLD = 0.50

# ...or when the best prototype match is too weak to be trusted.
MIN_PROTOTYPE_SCORE = 0.45

# Blend between binary coverage (did the AU fire?) and graded evidence (how
# strongly?). 1.0 = pure hit-counting, 0.0 = pure intensity.
COVERAGE_WEIGHT = 0.6

# The prototypes are nested: Surprise (1+2+5B+26) is a strict subset of Fear
# (1+2+4+5+7+20+26), so a face that fully satisfies Fear *also* fully satisfies
# Surprise and the two tie at 1.0. Coverage alone is a recall term; we pair it
# with a precision term - what fraction of the AUs that actually fired belong to
# this prototype - so the prototype that explains the observed evidence best
# wins. Without this the Fear/Surprise decision is settled by list order, which
# is arbitrary. 0 disables the term, 1 weights precision as heavily as recall.
SPECIFICITY_WEIGHT = 0.3


@dataclass
class FACSRuleConfig:
    """All FACS decision parameters in one reportable object."""

    default_threshold: float = DEFAULT_AU_THRESHOLD
    threshold_overrides: Dict[int, float] = field(
        default_factory=lambda: dict(AU_THRESHOLD_OVERRIDES)
    )
    context_thresholds: Dict[Tuple[str, int], float] = field(
        default_factory=lambda: dict(CONTEXT_THRESHOLDS)
    )
    neutral_max_au: float = NEUTRAL_MAX_AU_THRESHOLD
    min_prototype_score: float = MIN_PROTOTYPE_SCORE
    coverage_weight: float = COVERAGE_WEIGHT
    specificity_weight: float = SPECIFICITY_WEIGHT
    strict: bool = False

    def threshold_for(self, au: int, emotion: str | None = None) -> float:
        """Activation threshold for `au`, optionally in the context of `emotion`."""
        if emotion is not None and (emotion, au) in self.context_thresholds:
            return self.context_thresholds[(emotion, au)]
        return self.threshold_overrides.get(au, self.default_threshold)

    def threshold_rows(self) -> List[List[str]]:
        """(AU, threshold, note) rows for the PDF threshold table."""
        aus = sorted({au for p in AU_PROTOTYPES.values() for au in p})
        rows = []
        for au in aus:
            thr = self.threshold_for(au)
            note = "default" if au not in self.threshold_overrides else "override"
            if ("surprise", au) in self.context_thresholds:
                note += f"; {self.context_thresholds[('surprise', au)]:.2f} in Surprise (5B)"
            rows.append([f"AU{au:02d}", f"{thr:.2f}", note])
        return rows


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def _weight(emotion: str, au: int) -> float:
    return AU_WEIGHTS.get((emotion, au), 1.0)


def active_aus(au_scores: Dict[int, float], cfg: FACSRuleConfig) -> List[int]:
    """AUs above their (context-free) activation threshold."""
    return [au for au, v in au_scores.items() if float(v) >= cfg.threshold_for(au)]


def _specificity(emotion: str, active: Sequence[int]) -> float:
    """Fraction of the firing AUs that this prototype actually accounts for.

    A precision term to the coverage term's recall. Returns 1.0 when nothing is
    firing, in which case the Neutral gate decides the outcome anyway.
    """
    if not active:
        return 1.0
    proto = set(AU_PROTOTYPES[emotion])
    return sum(1 for au in active if au in proto) / len(active)


def score_prototypes(
    au_scores: Dict[int, float],
    cfg: FACSRuleConfig | None = None,
) -> Dict[str, float]:
    """Score every emotion prototype against one image's AU activations.

    Args:
        au_scores: AU number -> activation in [0, 1]. Missing AUs count as 0.
        cfg: rule configuration; defaults to `FACSRuleConfig()`.

    Returns:
        emotion -> match score in [0, 1] (Neutral excluded; it is a fallback).
    """
    cfg = cfg or FACSRuleConfig()
    scores: Dict[str, float] = {}
    active = active_aus(au_scores, cfg)

    for emotion, aus in AU_PROTOTYPES.items():
        total_w = sum(_weight(emotion, au) for au in aus)
        coverage = 0.0
        evidence = 0.0
        all_fired = True

        for au in aus:
            thr = cfg.threshold_for(au, emotion)
            value = float(au_scores.get(au, 0.0))
            w = _weight(emotion, au)
            fired = value >= thr
            all_fired &= fired
            if fired:
                coverage += w
            # Graded term: how far towards (and past) the threshold we got,
            # saturating at 1 so one very confident AU cannot carry a prototype.
            evidence += w * min(value / thr, 1.0) if thr > 0 else 0.0

        if cfg.strict:
            scores[emotion] = 1.0 if all_fired else 0.0
            continue

        coverage /= total_w
        evidence /= total_w
        base = cfg.coverage_weight * coverage + (1.0 - cfg.coverage_weight) * evidence

        # Down-weight a prototype that leaves firing AUs unexplained.
        lam = cfg.specificity_weight
        scores[emotion] = base * ((1.0 - lam) + lam * _specificity(emotion, active))

    return scores


def classify(
    au_scores: Dict[int, float],
    cfg: FACSRuleConfig | None = None,
) -> Tuple[str, Dict[str, float]]:
    """Map one image's AU activations to one of the seven emotions.

    Decision order:
        1. No AU clears `neutral_max_au`               -> neutral
        2. Best prototype score < `min_prototype_score` -> neutral
        3. Otherwise                                    -> arg-max prototype
    Ties are broken by the fixed EMOTIONS ordering, so the result is
    deterministic.
    """
    cfg = cfg or FACSRuleConfig()
    scores = score_prototypes(au_scores, cfg)

    if not au_scores or max(au_scores.values(), default=0.0) < cfg.neutral_max_au:
        return "neutral", scores

    best_score = max(scores.values(), default=0.0)
    if best_score < cfg.min_prototype_score:
        return "neutral", scores

    best = [e for e, s in scores.items() if s == best_score]
    best.sort(key=EMOTIONS.index)
    return best[0], scores


def classify_batch(
    au_table: Sequence[Dict[int, float]],
    cfg: FACSRuleConfig | None = None,
) -> Tuple[List[str], np.ndarray]:
    """Vectorised-ish wrapper over `classify` for a whole dataset.

    Returns:
        (predicted emotion names, score matrix of shape [n_images, 7] whose
        columns follow `config.EMOTIONS`; the Neutral column holds the
        complement of the best prototype score so the matrix can be used for
        ranking/ROC analysis).
    """
    cfg = cfg or FACSRuleConfig()
    preds: List[str] = []
    matrix = np.zeros((len(au_table), len(EMOTIONS)), dtype=np.float32)

    for i, au_scores in enumerate(au_table):
        pred, scores = classify(au_scores, cfg)
        preds.append(pred)
        for emotion, s in scores.items():
            matrix[i, EMOTIONS.index(emotion)] = s
        best = max(scores.values(), default=0.0)
        matrix[i, EMOTIONS.index("neutral")] = max(0.0, 1.0 - best)

    return preds, matrix


def required_aus() -> List[int]:
    """Every AU the rule engine needs a detector to supply."""
    return sorted({au for aus in AU_PROTOTYPES.values() for au in aus})


def mapping_rows() -> List[List[str]]:
    """(emotion, AU prototype) rows for the PDF mapping table."""
    order = ["happy", "sad", "surprise", "fear", "anger", "disgust", "neutral"]
    return [[e.capitalize(), AU_PROTOTYPE_LABELS[e]] for e in order]
