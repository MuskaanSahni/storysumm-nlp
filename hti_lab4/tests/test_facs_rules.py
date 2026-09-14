"""Unit tests for the FACS rule engine. Run offline, no datasets required."""

from __future__ import annotations

import unittest

import numpy as np

from hti_lab4.facs_rules import (
    AU_PROTOTYPES,
    FACSRuleConfig,
    classify,
    classify_batch,
    mapping_rows,
    required_aus,
    score_prototypes,
)
from hti_lab4.config import EMOTIONS


def saturated(emotion: str, value: float = 0.9) -> dict:
    """An AU vector that fires exactly the prototype AUs of `emotion`."""
    return {au: value for au in AU_PROTOTYPES[emotion]}


class TestPrototypes(unittest.TestCase):
    def test_every_prototype_recovers_its_own_emotion(self):
        for emotion in AU_PROTOTYPES:
            pred, _ = classify(saturated(emotion))
            self.assertEqual(pred, emotion, f"{emotion} misclassified as {pred}")

    def test_no_activation_is_neutral(self):
        self.assertEqual(classify({})[0], "neutral")
        self.assertEqual(classify({au: 0.0 for au in required_aus()})[0], "neutral")

    def test_subthreshold_activation_is_neutral(self):
        # Every AU present but all below the neutral gate.
        weak = {au: 0.2 for au in required_aus()}
        self.assertEqual(classify(weak)[0], "neutral")

    def test_surprise_uses_the_5B_context_threshold(self):
        cfg = FACSRuleConfig()
        self.assertLess(cfg.threshold_for(5, "surprise"), cfg.threshold_for(5, "anger"))
        # AU05 at 0.35: enough for Surprise's B-level, not for Anger's.
        aus = {1: 0.9, 2: 0.9, 5: 0.35, 26: 0.9}
        self.assertEqual(classify(aus)[0], "surprise")

    def test_fear_beats_surprise_when_its_extra_aus_fire(self):
        # Surprise's AU set is a subset of Fear's, so the separating AUs must win.
        fear = {1: 0.9, 2: 0.9, 4: 0.9, 5: 0.9, 7: 0.9, 20: 0.9, 26: 0.9}
        scores = score_prototypes(fear)
        self.assertGreater(scores["fear"], scores["surprise"])
        self.assertEqual(classify(fear)[0], "fear")

    def test_specificity_breaks_the_nesting_tie_by_a_real_margin(self):
        # Regression test: before the specificity term both scored exactly 1.0
        # and the winner was decided by list order.
        fear = {1: 0.9, 2: 0.9, 4: 0.9, 5: 0.9, 7: 0.9, 20: 0.9, 26: 0.9}
        scores = score_prototypes(fear)
        self.assertGreater(scores["fear"] - scores["surprise"], 0.05)

    def test_specificity_penalises_unexplained_activations(self):
        from hti_lab4.facs_rules import _specificity

        self.assertEqual(_specificity("surprise", [1, 2, 5, 26]), 1.0)
        self.assertAlmostEqual(_specificity("surprise", [1, 2, 5, 26, 4, 7, 20]), 4 / 7)
        self.assertEqual(_specificity("happy", []), 1.0)

    def test_disabling_specificity_restores_the_tie(self):
        cfg = FACSRuleConfig(specificity_weight=0.0)
        fear = {1: 0.9, 2: 0.9, 4: 0.9, 5: 0.9, 7: 0.9, 20: 0.9, 26: 0.9}
        scores = score_prototypes(fear, cfg)
        self.assertAlmostEqual(scores["fear"], scores["surprise"])

    def test_scores_are_bounded(self):
        for emotion in AU_PROTOTYPES:
            for s in score_prototypes(saturated(emotion, 1.0)).values():
                self.assertGreaterEqual(s, 0.0)
                self.assertLessEqual(s, 1.0 + 1e-9)

    def test_classification_is_deterministic(self):
        aus = saturated("happy")
        first = classify(aus)[0]
        for _ in range(20):
            self.assertEqual(classify(aus)[0], first)


class TestStrictMode(unittest.TestCase):
    def test_strict_needs_every_au(self):
        cfg = FACSRuleConfig(strict=True)
        self.assertEqual(classify(saturated("disgust"), cfg)[0], "disgust")
        partial = saturated("disgust")
        partial.pop(17)  # drop one required AU
        self.assertEqual(classify(partial, cfg)[0], "neutral")

    def test_graded_mode_tolerates_one_missing_au(self):
        partial = saturated("disgust")
        partial.pop(17)
        self.assertEqual(classify(partial)[0], "disgust")


class TestThresholds(unittest.TestCase):
    def test_threshold_rows_cover_every_prototype_au(self):
        rows = FACSRuleConfig().threshold_rows()
        listed = {r[0] for r in rows}
        self.assertEqual(listed, {f"AU{au:02d}" for au in required_aus()})
        for _, value, _ in rows:
            self.assertTrue(0.0 < float(value) <= 1.0)

    def test_raising_thresholds_pushes_predictions_to_neutral(self):
        strictish = FACSRuleConfig(default_threshold=0.99, threshold_overrides={},
                                   context_thresholds={}, neutral_max_au=0.99)
        self.assertEqual(classify(saturated("happy", 0.8), strictish)[0], "neutral")


class TestBatch(unittest.TestCase):
    def test_batch_shapes_and_agreement_with_single(self):
        table = [saturated(e) for e in AU_PROTOTYPES] + [{}]
        preds, matrix = classify_batch(table)
        self.assertEqual(len(preds), len(table))
        self.assertEqual(matrix.shape, (len(table), len(EMOTIONS)))
        self.assertTrue(np.all(np.isfinite(matrix)))
        for row, pred in zip(table, preds):
            self.assertEqual(classify(row)[0], pred)

    def test_mapping_table_has_all_seven_emotions(self):
        rows = mapping_rows()
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[-1][0], "Neutral")


if __name__ == "__main__":
    unittest.main(verbosity=2)
