"""End-to-end test on synthetic stand-ins for CK+ and FER-2013.

This never touches the real datasets. It exists to prove that the plumbing -
CSV parsing, label verification, the OpenFace AU reader, the rule engine,
CNN training and inference, metric computation, every figure, and the PDF
builder - runs to completion and produces a well-formed report. Run it before
a real Kaggle run to catch environment problems in ~1 minute instead of 40.

    python -m unittest hti_lab4.tests.test_pipeline_integration
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

import numpy as np

from hti_lab4.config import (
    CKPLUS_CODE_TO_EMOTION,
    CKPLUS_EXPECTED_COUNTS,
    DLConfig,
    EMOTIONS,
    FER2013_FOLDER_TO_EMOTION,
    Paths,
    RunConfig,
)
from hti_lab4.data import load_ckplus
from hti_lab4.facs_rules import AU_PROTOTYPES, required_aus

RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------
# Synthetic dataset builders
# --------------------------------------------------------------------------
def make_ckplus_csv(path: str, scale: int = 6) -> int:
    """A miniature ckextended.csv with the real class *proportions*."""
    inverse = {v: k for k, v in CKPLUS_CODE_TO_EMOTION.items()}
    rows = ["emotion,pixels,Usage"]
    n = 0
    for emotion, count in CKPLUS_EXPECTED_COUNTS.items():
        for _ in range(max(1, count // scale)):
            px = " ".join(str(v) for v in RNG.integers(0, 256, 48 * 48))
            rows.append(f"{inverse[emotion]},{px},Training")
            n += 1
    with open(path, "w") as fh:
        fh.write("\n".join(rows))
    return n


def make_openface_csv(path: str, truth: list[str], noise: float = 0.35) -> None:
    """OpenFace-format AU intensities that agree with `truth` most of the time.

    Intensities are written on OpenFace's native 0-5 scale so the reader's
    rescaling is exercised too.
    """
    aus = required_aus()
    header = ["frame", "success"] + [f" AU{a:02d}_r" for a in aus]
    lines = [",".join(header)]
    for i, emotion in enumerate(truth, start=1):
        values = {a: RNG.uniform(0.0, 0.8) for a in aus}
        if emotion != "neutral" and RNG.random() > noise:
            for a in AU_PROTOTYPES[emotion]:
                values[a] = RNG.uniform(3.6, 5.0)
        lines.append(
            ",".join([str(i), "1"] + [f"{values[a]:.3f}" for a in aus])
        )
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def make_fer_tree(root: str, per_class: int = 24) -> str:
    """A tiny FER-2013-shaped image folder tree."""
    from PIL import Image

    for split in ("train", "test"):
        for folder in FER2013_FOLDER_TO_EMOTION:
            d = os.path.join(root, split, folder)
            os.makedirs(d, exist_ok=True)
            bias = list(FER2013_FOLDER_TO_EMOTION).index(folder) * 12
            for i in range(per_class):
                arr = np.clip(
                    RNG.normal(90 + bias, 30, (48, 48)), 0, 255
                ).astype(np.uint8)
                Image.fromarray(arr, mode="L").save(os.path.join(d, f"{i:03d}.png"))
    return root


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
class TestCKPlusLoading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="hti4_ck_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_contempt_is_dropped_and_labels_are_sane(self):
        csv = os.path.join(self.tmp, "ckextended.csv")
        total = make_ckplus_csv(csv)
        ds, note = load_ckplus(csv)

        self.assertLess(len(ds), total, "Contempt should have been removed")
        self.assertNotIn("contempt", set(ds.names))
        self.assertTrue(set(ds.names).issubset(set(EMOTIONS)))
        self.assertEqual(ds.images.shape[1:], (48, 48))
        self.assertEqual(ds.images.dtype, np.uint8)
        self.assertEqual(len(ds.labels), len(ds.names))
        self.assertIn("Excluded", note)
        # Neutral must remain the majority class, as in the real CK+.
        counts = ds.class_counts()
        self.assertEqual(max(counts, key=counts.get), "neutral")

    def test_summary_rows_sum_to_the_dataset_size(self):
        csv = os.path.join(self.tmp, "ckextended.csv")
        make_ckplus_csv(csv)
        ds, _ = load_ckplus(csv)
        rows = ds.summary_rows()
        self.assertEqual(rows[-1][0], "Total")
        self.assertEqual(int(rows[-1][1]), len(ds))
        self.assertEqual(sum(int(r[1]) for r in rows[:-1]), len(ds))


class TestFullRun(unittest.TestCase):
    """Drives hti_lab4.run_all.run over synthetic data all the way to a PDF."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="hti4_run_")
        cls.csv = os.path.join(cls.tmp, "ckextended.csv")
        make_ckplus_csv(cls.csv)
        ds, _ = load_ckplus(cls.csv)
        cls.n_images = len(ds)
        cls.openface = os.path.join(cls.tmp, "openface.csv")
        make_openface_csv(cls.openface, ds.names)
        cls.fer = make_fer_tree(os.path.join(cls.tmp, "fer2013"))
        cls.out = os.path.join(cls.tmp, "outputs")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_run_produces_a_valid_pdf_and_results(self):
        from hti_lab4.run_all import run

        cfg = RunConfig(
            paths=Paths(ckplus_csv=self.csv, fer2013_root=self.fer, output_dir=self.out),
            # Two epochs on ~170 tiny images: enough to exercise the loop, fast.
            dl=DLConfig(epochs=2, batch_size=16, early_stopping_patience=2),
        )
        pdf = run(
            cfg, facs_backend="openface", openface_csv=self.openface,
            num_workers=0, verbose=False,
        )

        self.assertTrue(os.path.exists(pdf), "PDF was not written")
        with open(pdf, "rb") as fh:
            head = fh.read(5)
        self.assertEqual(head, b"%PDF-", "output is not a PDF")
        self.assertGreater(os.path.getsize(pdf), 60_000, "PDF suspiciously small")

        for fig in (
            "fig_ckplus_dist.png", "fig_au_rates.png", "fig_cm_facs_norm.png",
            "fig_cm_deep_norm.png", "fig_cm_facs_counts.png",
            "fig_cm_deep_counts.png", "fig_per_class_f1.png", "fig_training.png",
        ):
            self.assertTrue(
                os.path.exists(os.path.join(self.out, fig)), f"missing figure {fig}"
            )

        import json

        with open(os.path.join(self.out, "results.json")) as fh:
            results = json.load(fh)
        self.assertIn("mcnemar", results)
        self.assertIn("au_activation_rates", results)
        self.assertGreaterEqual(results["agreement"], 0.0)
        self.assertLessEqual(results["agreement"], 1.0)

    def test_facs_recovers_signal_from_synthetic_aus(self):
        """Sanity check on the rule engine, not on the datasets.

        The synthetic AU table plants the correct prototype in ~65% of
        non-neutral rows, so the rule engine must score well above the 1/7
        chance rate. If this fails, the rules are broken, not the data.
        """
        from hti_lab4.evaluation import evaluate
        from hti_lab4.facs_pipeline import run_facs_approach

        ds, _ = load_ckplus(self.csv)
        preds, _, extraction = run_facs_approach(
            ds.images, backend="openface", openface_csv=self.openface
        )
        self.assertEqual(len(preds), len(ds))
        self.assertTrue(extraction.detection_rate > 0.9)
        res = evaluate("synthetic FACS", ds.names, preds)
        self.assertGreater(res.accuracy, 1.0 / len(EMOTIONS))


if __name__ == "__main__":
    unittest.main(verbosity=2)
