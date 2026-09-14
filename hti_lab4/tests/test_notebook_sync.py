"""Guards against the Kaggle notebook drifting from the package source.

The notebook embeds every module as a `%%writefile` cell so it runs on Kaggle
with no repository access. That duplication is only safe if it is checked:
these tests confirm the embedded copy is byte-identical to the package and that
extracting it into a clean directory yields a working, importable package.

Regenerate the notebook with `python tools/build_notebook.py` after any change.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NOTEBOOK = os.path.join(ROOT, "notebooks", "HTI_Lab4_FACS_vs_DeepLearning.ipynb")
PREFIX = "%%writefile hti_lab4/"


def embedded_files() -> dict[str, str]:
    """Map relative module path -> source text, as embedded in the notebook."""
    with open(NOTEBOOK, encoding="utf-8") as fh:
        nb = json.load(fh)
    out: dict[str, str] = {}
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        if source.startswith(PREFIX):
            first, body = source.split("\n", 1)
            out[first[len(PREFIX):].strip()] = body
    return out


class TestNotebookSync(unittest.TestCase):
    def setUp(self):
        if not os.path.exists(NOTEBOOK):
            self.skipTest("notebook not generated")
        self.embedded = embedded_files()

    def test_notebook_is_valid_json_with_cells(self):
        with open(NOTEBOOK, encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreater(len(nb["cells"]), 10)
        for cell in nb["cells"]:
            self.assertIn(cell["cell_type"], ("code", "markdown"))
            self.assertIsInstance(cell["source"], list)

    def test_every_module_is_embedded(self):
        required = {
            "__init__.py", "config.py", "data.py", "facs_rules.py",
            "facs_pipeline.py", "dl_model.py", "evaluation.py",
            "report.py", "run_all.py",
        }
        self.assertTrue(
            required.issubset(self.embedded),
            f"not embedded in the notebook: {sorted(required - set(self.embedded))}",
        )

    def test_embedded_source_matches_the_package(self):
        for rel, body in self.embedded.items():
            with open(os.path.join(ROOT, "hti_lab4", rel), encoding="utf-8") as fh:
                self.assertEqual(
                    body, fh.read(),
                    f"{rel} differs from the notebook copy; "
                    f"re-run python tools/build_notebook.py",
                )

    def test_extracted_package_is_importable_and_passes_its_tests(self):
        """Extract the notebook's copy into a clean tree and run it there."""
        tmp = tempfile.mkdtemp(prefix="hti4_nb_")
        try:
            for rel, body in self.embedded.items():
                dest = os.path.join(tmp, "hti_lab4", rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "w", encoding="utf-8") as fh:
                    fh.write(body)

            env = dict(os.environ, PYTHONPATH=tmp)
            proc = subprocess.run(
                [sys.executable, "-m", "unittest",
                 "hti_lab4.tests.test_facs_rules", "-v"],
                cwd=tmp, env=env, capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(
                proc.returncode, 0,
                f"extracted package failed its own tests:\n{proc.stdout}\n{proc.stderr}",
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
