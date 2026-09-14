"""Generate the self-contained Kaggle notebook from the hti_lab4 package.

The notebook embeds every module as a %%writefile cell so it runs on Kaggle
with no repository access. Regenerate it after changing any module:

    python tools/build_notebook.py
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "hti_lab4")
OUT = os.path.join(ROOT, "notebooks", "HTI_Lab4_FACS_vs_DeepLearning.ipynb")

MODULES = [
    "__init__.py", "config.py", "data.py", "facs_rules.py",
    "facs_pipeline.py", "dl_model.py", "evaluation.py", "report.py", "run_all.py",
]
TEST_MODULES = ["tests/__init__.py", "tests/test_facs_rules.py"]

AUTHOR = "Vaibhav Dabas"
UID = "U20230099"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": text.splitlines(keepends=True),
    }


def writefile_cell(rel_path: str) -> dict:
    with open(os.path.join(PKG, rel_path), "r", encoding="utf-8") as fh:
        body = fh.read()
    return code(f"%%writefile hti_lab4/{rel_path}\n{body}")


def build() -> dict:
    cells: list[dict] = []

    cells.append(md(f"""# HTI Lab Assignment 4
## FACS (Action Units) vs. Deep Learning for Emotion Recognition on CK+

**{AUTHOR}**  |  **{UID}**

This notebook runs both approaches end to end and writes the submission PDF to
`/kaggle/working/outputs/HTI_Lab4_FACS_vs_DeepLearning.pdf`.

| Approach | Training data | Test data |
|---|---|---|
| FACS / Action Units | none (rule-based) | CK+, 920 images minus Contempt |
| Deep CNN | FER-2013 (28,709 images) | CK+, same images |

### Before you run

1. **Add both datasets** (right sidebar, *Add Input*):
   - `davilsena/ckdataset` &rarr; mounts at `/kaggle/input/ckdataset`
   - `msambare/fer2013` &rarr; mounts at `/kaggle/input/fer2013`
2. **Settings &rarr; Accelerator: GPU** (T4 or P100). CPU works but training takes hours.
3. **Settings &rarr; Internet: On** (needed to `pip install py-feat` and fetch its AU model weights).
4. Run all cells. Expect roughly 30-45 minutes end to end on a T4:
   AU extraction ~5-10 min, CNN training ~20-30 min.

If a step fails, each cell below reports what went wrong and what to change.
"""))

    cells.append(md("## 1. Install the AU detector\n\n"
                    "`py-feat` supplies the Action-Unit detector for the FACS branch. It is "
                    "used in place of OpenFace, which needs a ~30-minute C++ build that is not "
                    "practical in a hosted notebook; both expose the same AU vocabulary, and "
                    "`facs_pipeline.py` can read OpenFace CSV output instead if you have it.\n\n"
                    "If pip reports a dependency conflict, restart the session "
                    "(*Run &rarr; Restart session*) and run this cell again before continuing."))
    cells.append(code("""import subprocess, sys

def pip_install(*args):
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *args],
        capture_output=True, text=True,
    )
    print(result.stdout[-2000:])
    if result.returncode != 0:
        print("--- stderr ---")
        print(result.stderr[-3000:])
    return result.returncode == 0

ok = pip_install("py-feat")
if not ok:
    print("retrying without build isolation ...")
    ok = pip_install("--no-build-isolation", "py-feat")

pip_install("reportlab")   # PDF generation

try:
    import feat
    print("py-feat", getattr(feat, "__version__", "unknown"), "ready")
except Exception as exc:
    print("py-feat unavailable:", exc)
    print("Restart the session and re-run this cell, or set FACS_BACKEND='openface' below.")"""))

    cells.append(md("## 2. Write the project modules\n\n"
                    "The full source is embedded below so the notebook is self-contained. "
                    "These same files are reproduced in Appendix A of the generated PDF."))
    cells.append(code("import os\n"
                      "os.makedirs('hti_lab4/tests', exist_ok=True)\n"
                      "print('package directory ready')"))
    for m in MODULES:
        cells.append(writefile_cell(m))
    for m in TEST_MODULES:
        cells.append(writefile_cell(m))

    cells.append(md("## 3. Self-test\n\n"
                    "Unit tests for the FACS rule engine. They need no datasets and take under "
                    "a second; if they fail, stop here rather than spending 30 minutes on a run."))
    cells.append(code("""import subprocess, sys
r = subprocess.run([sys.executable, "-m", "unittest", "hti_lab4.tests.test_facs_rules", "-v"],
                   capture_output=True, text=True)
print(r.stdout[-3000:])
print(r.stderr[-3000:])
assert r.returncode == 0, "rule-engine unit tests failed"
print("rule engine OK")"""))

    cells.append(md("## 4. Locate the datasets\n\n"
                    "Kaggle mirrors vary in directory depth, so the paths are discovered rather "
                    "than assumed."))
    cells.append(code("""import glob, os

CKPLUS_CSV = None
for pattern in ("/kaggle/input/**/ckextended.csv", "/kaggle/input/**/ck*.csv"):
    hits = glob.glob(pattern, recursive=True)
    if hits:
        CKPLUS_CSV = hits[0]
        break

FER_ROOT = None
for candidate in glob.glob("/kaggle/input/*"):
    if glob.glob(os.path.join(candidate, "**", "train", "happy"), recursive=True):
        FER_ROOT = candidate
        break

print("CK+ CSV :", CKPLUS_CSV)
print("FER-2013:", FER_ROOT)
assert CKPLUS_CSV, "CK+ not found - add the dataset 'davilsena/ckdataset' as an input"
assert FER_ROOT,  "FER-2013 not found - add the dataset 'msambare/fer2013' as an input"

import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU - this will be slow)")"""))

    cells.append(md("## 5. Inspect the CK+ test set\n\n"
                    "The CSV ships no label legend, so the integer code &rarr; emotion mapping is "
                    "verified against the published per-class counts before anything else runs. "
                    "Check that **Neutral is the largest class** and that Contempt has been "
                    "dropped - if the histogram looks wrong, every downstream number is wrong."))
    cells.append(code("""from hti_lab4.data import load_ckplus

ckplus, note = load_ckplus(CKPLUS_CSV)
print(note)
print()
for emotion, count in ckplus.class_counts().items():
    print(f"  {emotion:9s} {count:4d}")
print(f"\\n  total     {len(ckplus):4d} images, {ckplus.images.shape[1]}x{ckplus.images.shape[2]} grayscale")

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 7, figsize=(14, 2.4))
for ax, emotion in zip(axes, ckplus.class_counts()):
    idx = next(i for i, n in enumerate(ckplus.names) if n == emotion)
    ax.imshow(ckplus.images[idx], cmap="gray")
    ax.set_title(emotion, fontsize=9)
    ax.axis("off")
plt.suptitle("One CK+ sample per class - confirm the labels look right", fontsize=10)
plt.tight_layout(); plt.show()"""))

    cells.append(md("## 6. Run both approaches and build the PDF\n\n"
                    "This is the long cell: AU extraction over every CK+ image, then CNN training "
                    "on FER-2013, then evaluation and report generation.\n\n"
                    "Set `EPOCHS` lower for a quick trial run; 40 with early stopping is the "
                    "configuration reported in the PDF."))
    cells.append(code("""from hti_lab4.config import DLConfig, Paths, RunConfig
from hti_lab4.run_all import run

EPOCHS       = 40
ARCH         = "minivgg"     # "minivgg" (from scratch) or "resnet18" (transfer learning)
FACS_BACKEND = "pyfeat"      # or "openface" with OPENFACE_CSV set
OPENFACE_CSV = None

dl = DLConfig(arch=ARCH, epochs=EPOCHS)
if ARCH == "resnet18":
    dl.image_size = 96

cfg = RunConfig(
    paths=Paths(ckplus_csv=CKPLUS_CSV, fer2013_root=FER_ROOT,
                output_dir="/kaggle/working/outputs"),
    dl=dl,
)

pdf_path = run(cfg, facs_backend=FACS_BACKEND, openface_csv=OPENFACE_CSV,
               num_workers=2, verbose=True)
print("\\nPDF written to:", pdf_path)"""))

    cells.append(md("## 7. Results summary and download\n\n"
                    "The PDF appears under the **Output** tab in the right sidebar. Download it "
                    "and submit that single file."))
    cells.append(code("""import json, os
from IPython.display import FileLink, display

with open("/kaggle/working/outputs/results.json") as fh:
    results = json.load(fh)

print("FACS / Action Units")
for name, value in results["facs"]:
    print(f"  {name:22s} {value}")
print("\\nDeep CNN")
for name, value in results["deep"]:
    print(f"  {name:22s} {value}")
print(f"\\nMcNemar p-value     {results['mcnemar']['p_value']:.3e}")
print(f"Label agreement     {results['agreement']:.2%}")
print(f"Face detection rate {results['facs_detection_rate']:.2%}")

print(f"\\nPDF: {os.path.getsize(pdf_path) / 1e6:.1f} MB")
display(FileLink(pdf_path))"""))

    cells.append(code("""# Preview the report's confusion matrices inline.
from IPython.display import Image, display
for fig in ("fig_cm_facs_norm.png", "fig_cm_deep_norm.png", "fig_per_class_f1.png"):
    path = os.path.join("/kaggle/working/outputs", fig)
    if os.path.exists(path):
        display(Image(filename=path, width=560))"""))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    nb = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1)
    print(f"wrote {OUT} ({len(nb['cells'])} cells, {os.path.getsize(OUT) / 1024:.0f} KB)")
