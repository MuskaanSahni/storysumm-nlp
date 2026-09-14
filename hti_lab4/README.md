# HTI Lab Assignment 4 — FACS vs. Deep Learning on CK+

**Vaibhav Dabas — U20230099**

Compares two emotion-recognition approaches on the same CK+ test images and
generates the submission PDF.

| | Approach 1 | Approach 2 |
|---|---|---|
| Method | Action-Unit detection + FACS rule table | CNN trained on FER-2013 |
| Training data | none | 28,709 FER-2013 images |
| Test data | CK+, 920 images minus Contempt | the same images |
| Interpretable | yes, per-AU | no |

## Quick start (Kaggle — recommended)

Both datasets live on Kaggle and training needs a GPU, so the intended route is
the notebook:

1. Open `notebooks/HTI_Lab4_FACS_vs_DeepLearning.ipynb` in a Kaggle notebook.
2. *Add Input* → `davilsena/ckdataset` and `msambare/fer2013`.
3. *Settings* → Accelerator **GPU**, Internet **On**.
4. Run all. Roughly 30–45 minutes on a T4.
5. Download `HTI_Lab4_FACS_vs_DeepLearning.pdf` from the Output tab — that
   single file is the submission.

The notebook embeds the whole package as `%%writefile` cells, so it needs no
access to this repository. `hti_lab4/tests/test_notebook_sync.py` fails if the
embedded copy ever drifts from the source here.

## Running locally

```bash
pip install -r hti_lab4/requirements.txt
python -m hti_lab4.run_all \
    --ckplus /path/to/ckextended.csv \
    --fer2013 /path/to/fer2013 \
    --output ./outputs
```

Useful flags: `--arch resnet18` (transfer learning instead of training from
scratch), `--epochs`, `--skip-training --checkpoint path.pt` (reuse a trained
network), `--facs-backend openface --openface-csv out.csv` (use real OpenFace
output instead of py-feat), `--max-images N` (quick debug run).

## Layout

| File | Purpose |
|---|---|
| `config.py` | label space, dataset paths, every hyperparameter |
| `data.py` | CK+ CSV loading with label-map verification; FER-2013 discovery |
| `facs_rules.py` | AU→emotion prototypes, thresholds, scoring rule |
| `facs_pipeline.py` | AU extraction (py-feat, or OpenFace CSV) |
| `dl_model.py` | CNN architecture, FER-2013 training, CK+ inference |
| `evaluation.py` | metrics, confusion matrices, McNemar test, figures |
| `report.py` | builds the submission PDF |
| `run_all.py` | orchestrates everything |
| `tools/build_notebook.py` | regenerates the Kaggle notebook from these modules |

## Two things worth knowing

**The CK+ label mapping is verified, not assumed.** The Kaggle CSV ships no
label legend and different CK+ mirrors have used different integer codings. A
silent class permutation produces a confusion matrix that looks plausible and
means nothing. `data.infer_ckplus_label_map` checks the observed class
histogram against the published CK+ counts (593/83/69/59/45/28/25/18) and
recovers the mapping by frequency matching if it disagrees.

**The FACS rules use graded matching, not strict conjunction.** Requiring all
seven Fear AUs to fire at once gives near-zero recall, and the prototypes are
nested — Surprise's AU set is a strict subset of Fear's, so both score 1.0 on a
Fear face. Each prototype is scored with a weighted partial match (recall over
its AU set) multiplied by a specificity term (what fraction of the *firing* AUs
it explains), which breaks the nesting tie on evidence rather than on list
order. `FACSRuleConfig(strict=True)` restores the literal reading and is
reported in the PDF as an ablation.

## Tests

```bash
python -m unittest discover -s hti_lab4/tests -t .
```

- `test_facs_rules.py` — rule engine: prototype recovery, thresholds, the
  neutral gate, the nesting regression, strict mode. No datasets needed.
- `test_pipeline_integration.py` — full run on synthetic stand-ins for both
  datasets, ending in a real PDF. ~15 s; catches environment problems before a
  40-minute Kaggle run.
- `test_notebook_sync.py` — the notebook's embedded source still matches this
  package, and extracts into a working tree.

To eyeball the report layout without any data:

```bash
python -m hti_lab4.tests.make_demo_report /tmp/demo   # numbers are meaningless
```

## Citations

AU→emotion mapping: Ekman & Friesen's EMFACS table as reproduced on the
Wikipedia *Facial Action Coding System* page, cited in the assignment brief.
Full reference list is in the generated PDF.
