# HTI Lab Assignment 4 — FACS Action Units vs. a deep classifier on CK+

Vaibhav Dabas (U20230099)

Two emotion-recognition pipelines are scored on the same 902 CK+ images
(920 minus the 18 Contempt frames) over seven emotional states:

1. **FACS / Action Units** — MediaPipe Face Landmarker blendshapes are read as
   AU intensity proxies, thresholded, and matched against the FACS emotion
   prototype table. No training data is used.
2. **Deep learning** — the FER-2013-trained CNN published with DeepFace
   (1,485,831 parameters), weights frozen, so CK+ is a pure cross-dataset test.

## Layout

    src/dataset.py          CK+ loader (drops Contempt, keeps 7 classes)
    src/facs_approach.py    AU extraction + the two FACS decision rules
    src/dl_approach.py      FER-2013 CNN architecture, weights, face cropping
    src/evaluate.py         metrics and figures
    src/run_experiment.py   runs both approaches, writes outputs/
    src/build_report.py     renders the submission PDF from outputs/results.json

## Running it

    pip install -r requirements.txt

Then place the inputs:

    data/CK+/{anger,contempt,disgust,fear,happiness,neutral,sadness,surprise}/*.png

    models/face_landmarker.task
      https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
    models/facial_expression_model_weights.h5
      https://github.com/serengil/deepface_models/releases/download/v1.0/facial_expression_model_weights.h5
    models/haarcascade_frontalface_default.xml
      https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml
      (only needed on OpenCV 5, which no longer bundles the cascades)

and run:

    python src/run_experiment.py --ckplus-root data/CK+ --models-dir models
    python src/build_report.py --out Vaibhav_Dabas_U20230099_HTI_Lab_4.pdf

`run_experiment.py` writes `outputs/results.json` (every metric, sweep and
diagnostic), `outputs/predictions.csv` (per-image predictions plus all 13 AU
intensities) and six figures. `build_report.py` interpolates the PDF from that
JSON, so no number in the report is typed by hand.

## Headline result

| Configuration | Accuracy | Balanced acc. | Macro F1 | Cohen κ |
|---|---|---|---|---|
| FACS / AU rules (Rule B) | 0.747 | 0.488 | 0.494 | 0.522 |
| Deep CNN (FER-2013) | 0.715 | 0.510 | 0.479 | 0.528 |
| Always-predict-Neutral | 0.657 | 0.143 | 0.113 | 0.000 |

The two are level on this test set; see §4–5 of the report for why, and for the
two AU channels the tracker cannot observe at all.
