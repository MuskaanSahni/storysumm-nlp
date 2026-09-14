"""Run both emotion-recognition approaches over CK+ and write every artefact.

    python src/run_experiment.py --ckplus-root data/CK+ --models-dir models

Outputs (under outputs/):
    results.json                  all metrics, sweeps and diagnostics
    predictions.csv               per-image predictions from both approaches
    figures/*.png                 confusion matrices and comparison plots
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import DROPPED_CLASSES, EMOTIONS, class_counts, load_ckplus
import evaluate as ev
from facs_approach import (
    AU_NAMES, AU_TO_BLENDSHAPES, AUExtractor, S_MIN, TAU_AU, TAU_NEUTRAL,
    classify, classify_core_gated, derive_core_aus, unobservable_aus,
)


def run_facs(samples, model_path: str):
    """Extract AUs once, then classify.  Returns (preds, au_matrix, diagnostics)."""
    extractor = AUExtractor(model_path)
    aus = sorted(AU_TO_BLENDSHAPES)
    readings, au_matrix = [], []

    t0 = time.perf_counter()
    for i, s in enumerate(samples, 1):
        r = extractor.read(s.path)
        readings.append(r)
        au_matrix.append([r.intensities.get(a, 0.0) for a in aus])
        if i % 100 == 0 or i == len(samples):
            print(f"  [FACS] {i}/{len(samples)} images", flush=True)
    elapsed = time.perf_counter() - t0

    diagnostics = {
        "faces_detected": int(sum(r.face_found for r in readings)),
        "faces_missed": int(sum(not r.face_found for r in readings)),
        "seconds_total": round(elapsed, 2),
        "ms_per_image": round(1000 * elapsed / len(samples), 2),
    }
    return np.array(au_matrix), aus, readings, diagnostics


def run_deep(samples, weights_path: str):
    from dl_approach import DeepEmotionClassifier

    clf = DeepEmotionClassifier(weights_path)
    paths = [s.path for s in samples]
    t0 = time.perf_counter()
    preds, probs, detected = clf.predict_batch(paths)
    elapsed = time.perf_counter() - t0
    diagnostics = {
        "faces_detected": int(sum(detected)),
        "faces_missed": int(sum(not d for d in detected)),
        "seconds_total": round(elapsed, 2),
        "ms_per_image": round(1000 * elapsed / len(samples), 2),
        "mean_max_softmax": round(float(probs.max(axis=1).mean()), 4),
        "trainable_parameters": int(clf.model.count_params()),
    }
    return preds, probs, diagnostics


def threshold_sweep(readings, y_true, rule):
    """Accuracy / balanced accuracy / macro-F1 as the AU threshold varies."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    sweep = []
    for tau in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]:
        preds = [rule(r, tau) for r in readings]
        sweep.append({
            "tau_au": tau,
            "accuracy": float(np.mean([p == t for p, t in zip(preds, y_true)])),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
            "macro_f1": float(
                f1_score(y_true, preds, labels=EMOTIONS, average="macro",
                         zero_division=0)
            ),
        })
    return sweep


def subject_calibrated_facs(samples, readings, aus, rule):
    """Ablation: subtract each subject's own resting AU vector before deciding.

    CK+ ships a neutral frame for (nearly) every subject, so we can measure the
    person-specific resting bias of the AU detector and remove it.  This is only
    an upper bound -- it consumes the neutral frames it is scored on, and a
    real deployment rarely has a labelled resting frame for a new face.
    """
    from facs_approach import AUReading

    baselines: dict[str, np.ndarray] = {}
    for s, r in zip(samples, readings):
        if s.label == "neutral" and r.face_found:
            vec = np.array([r.intensities.get(a, 0.0) for a in aus])
            baselines.setdefault(s.subject, []).append(vec)
    baselines = {k: np.mean(v, axis=0) for k, v in baselines.items()}

    preds, covered = [], 0
    for s, r in zip(samples, readings):
        base = baselines.get(s.subject)
        if base is None or not r.face_found:
            preds.append(rule(r, TAU_AU))
            continue
        covered += 1
        vec = np.array([r.intensities.get(a, 0.0) for a in aus])
        adjusted = np.clip(vec - base, 0.0, 1.0)
        preds.append(rule(AUReading(intensities=dict(zip(aus, adjusted))), TAU_AU))
    return preds, covered


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckplus-root", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    samples = load_ckplus(args.ckplus_root)
    y_true = [s.label for s in samples]
    counts = class_counts(samples)
    print(f"Loaded {len(samples)} CK+ images over {len(EMOTIONS)} classes "
          f"({len({s.subject for s in samples})} subjects); "
          f"dropped: {', '.join(DROPPED_CLASSES)}")

    print("Running FACS / Action-Unit approach ...")
    au_matrix, aus, readings, facs_diag = run_facs(
        samples, os.path.join(args.models_dir, "face_landmarker.task")
    )

    # Which AUs does this tracker actually provide a signal for?
    dead = unobservable_aus(au_matrix, aus)
    core_aus = derive_core_aus(excluded_aus=dead)
    print(f"  unobservable AUs (channel never moves): "
          f"{sorted(dead) if dead else 'none'}")
    print(f"  obligatory AUs per emotion: {core_aus}")

    def rule_a(reading, tau):          # graded match + global evidence gate
        return classify(reading, tau_au=tau)

    def rule_b(reading, tau):          # obligatory emotion-specific AU
        return classify_core_gated(reading, core_aus, tau_au=tau)

    facs_preds = [rule_b(r, TAU_AU) for r in readings]        # headline
    facs_a_preds = [rule_a(r, TAU_AU) for r in readings]      # ablation

    print("Running deep-learning approach ...")
    dl_preds, dl_probs, dl_diag = run_deep(
        samples, os.path.join(args.models_dir, "facial_expression_model_weights.h5")
    )

    metrics = {
        "facs": ev.compute_metrics(y_true, facs_preds),
        "dl": ev.compute_metrics(y_true, dl_preds),
    }
    majority_baseline = max(counts.values()) / len(samples)

    print("Threshold sweep ...")
    sweep = threshold_sweep(readings, y_true, rule_b)
    sweep_a = threshold_sweep(readings, y_true, rule_a)

    print("Subject-calibration ablation ...")
    cal_preds, cal_covered = subject_calibrated_facs(samples, readings, aus, rule_b)
    cal_metrics = ev.compute_metrics(y_true, cal_preds)
    rule_a_metrics = ev.compute_metrics(y_true, facs_a_preds)

    # Per-AU diagnostics: how often each AU fires, and on which true class.
    au_diagnostics = {}
    for j, au in enumerate(aus):
        col = au_matrix[:, j]
        per_class = {}
        for emotion in EMOTIONS:
            idx = [k for k, s_ in enumerate(samples) if s_.label == emotion]
            per_class[emotion] = {
                "mean_intensity": round(float(col[idx].mean()), 4),
                "activation_rate": round(float((col[idx] >= TAU_AU).mean()), 4),
            }
        au_diagnostics[f"AU{au}"] = {
            "name": AU_NAMES[au],
            "blendshape_channels": list(AU_TO_BLENDSHAPES[au]),
            "max_intensity_over_test_set": round(float(col.max()), 4),
            "mean_intensity_over_test_set": round(float(col.mean()), 4),
            "activation_rate_over_test_set": round(float((col >= TAU_AU).mean()), 4),
            "observable": bool(au not in dead),
            "per_true_class": per_class,
        }

    # ---------------- figures ----------------
    ev.plot_confusion_matrix(
        metrics["facs"]["confusion_matrix"],
        "FACS / Action-Unit approach \u2014 CK+ confusion matrix",
        os.path.join(fig_dir, "cm_facs.png"), cmap="Blues",
    )
    ev.plot_confusion_matrix(
        metrics["dl"]["confusion_matrix"],
        "Deep CNN (FER-2013) \u2014 CK+ confusion matrix",
        os.path.join(fig_dir, "cm_dl.png"), cmap="OrRd",
    )
    ev.plot_headline_comparison(
        metrics, majority_baseline,
        os.path.join(fig_dir, "headline_comparison.png"),
    )
    ev.plot_per_class_f1(metrics, os.path.join(fig_dir, "per_class_f1.png"))
    ev.plot_threshold_sweep(sweep, os.path.join(fig_dir, "threshold_sweep.png"))
    ev.plot_au_intensity_profile(
        au_matrix, aus, y_true, os.path.join(fig_dir, "au_profile.png")
    )

    # ---------------- per-image predictions ----------------
    with open(os.path.join(args.out_dir, "predictions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "subject", "true", "facs_pred_ruleB", "facs_pred_ruleA",
                    "dl_pred", "dl_confidence"] + [f"AU{a}" for a in aus])
        for s, fp, fa, dp, prob, row in zip(samples, facs_preds, facs_a_preds,
                                            dl_preds, dl_probs, au_matrix):
            w.writerow([os.path.relpath(s.path, args.ckplus_root), s.subject, s.label,
                        fp, fa, dp, f"{prob.max():.4f}"]
                       + [f"{v:.4f}" for v in row])

    # ---------------- results.json ----------------
    results = {
        "dataset": {
            "name": "CK+ (Extended Cohn-Kanade), peak-frame still images",
            "images_total_before_filtering": len(samples) + 18,
            "images_used": len(samples),
            "subjects": len({s.subject for s in samples}),
            "dropped_classes": DROPPED_CLASSES,
            "class_counts": counts,
            "majority_class_baseline_accuracy": round(majority_baseline, 4),
        },
        "facs": {
            "decision_rule": "B -- obligatory emotion-specific AU",
            "hyperparameters": {
                "tau_au": TAU_AU, "tau_au5B_surprise": 0.20,
                "tau_neutral": TAU_NEUTRAL, "s_min_rule_a_only": S_MIN,
            },
            "unobservable_aus": sorted(dead),
            "obligatory_aus_per_emotion": {k: list(v) for k, v in core_aus.items()},
            "au_diagnostics": au_diagnostics,
            "diagnostics": facs_diag,
            "metrics": metrics["facs"],
            "threshold_sweep": sweep,
            "rule_a_ablation": {
                "description": "graded prototype match + global evidence gate S_MIN",
                "threshold_sweep": sweep_a,
                "metrics": rule_a_metrics,
            },
            "subject_calibrated_ablation": {
                "description": "subject's own neutral frame subtracted from the AU "
                               "vector before rule B; optimistic -- it consumes the "
                               "neutral frames it is scored on",
                "subjects_with_baseline": cal_covered,
                "metrics": cal_metrics,
            },
        },
        "deep_learning": {"diagnostics": dl_diag, "metrics": metrics["dl"]},
        "agreement": {
            "both_correct": int(sum(
                f == t and d == t for f, d, t in zip(facs_preds, dl_preds, y_true))),
            "only_facs_correct": int(sum(
                f == t and d != t for f, d, t in zip(facs_preds, dl_preds, y_true))),
            "only_dl_correct": int(sum(
                f != t and d == t for f, d, t in zip(facs_preds, dl_preds, y_true))),
            "both_wrong": int(sum(
                f != t and d != t for f, d, t in zip(facs_preds, dl_preds, y_true))),
            "predictions_identical": int(sum(
                f == d for f, d in zip(facs_preds, dl_preds))),
        },
    }
    ev.save_json(results, os.path.join(args.out_dir, "results.json"))

    print("\n=== Headline ===")
    for key, name in [("facs", "FACS (AU rules)"), ("dl", "Deep CNN (FER-2013)")]:
        m = metrics[key]
        print(f"{name:<22} acc={m['accuracy']:.4f}  bal_acc={m['balanced_accuracy']:.4f}"
              f"  macroF1={m['macro']['f1']:.4f}  kappa={m['cohen_kappa']:.4f}")
    print(f"{'Always-Neutral':<22} acc={majority_baseline:.4f}")
    for label, m in [("FACS rule A (abl.)", rule_a_metrics),
                     ("FACS rule B + calib.", cal_metrics)]:
        print(f"{label:<22} acc={m['accuracy']:.4f}"
              f"  bal_acc={m['balanced_accuracy']:.4f}"
              f"  macroF1={m['macro']['f1']:.4f}  kappa={m['cohen_kappa']:.4f}")
    print(f"\nWrote {args.out_dir}/results.json, predictions.csv and 6 figures")


if __name__ == "__main__":
    main()
