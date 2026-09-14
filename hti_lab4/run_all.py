"""End-to-end driver: CK+ -> both approaches -> metrics -> submission PDF.

Typical use on Kaggle (both datasets attached, GPU on, internet on):

    python -m hti_lab4.run_all \
        --ckplus /kaggle/input/ckdataset/ckextended.csv \
        --fer2013 /kaggle/input/fer2013 \
        --output /kaggle/working/outputs

Re-running with `--checkpoint` reuses a trained network instead of retraining.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Dict, List

import numpy as np

from .config import DLConfig, EMOTIONS, Paths, RunConfig
from .data import load_ckplus
from .evaluation import (
    agreement_rate,
    evaluate,
    mcnemar,
    plot_au_activation,
    plot_class_distribution,
    plot_confusion,
    plot_per_class_f1,
    plot_training_curves,
    text_report,
)
from .facs_pipeline import run_facs_approach
from .facs_rules import FACSRuleConfig, classify_batch, mapping_rows
from .report import ReportContext, build_pdf

MODULES = [
    "config.py", "data.py", "facs_rules.py", "facs_pipeline.py",
    "dl_model.py", "evaluation.py", "report.py", "run_all.py",
]


def _code_files() -> List[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    return [os.path.join(here, m) for m in MODULES if os.path.exists(os.path.join(here, m))]


def run(cfg: RunConfig, facs_backend: str = "pyfeat", openface_csv: str | None = None,
        checkpoint: str | None = None, skip_training: bool = False,
        num_workers: int = 2, verbose: bool = True) -> str:
    """Execute both approaches and write the PDF. Returns the PDF path."""
    paths = cfg.paths
    os.makedirs(paths.output_dir, exist_ok=True)
    notes: List[str] = []

    # ---------------- CK+ test set ----------------
    print("[1/6] Loading CK+ test set ...", flush=True)
    ckplus, dataset_note = load_ckplus(paths.ckplus_csv)
    print(f"      {dataset_note}", flush=True)
    print(f"      class counts: {ckplus.class_counts()}", flush=True)
    if cfg.facs_max_images:
        n = min(cfg.facs_max_images, len(ckplus))
        ckplus.images, ckplus.labels = ckplus.images[:n], ckplus.labels[:n]
        ckplus.names = ckplus.names[:n]
        notes.append(f"Run limited to the first {n} CK+ images (facs_max_images).")

    y_true = ckplus.names
    figures: Dict[str, str] = {}
    figures["ckplus_dist"] = plot_class_distribution(
        ckplus.class_counts(), paths.artefact("fig_ckplus_dist.png"),
        "CK+ test set (Contempt excluded)")

    # ---------------- Approach 1: FACS ----------------
    print("[2/6] Running FACS / Action-Unit approach ...", flush=True)
    rule_cfg = FACSRuleConfig()
    facs_preds, _, extraction = run_facs_approach(
        ckplus.images, backend=facs_backend, rule_cfg=rule_cfg,
        openface_csv=openface_csv, work_dir=os.path.join(paths.output_dir, "frames"))
    facs_result = evaluate("FACS / Action Units", y_true, facs_preds)
    print(text_report(facs_result), flush=True)

    au_rates = extraction.au_activation_rates(rule_cfg)
    figures["au_rates"] = plot_au_activation(au_rates, paths.artefact("fig_au_rates.png"))

    # Strict-conjunction ablation quoted in the discussion section.
    strict_acc = None
    try:
        strict_cfg = FACSRuleConfig(strict=True)
        strict_preds, _ = classify_batch(extraction.au_table, strict_cfg)
        strict_acc = float(np.mean(np.array(strict_preds) == np.array(y_true)))
        print(f"      strict-conjunction ablation accuracy: {strict_acc:.4f}", flush=True)
    except Exception:
        traceback.print_exc()

    # ---------------- Approach 2: CNN ----------------
    print("[3/6] Deep-learning approach ...", flush=True)
    from .dl_model import architecture_rows, build_model, predict_images, train_model

    history = None
    if skip_training and checkpoint and os.path.exists(checkpoint):
        import torch

        model = build_model(cfg.dl)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        model.eval()
        notes.append(f"Network weights loaded from checkpoint {os.path.basename(checkpoint)}.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
    else:
        model, history = train_model(
            cfg.dl, paths.fer2013_root,
            checkpoint_path=checkpoint or paths.artefact("emotion_cnn.pt"),
            num_workers=num_workers, verbose=verbose)
        figures["training"] = plot_training_curves(
            history, paths.artefact("fig_training.png"))

    deep_preds, deep_prob = predict_images(model, ckplus.images, cfg.dl)
    deep_result = evaluate(f"Deep CNN ({cfg.dl.arch}, FER-2013)", y_true, deep_preds)
    print(text_report(deep_result), flush=True)

    # ---------------- Comparison ----------------
    print("[4/6] Comparing ...", flush=True)
    mc = mcnemar(facs_result, deep_result)
    agree = agreement_rate(facs_result, deep_result)
    print(f"      McNemar p={mc['p_value']:.3e}, agreement={agree:.3f}", flush=True)

    figures["cm_facs_norm"] = plot_confusion(
        facs_result, paths.artefact("fig_cm_facs_norm.png"), normalize=True)
    figures["cm_deep_norm"] = plot_confusion(
        deep_result, paths.artefact("fig_cm_deep_norm.png"), normalize=True, cmap="Oranges")
    figures["cm_facs_counts"] = plot_confusion(
        facs_result, paths.artefact("fig_cm_facs_counts.png"), normalize=False)
    figures["cm_deep_counts"] = plot_confusion(
        deep_result, paths.artefact("fig_cm_deep_counts.png"), normalize=False, cmap="Oranges")
    figures["per_class_f1"] = plot_per_class_f1(
        [facs_result, deep_result], paths.artefact("fig_per_class_f1.png"))

    # ---------------- Report inputs ----------------
    print("[5/6] Assembling report ...", flush=True)
    dl_train_summary = [
        ["FER-2013 training images", f"{history.n_train:,}" if history else "n/a (checkpoint)"],
        ["FER-2013 validation images", f"{history.n_val:,}" if history else "n/a (checkpoint)"],
        ["Epochs run", str(history.epochs_run) if history else "loaded from checkpoint"],
        ["Best FER-2013 validation accuracy", f"{history.best_val_acc:.4f}" if history else "n/a"],
        ["Training wall-clock", f"{history.seconds / 60:.1f} min" if history else "n/a"],
        ["Device", history.device if history else "n/a"],
        ["CK+ accuracy (cross-dataset)", f"{deep_result.accuracy:.4f}"],
    ]

    ctx = ReportContext(
        facs=facs_result,
        deep=deep_result,
        mcnemar=mc,
        agreement=agree,
        dataset_note=dataset_note,
        dataset_rows=ckplus.summary_rows(),
        facs_detector_rows=[[k, v] for k, v in extraction.detector_info.items()]
        + [["backend", extraction.backend]],
        facs_threshold_rows=rule_cfg.threshold_rows(),
        facs_mapping_rows=mapping_rows(),
        facs_detection_rate=extraction.detection_rate,
        dl_arch_rows=architecture_rows(model, cfg.dl),
        dl_hparam_rows=cfg.dl.as_rows(),
        dl_train_summary=dl_train_summary,
        figures=figures,
        code_files=_code_files(),
        extra_notes=notes,
        facs_strict_accuracy=strict_acc,
    )

    pdf_path = paths.artefact("HTI_Lab4_FACS_vs_DeepLearning.pdf")
    build_pdf(ctx, pdf_path)

    with open(paths.artefact("results.json"), "w") as fh:
        json.dump(
            {
                "facs": facs_result.headline_rows(),
                "deep": deep_result.headline_rows(),
                "mcnemar": mc,
                "agreement": agree,
                "facs_detection_rate": extraction.detection_rate,
                "facs_strict_accuracy": strict_acc,
                "deep_mean_confidence": float(deep_prob.max(axis=1).mean()),
                "au_activation_rates": {f"AU{k:02d}": v for k, v in au_rates.items()},
            },
            fh, indent=2,
        )

    print(f"[6/6] Wrote {pdf_path}", flush=True)
    return pdf_path


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HTI Lab 4 - FACS vs Deep Learning")
    ap.add_argument("--ckplus", default=Paths.ckplus_csv, help="path to ckextended.csv")
    ap.add_argument("--fer2013", default=Paths.fer2013_root, help="FER-2013 root directory")
    ap.add_argument("--output", default=Paths.output_dir, help="output directory")
    ap.add_argument("--arch", default="minivgg", choices=["minivgg", "resnet18"])
    ap.add_argument("--epochs", type=int, default=DLConfig.epochs)
    ap.add_argument("--batch-size", type=int, default=DLConfig.batch_size)
    ap.add_argument("--lr", type=float, default=DLConfig.learning_rate)
    ap.add_argument("--facs-backend", default="pyfeat", choices=["pyfeat", "openface"])
    ap.add_argument("--openface-csv", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--skip-training", action="store_true",
                    help="reuse --checkpoint instead of training")
    ap.add_argument("--max-images", type=int, default=None,
                    help="debug: limit the number of CK+ images")
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args(argv)

    dl = DLConfig(
        arch=args.arch, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.lr,
    )
    if args.arch == "resnet18":
        dl.image_size = 96  # ResNet's stride-32 stem needs more than 48px
    cfg = RunConfig(
        paths=Paths(ckplus_csv=args.ckplus, fer2013_root=args.fer2013, output_dir=args.output),
        dl=dl, facs_max_images=args.max_images,
    )
    run(cfg, facs_backend=args.facs_backend, openface_csv=args.openface_csv,
        checkpoint=args.checkpoint, skip_training=args.skip_training,
        num_workers=args.num_workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
