"""Metrics, confusion matrices, significance testing and figures.

Both approaches are scored on exactly the same CK+ images with the same label
space, so every number here is directly comparable between them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .config import EMOTIONS, EMOTION_TO_INDEX  # noqa: E402

PRETTY = [e.capitalize() for e in EMOTIONS]


def to_indices(names: Sequence[str]) -> np.ndarray:
    return np.array([EMOTION_TO_INDEX[n] for n in names], dtype=np.int64)


@dataclass
class EvalResult:
    """Everything the report needs about one approach."""

    name: str
    y_true: np.ndarray
    y_pred: np.ndarray
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    kappa: float
    per_class: Dict[str, Dict[str, float]]
    confusion: np.ndarray
    extras: Dict[str, str] = field(default_factory=dict)

    def headline_rows(self) -> List[List[str]]:
        return [
            ["Accuracy", f"{self.accuracy:.4f}"],
            ["Balanced accuracy", f"{self.balanced_accuracy:.4f}"],
            ["Macro precision", f"{self.macro_precision:.4f}"],
            ["Macro recall", f"{self.macro_recall:.4f}"],
            ["Macro F1", f"{self.macro_f1:.4f}"],
            ["Weighted F1", f"{self.weighted_f1:.4f}"],
            ["Cohen's kappa", f"{self.kappa:.4f}"],
        ]

    def per_class_rows(self) -> List[List[str]]:
        rows = []
        for e in EMOTIONS:
            m = self.per_class[e]
            rows.append(
                [
                    e.capitalize(),
                    f"{int(m['support'])}",
                    f"{m['precision']:.3f}",
                    f"{m['recall']:.3f}",
                    f"{m['f1']:.3f}",
                ]
            )
        return rows


def evaluate(name: str, y_true_names: Sequence[str], y_pred_names: Sequence[str],
             extras: Dict[str, str] | None = None) -> EvalResult:
    """Score one approach against the CK+ ground truth."""
    y_true = to_indices(y_true_names)
    y_pred = to_indices(y_pred_names)
    labels = list(range(len(EMOTIONS)))

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        EMOTIONS[i]: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": float(s[i]),
        }
        for i in labels
    }

    mp, mr, mf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    wp, wr, wf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    return EvalResult(
        name=name,
        y_true=y_true,
        y_pred=y_pred,
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        macro_precision=float(mp),
        macro_recall=float(mr),
        macro_f1=float(mf),
        weighted_precision=float(wp),
        weighted_recall=float(wr),
        weighted_f1=float(wf),
        kappa=float(cohen_kappa_score(y_true, y_pred)),
        per_class=per_class,
        confusion=confusion_matrix(y_true, y_pred, labels=labels),
        extras=extras or {},
    )


def text_report(result: EvalResult) -> str:
    return classification_report(
        result.y_true,
        result.y_pred,
        labels=list(range(len(EMOTIONS))),
        target_names=PRETTY,
        zero_division=0,
        digits=3,
    )


# --------------------------------------------------------------------------
# Paired significance test
# --------------------------------------------------------------------------
def mcnemar(result_a: EvalResult, result_b: EvalResult) -> Dict[str, float]:
    """Exact McNemar test on the two approaches' paired errors.

    Both approaches classify the *same* images, so the correct comparison is a
    paired test on discordant pairs, not a pair of independent accuracies.
    """
    correct_a = result_a.y_pred == result_a.y_true
    correct_b = result_b.y_pred == result_b.y_true

    b = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))   # A wrong, B right
    n = b + c

    if n == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1))
        p_value = min(1.0, 2.0 * tail / (2.0**n))

    return {
        "only_a_correct": float(b),
        "only_b_correct": float(c),
        "discordant": float(n),
        "p_value": float(p_value),
        "both_correct": float(np.sum(correct_a & correct_b)),
        "both_wrong": float(np.sum(~correct_a & ~correct_b)),
    }


def agreement_rate(result_a: EvalResult, result_b: EvalResult) -> float:
    """Fraction of images on which the two approaches output the same label."""
    return float(np.mean(result_a.y_pred == result_b.y_pred))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_confusion(result: EvalResult, path: str, normalize: bool = True,
                   cmap: str = "Blues") -> str:
    """Render one confusion matrix (row-normalised by default) to `path`."""
    cm = result.confusion.astype(np.float64)
    if normalize:
        rows = cm.sum(axis=1, keepdims=True)
        shown = np.divide(cm, np.maximum(rows, 1e-9))
    else:
        shown = cm

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=shown.max() if shown.max() > 0 else 1)
    ax.set_xticks(range(len(PRETTY)), PRETTY, rotation=45, ha="right")
    ax.set_yticks(range(len(PRETTY)), PRETTY)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    title = f"{result.name}\n"
    title += "row-normalised confusion matrix" if normalize else "confusion matrix (counts)"
    ax.set_title(title, fontsize=11)

    thresh = (shown.max() if shown.max() > 0 else 1) * 0.6
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            txt = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            if normalize and shown[i, j] == 0:
                txt = "-"
            ax.text(
                j, i, txt, ha="center", va="center", fontsize=8,
                color="white" if shown[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_per_class_f1(results: Sequence[EvalResult], path: str) -> str:
    """Grouped bar chart of per-class F1 for every approach."""
    x = np.arange(len(EMOTIONS))
    width = 0.8 / max(len(results), 1)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for k, res in enumerate(results):
        vals = [res.per_class[e]["f1"] for e in EMOTIONS]
        ax.bar(x + k * width - 0.4 + width / 2, vals, width, label=res.name)
    ax.set_xticks(x, PRETTY, rotation=30, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.0)
    ax.set_title("Per-class F1 on CK+", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_training_curves(history, path: str) -> str:
    """Loss and accuracy curves for the FER-2013 training run."""
    epochs = range(1, len(history.train_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].plot(epochs, history.train_loss, label="train")
    axes[0].plot(epochs, history.val_loss, label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("FER-2013 loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history.train_acc, label="train")
    axes[1].plot(epochs, history.val_acc, label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("FER-2013 accuracy")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_au_activation(rates: Dict[int, float], path: str) -> str:
    """How often each prototype AU actually fired - a FACS failure diagnostic."""
    aus = sorted(rates)
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.bar([f"AU{a:02d}" for a in aus], [rates[a] for a in aus], color="#4C72B0")
    ax.set_ylabel("fraction of images")
    ax.set_title("AU activation rate on CK+ (at the chosen thresholds)", fontsize=11)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_class_distribution(counts: Dict[str, int], path: str, title: str) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(PRETTY, [counts.get(e, 0) for e in EMOTIONS], color="#55A868")
    ax.set_ylabel("images")
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
