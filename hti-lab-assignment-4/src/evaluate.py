"""Metrics and figures shared by both approaches."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)

from dataset import EMOTIONS

PALETTE = {"facs": "#2F6F9F", "dl": "#B4553C", "grid": "#D8D8D8", "ink": "#1F2328"}


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """Headline + per-class metrics for one approach."""
    report = classification_report(
        y_true, y_pred, labels=EMOTIONS, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=EMOTIONS)
    return {
        "accuracy": float(report["accuracy"]),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=EMOTIONS)),
        "macro": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1": float(report["macro avg"]["f1-score"]),
        },
        "weighted": {
            "precision": float(report["weighted avg"]["precision"]),
            "recall": float(report["weighted avg"]["recall"]),
            "f1": float(report["weighted avg"]["f1-score"]),
        },
        "per_class": {
            e: {
                "precision": float(report[e]["precision"]),
                "recall": float(report[e]["recall"]),
                "f1": float(report[e]["f1-score"]),
                "support": int(report[e]["support"]),
            }
            for e in EMOTIONS
        },
        "confusion_matrix": cm.tolist(),
    }


def _style(ax) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(PALETTE["grid"])
    ax.tick_params(colors=PALETTE["ink"], length=3)


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: str, cmap: str) -> None:
    """Row-normalised confusion matrix, annotated with counts and recall."""
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=200)
    im = ax.imshow(norm, cmap=cmap, vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(EMOTIONS)))
    ax.set_yticks(range(len(EMOTIONS)))
    ax.set_xticklabels([e.capitalize() for e in EMOTIONS], rotation=40, ha="right")
    ax.set_yticklabels([e.capitalize() for e in EMOTIONS])
    ax.set_xlabel("Predicted", labelpad=8)
    ax.set_ylabel("True (CK+ label)", labelpad=8)
    ax.set_title(title, pad=12, fontsize=11.5, fontweight="bold")

    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            if row_sums[i, 0] == 0:
                continue
            colour = "white" if norm[i, j] > 0.55 else PALETTE["ink"]
            ax.text(
                j, i, f"{int(cm[i, j])}\n{norm[i, j] * 100:.0f}%",
                ha="center", va="center", fontsize=7.5, color=colour, linespacing=1.25,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction of true class", fontsize=9)
    cbar.outline.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(EMOTIONS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(EMOTIONS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(metrics: dict[str, dict], out_path: str) -> None:
    """Side-by-side per-class F1 for both approaches."""
    x = np.arange(len(EMOTIONS))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 3.9), dpi=200)
    for offset, (key, label, colour) in enumerate(
        [("facs", "FACS (AU rules)", PALETTE["facs"]),
         ("dl", "Deep CNN (FER-2013)", PALETTE["dl"])]
    ):
        vals = [metrics[key]["per_class"][e]["f1"] for e in EMOTIONS]
        bars = ax.bar(
            x + (offset - 0.5) * width, vals, width, label=label,
            color=colour, edgecolor="white", linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7, color=PALETTE["ink"],
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{e.capitalize()}\n(n={metrics['facs']['per_class'][e]['support']})"
         for e in EMOTIONS],
        fontsize=8.5,
    )
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1 on the CK+ test set", fontsize=11.5,
                 fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.7)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_headline_comparison(metrics: dict[str, dict], baseline: float,
                             out_path: str) -> None:
    """Grouped bars over the four headline aggregate metrics."""
    names = ["Accuracy", "Balanced\naccuracy", "Macro F1", "Weighted F1"]
    keys = [("accuracy",), ("balanced_accuracy",), ("macro", "f1"),
            ("weighted", "f1")]

    def get(m: dict, path: tuple[str, ...]) -> float:
        for p in path:
            m = m[p]
        return float(m)

    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 3.7), dpi=200)
    for offset, (key, label, colour) in enumerate(
        [("facs", "FACS (AU rules)", PALETTE["facs"]),
         ("dl", "Deep CNN (FER-2013)", PALETTE["dl"])]
    ):
        vals = [get(metrics[key], p) for p in keys]
        bars = ax.bar(x + (offset - 0.5) * width, vals, width, label=label,
                      color=colour, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7.5, color=PALETTE["ink"])

    ax.axhline(baseline, color="#6B7280", linestyle="--", linewidth=1.1)
    # Sits in the clear band between the baseline line and the shorter bars.
    ax.text(1.98, baseline - 0.028,
            f"always-predict-Neutral baseline ({baseline:.3f})",
            ha="center", va="top", fontsize=7.5, color="#6B7280")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Headline metrics, CK+ (902 images, 7 classes)",
                 fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.7)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sweep(sweep: list[dict], out_path: str) -> None:
    """FACS sensitivity to the AU activation threshold."""
    taus = [s["tau_au"] for s in sweep]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    for field, label, colour, marker in [
        ("accuracy", "Accuracy", PALETTE["facs"], "o"),
        ("balanced_accuracy", "Balanced accuracy", "#7A9E3F", "s"),
        ("macro_f1", "Macro F1", "#B4553C", "^"),
    ]:
        ax.plot(taus, [s[field] for s in sweep], marker=marker, markersize=4,
                linewidth=1.6, color=colour, label=label)
    ax.axvline(0.30, color="#6B7280", linestyle="--", linewidth=1.0)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.04 * (hi - lo), hi)
    lo, hi = ax.get_ylim()
    ax.text(0.307, lo + 0.02 * (hi - lo),
            r"reported operating point $\tau_{AU}=0.30$",
            fontsize=7.5, color="#6B7280", va="bottom")
    ax.set_xlabel(r"AU activation threshold $\tau_{AU}$")
    ax.set_ylabel("Score")
    ax.set_title("FACS approach: sensitivity to the AU activation threshold",
                 fontsize=11, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=9)
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.7)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_au_intensity_profile(au_matrix: np.ndarray, aus: list[int],
                              labels: list[str], out_path: str) -> None:
    """Mean AU intensity per true emotion -- the interpretability payoff."""
    from facs_approach import AU_NAMES

    grid = np.zeros((len(EMOTIONS), len(aus)))
    for i, emotion in enumerate(EMOTIONS):
        rows = [k for k, lab in enumerate(labels) if lab == emotion]
        if rows:
            grid[i] = au_matrix[rows].mean(axis=0)

    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=200)
    im = ax.imshow(grid, cmap="BuPu", vmin=0.0, vmax=max(0.6, grid.max()))
    ax.set_xticks(range(len(aus)))
    ax.set_xticklabels([f"AU{a}\n{AU_NAMES[a].split()[0]}" for a in aus], fontsize=7.5)
    ax.set_yticks(range(len(EMOTIONS)))
    ax.set_yticklabels([e.capitalize() for e in EMOTIONS], fontsize=9)
    ax.set_title("Mean detected AU intensity per CK+ emotion class",
                 fontsize=11, fontweight="bold", pad=10)
    for i in range(len(EMOTIONS)):
        for j in range(len(aus)):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                    fontsize=6.5,
                    color="white" if grid[i, j] > 0.55 * grid.max() else PALETTE["ink"])
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Mean intensity", fontsize=9)
    cbar.outline.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
