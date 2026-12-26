import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_oof_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fold_results: list[dict],
    classes: list[str],
    metadata: dict,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Aggregate per-fold and OOF metrics, full classification report, and confusion matrices."""
    fold_accs = [f["val_accuracy"] for f in fold_results]
    fold_f1s = [f["val_macro_f1"] for f in fold_results]

    label_ids = list(range(len(classes)))
    oof_acc = float(accuracy_score(y_true, y_pred))
    oof_macro_f1 = float(f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0))

    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm_counts = confusion_matrix(y_true, y_pred, labels=label_ids)
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_counts.astype(float), row_sums, out=np.zeros_like(cm_counts, dtype=float), where=row_sums != 0)

    metrics = {
        **metadata,
        "classes": classes,
        "per_fold": fold_results,
        "cv_summary": {
            "accuracy_mean": round(float(np.mean(fold_accs)), 4),
            "accuracy_std": round(float(np.std(fold_accs, ddof=1)), 4),
            "macro_f1_mean": round(float(np.mean(fold_f1s)), 4),
            "macro_f1_std": round(float(np.std(fold_f1s, ddof=1)), 4),
        },
        "oof_overall": {
            "num_samples": int(len(y_true)),
            "accuracy": round(oof_acc, 4),
            "macro_f1": round(oof_macro_f1, 4),
        },
        "classification_report": _round_nested(report, 4),
        "confusion_matrix_counts": cm_counts.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
    }
    return metrics, cm_counts, cm_norm


def _round_nested(obj, ndigits: int):
    if isinstance(obj, dict):
        return {k: _round_nested(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), ndigits)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    title: str,
    output_path: Path,
    normalized: bool = False,
    counts_for_annotation: np.ndarray | None = None,
) -> None:
    """Save a high-resolution confusion matrix heatmap matching exact class ordering."""
    fig, ax = plt.subplots(figsize=(8.2, 6.8), constrained_layout=True)
    vmax = 1.0 if normalized else None
    vmin = 0.0 if normalized else None
    im = ax.imshow(cm, cmap="Blues", vmin=vmin, vmax=vmax)

    thresh = (0.5 if normalized else cm.max() / 2.0)
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            if normalized:
                if counts_for_annotation is not None:
                    label = f"{val:.2f}\n({int(counts_for_annotation[i, j])})"
                else:
                    label = f"{val:.2f}"
                fontsize = 9.0
            else:
                label = f"{int(val)}"
                fontsize = 10.5
            color = "white" if val > thresh else "black"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=fontsize)

    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right", fontsize=10)
    ax.set_yticks(range(len(classes)), classes, fontsize=10)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_title(title, fontsize=11.5, pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (Row-Normalized)" if normalized else "Image Count", fontsize=10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_outputs(
    metrics: dict,
    cm_counts: np.ndarray,
    cm_norm: np.ndarray,
    classes: list[str],
    results_dir: Path,
) -> None:
    """Write metrics.json and both high-resolution OOF confusion matrix plots."""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cv = metrics["cv_summary"]
    oof = metrics["oof_overall"]
    subtitle = (
        f"5-Fold CV: Acc {cv['accuracy_mean']:.3f} ± {cv['accuracy_std']:.3f} | "
        f"Macro-F1 {cv['macro_f1_mean']:.3f} ± {cv['macro_f1_std']:.3f}  "
        f"(OOF: Acc {oof['accuracy']:.3f}, Macro-F1 {oof['macro_f1']:.3f})"
    )

    plot_confusion_matrix(
        cm_counts,
        classes,
        title=f"OCTDL v2 End-to-End ResNet-18 — Aggregated OOF Counts (N={oof['num_samples']})\n{subtitle}",
        output_path=results_dir / "confusion_matrix_v2_counts.png",
        normalized=False,
    )
    plot_confusion_matrix(
        cm_norm,
        classes,
        title=f"OCTDL v2 End-to-End ResNet-18 — Row-Normalized OOF Recall\n{subtitle}",
        output_path=results_dir / "confusion_matrix_v2_normalized.png",
        normalized=True,
        counts_for_annotation=cm_counts,
    )
