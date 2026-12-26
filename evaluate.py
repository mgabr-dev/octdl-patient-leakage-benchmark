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


def _round_nested(obj, ndigits: int):
    if isinstance(obj, dict):
        return {k: _round_nested(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), ndigits)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def row_normalize(cm: np.ndarray) -> np.ndarray:
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)


def compute_regime_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fold_results: list[dict],
    classes: list[str],
    split_description: str,
    elapsed_sec: float,
) -> dict:
    """Compute per-fold mean ± std, unbiased OOF metrics, overlap stats, and confusion matrices."""
    fold_accs = [f["test_accuracy"] for f in fold_results]
    fold_f1s = [f["test_macro_f1"] for f in fold_results]
    val_f1s = [f["val_macro_f1_best"] for f in fold_results]

    ov_tr_te = [f["train_test_patient_overlap"] for f in fold_results]
    ov_trval_te = [f["train_or_val_test_patient_overlap"] for f in fold_results]
    ov_tr_val = [f["train_val_patient_overlap"] for f in fold_results]
    ov_val_te = [f["val_test_patient_overlap"] for f in fold_results]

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
    cm_norm = row_normalize(cm_counts)

    return {
        "split_strategy": split_description,
        "elapsed_sec": round(float(elapsed_sec), 1),
        "per_fold": fold_results,
        "cv_summary": {
            "accuracy_mean": round(float(np.mean(fold_accs)), 4),
            "accuracy_std": round(float(np.std(fold_accs, ddof=1)), 4),
            "macro_f1_mean": round(float(np.mean(fold_f1s)), 4),
            "macro_f1_std": round(float(np.std(fold_f1s, ddof=1)), 4),
            "val_macro_f1_best_mean": round(float(np.mean(val_f1s)), 4),
            "val_macro_f1_best_std": round(float(np.std(val_f1s, ddof=1)), 4),
        },
        "leakage_summary": {
            "train_test_overlap_mean": round(float(np.mean(ov_tr_te)), 1),
            "train_test_overlap_std": round(float(np.std(ov_tr_te, ddof=1)), 1),
            "train_or_val_test_overlap_mean": round(float(np.mean(ov_trval_te)), 1),
            "train_or_val_test_overlap_std": round(float(np.std(ov_trval_te, ddof=1)), 1),
            "train_val_overlap_mean": round(float(np.mean(ov_tr_val)), 1),
            "val_test_overlap_mean": round(float(np.mean(ov_val_te)), 1),
            "max_train_or_val_test_overlap": int(max(ov_trval_te)),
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


def plot_single_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    title: str,
    output_path: Path,
    normalized: bool = False,
    counts_for_annotation: np.ndarray | None = None,
) -> None:
    """Save a 300 DPI confusion matrix heatmap with identical class ordering."""
    fig, ax = plt.subplots(figsize=(8.2, 6.8), constrained_layout=True)
    vmin, vmax = (0.0, 1.0) if normalized else (None, None)
    im = ax.imshow(cm, cmap="Blues", vmin=vmin, vmax=vmax)

    thresh = 0.5 if normalized else cm.max() / 2.0
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            if normalized:
                label = (
                    f"{val:.2f}\n({int(counts_for_annotation[i, j])})"
                    if counts_for_annotation is not None
                    else f"{val:.2f}"
                )
                fontsize = 9.0
            else:
                label = f"{int(val)}"
                fontsize = 10.5
            ax.text(j, i, label, ha="center", va="center", color="white" if val > thresh else "black", fontsize=fontsize)

    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right", fontsize=10)
    ax.set_yticks(range(len(classes)), classes, fontsize=10)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_title(title, fontsize=11.0, pad=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (Row-Normalized)" if normalized else "Image Count", fontsize=10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_side_by_side_normalized(
    left_cm: np.ndarray,
    right_cm: np.ndarray,
    classes: list[str],
    left_title: str,
    right_title: str,
    output_path: Path,
) -> None:
    """Save a 300 DPI 1x2 side-by-side row-normalized confusion matrix comparison (0.0-1.0 Blues)."""
    left_norm = row_normalize(left_cm)
    right_norm = row_normalize(right_cm)

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.7), constrained_layout=True)
    im = None
    for ax, norm_cm, raw_cm, title in (
        (axes[0], left_norm, left_cm, left_title),
        (axes[1], right_norm, right_cm, right_title),
    ):
        im = ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = norm_cm[i, j]
                cnt = int(raw_cm[i, j])
                ax.text(
                    j,
                    i,
                    f"{val:.2f}\n({cnt})",
                    ha="center",
                    va="center",
                    color="white" if val > 0.5 else "black",
                    fontsize=8.8,
                )
        ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right", fontsize=10)
        ax.set_yticks(range(len(classes)), classes, fontsize=10)
        ax.set_xlabel("Predicted label", fontsize=11)
        ax.set_ylabel("True label", fontsize=11)
        ax.set_title(title, fontsize=10.3, pad=10)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("Recall (Row-Normalized)", fontsize=10.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_metrics_and_patient_plots(metrics: dict, results_dir: Path) -> None:
    """Save metrics.json plus patient-level OOF counts and normalized confusion matrices."""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    classes = metrics["classes"]
    pat = metrics["patient_level"]
    cm_counts = np.array(pat["confusion_matrix_counts"], dtype=int)
    cm_norm = row_normalize(cm_counts)
    cv = pat["cv_summary"]
    oof = pat["oof_overall"]

    subtitle = (
        f"5-Fold Test CV: Acc {cv['accuracy_mean']:.3f} ± {cv['accuracy_std']:.3f} | "
        f"Macro-F1 {cv['macro_f1_mean']:.3f} ± {cv['macro_f1_std']:.3f}  "
        f"(OOF: Acc {oof['accuracy']:.3f}, Macro-F1 {oof['macro_f1']:.3f})"
    )
    plot_single_confusion_matrix(
        cm_counts,
        classes,
        title=f"OCTDL v2 Unbiased Patient-Level ResNet-18 — OOF Counts (N={oof['num_samples']})\n{subtitle}",
        output_path=results_dir / "confusion_matrix_v2_counts.png",
        normalized=False,
    )
    plot_single_confusion_matrix(
        cm_norm,
        classes,
        title=f"OCTDL v2 Unbiased Patient-Level ResNet-18 — Row-Normalized OOF Recall\n{subtitle}",
        output_path=results_dir / "confusion_matrix_v2_normalized.png",
        normalized=True,
        counts_for_annotation=cm_counts,
    )
