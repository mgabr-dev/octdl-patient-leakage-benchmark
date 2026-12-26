import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def metrics_from_cm(cm: np.ndarray, classes: list[str]) -> dict[str, dict[str, float]]:
    """Compute exact per-class precision, recall, F1, and support from a confusion matrix."""
    out: dict[str, dict[str, float]] = {}
    for i, cls in enumerate(classes):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        out[cls] = {"precision": prec, "recall": rec, "f1": f1, "support": support}
    return out


def row_normalize(cm: np.ndarray) -> np.ndarray:
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)


def main() -> None:
    v2_dir = Path(__file__).resolve().parent
    v1_path = v2_dir.parent / "results.json"
    v2_path = v2_dir / "results" / "metrics.json"
    out_path = v2_dir / "results" / "confusion_matrix_v1_vs_v2.png"

    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))

    classes = v1["classes"]
    assert classes == v2["classes"], f"Class order mismatch: {classes} vs {v2['classes']}"

    cm_v1 = np.array(v1["patient_level_split"]["confusion_matrix"], dtype=int)
    cm_v2 = np.array(v2["confusion_matrix_counts"], dtype=int)
    norm_v1 = row_normalize(cm_v1)
    norm_v2 = row_normalize(cm_v2)

    v1_cls = metrics_from_cm(cm_v1, classes)
    v1_macro_f1 = float(np.mean([v1_cls[c]["f1"] for c in classes]))
    v1_acc = float(np.trace(cm_v1) / cm_v1.sum())
    assert abs(round(v1_macro_f1, 4) - v1["patient_level_split"]["macro_f1"]) < 1e-4
    assert abs(round(v1_acc, 4) - v1["patient_level_split"]["accuracy"]) < 1e-4

    print("Exact v1 (Patient-Level Split) vs v2 (5-Fold OOF) Per-Class Comparison:")
    print(f"{'Class':<6} {'v1_F1':>7} {'v2_F1':>7} {'dF1(pp)':>9} | {'v1_Rec(n)':>12} {'v2_Rec(n)':>13}")
    for c in classes:
        f1_1 = v1_cls[c]["f1"]
        f1_2 = v2["classification_report"][c]["f1-score"]
        r1 = v1_cls[c]["recall"]
        r2 = v2["classification_report"][c]["recall"]
        n1 = v1_cls[c]["support"]
        n2 = int(v2["classification_report"][c]["support"])
        print(f"{c:<6} {f1_1:7.4f} {f1_2:7.4f} {(f1_2 - f1_1) * 100:+8.2f} | {r1:6.4f} ({n1:3d}) {r2:6.4f} ({n2:4d})")

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.6), constrained_layout=True)
    panels = [
        (
            axes[0],
            norm_v1,
            cm_v1,
            f"v1: Frozen ResNet-18 + Logistic Regression\n"
            f"Single Patient-Level Split (N={int(cm_v1.sum())}) | "
            f"Acc: {v1['patient_level_split']['accuracy']:.3f} | Macro-F1: {v1['patient_level_split']['macro_f1']:.3f}",
        ),
        (
            axes[1],
            norm_v2,
            cm_v2,
            f"v2: End-to-End Fine-Tuned ResNet-18 (5-Fold CV)\n"
            f"Aggregated OOF (N={int(cm_v2.sum())}) | "
            f"Acc: {v2['oof_overall']['accuracy']:.3f} | OOF Macro-F1: {v2['oof_overall']['macro_f1']:.3f} "
            f"(CV: {v2['cv_summary']['macro_f1_mean']:.3f} ± {v2['cv_summary']['macro_f1_std']:.3f})",
        ),
    ]

    im = None
    for ax, norm_cm, raw_cm, title in panels:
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
        ax.set_title(title, fontsize=10.5, pad=10)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("Recall (Row-Normalized)", fontsize=10.5)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved side-by-side comparison to {out_path}")


if __name__ == "__main__":
    main()
