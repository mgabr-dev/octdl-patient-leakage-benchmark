import json
from pathlib import Path

import numpy as np

from evaluate import plot_side_by_side_normalized, plot_single_confusion_matrix, row_normalize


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


def main() -> None:
    results_dir = Path("results")
    v1_path = results_dir / "v1_results.json"
    v2_path = results_dir / "metrics.json"

    if not v1_path.is_file():
        raise FileNotFoundError(f"Missing archived v1 metrics at {v1_path}")
    if not v2_path.is_file():
        raise FileNotFoundError(f"Missing v2 metrics at {v2_path}. Run train.py first.")

    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))

    classes = v2["classes"]
    assert classes == v1["classes"], f"Class order mismatch: {classes} vs {v1['classes']}"

    cm_v1 = np.array(v1["patient_level_split"]["confusion_matrix"], dtype=int)
    pat = v2["patient_level"]
    img = v2["image_level"]
    cm_pat = np.array(pat["confusion_matrix_counts"], dtype=int)
    cm_img = np.array(img["confusion_matrix_counts"], dtype=int)

    # Verify v1 confusion matrix matches archived summary metrics
    v1_cls = metrics_from_cm(cm_v1, classes)
    v1_macro_f1 = float(np.mean([v1_cls[c]["f1"] for c in classes]))
    v1_acc = float(np.trace(cm_v1) / cm_v1.sum())
    assert abs(round(v1_macro_f1, 4) - v1["patient_level_split"]["macro_f1"]) < 1e-4
    assert abs(round(v1_acc, 4) - v1["patient_level_split"]["accuracy"]) < 1e-4

    # 1. Regenerate v2 patient-level OOF counts and row-normalized plots
    pat_cv, pat_oof = pat["cv_summary"], pat["oof_overall"]
    pat_sub = (
        f"5-Fold Test CV: Acc {pat_cv['accuracy_mean']:.3f} ± {pat_cv['accuracy_std']:.3f} | "
        f"Macro-F1 {pat_cv['macro_f1_mean']:.3f} ± {pat_cv['macro_f1_std']:.3f}  "
        f"(OOF: Acc {pat_oof['accuracy']:.3f}, Macro-F1 {pat_oof['macro_f1']:.3f})"
    )
    plot_single_confusion_matrix(
        cm_pat,
        classes,
        title=f"OCTDL v2 Unbiased Patient-Level ResNet-18 — OOF Counts (N={pat_oof['num_samples']})\n{pat_sub}",
        output_path=results_dir / "confusion_matrix_v2_counts.png",
        normalized=False,
    )
    plot_single_confusion_matrix(
        row_normalize(cm_pat),
        classes,
        title=f"OCTDL v2 Unbiased Patient-Level ResNet-18 — Row-Normalized OOF Recall\n{pat_sub}",
        output_path=results_dir / "confusion_matrix_v2_normalized.png",
        normalized=True,
        counts_for_annotation=cm_pat,
    )

    # 2. Side-by-side: v2 Image-Level (Leaky) vs. v2 Patient-Level (Unbiased) OOF
    img_cv, img_oof, img_lk = img["cv_summary"], img["oof_overall"], img["leakage_summary"]
    plot_side_by_side_normalized(
        left_cm=cm_img,
        right_cm=cm_pat,
        classes=classes,
        left_title=(
            f"v2 Image-Level Split (Leaky, 5-Fold OOF, N={img_oof['num_samples']})\n"
            f"Test CV: Acc {img_cv['accuracy_mean']:.3f} ± {img_cv['accuracy_std']:.3f} | "
            f"Macro-F1 {img_cv['macro_f1_mean']:.3f} ± {img_cv['macro_f1_std']:.3f} "
            f"(OOF: {img_oof['macro_f1']:.3f}) | Shared pts/fold: {img_lk['train_or_val_test_overlap_mean']:.1f}"
        ),
        right_title=(
            f"v2 Patient-Level Split (Unbiased, 5-Fold OOF, N={pat_oof['num_samples']})\n"
            f"Test CV: Acc {pat_cv['accuracy_mean']:.3f} ± {pat_cv['accuracy_std']:.3f} | "
            f"Macro-F1 {pat_cv['macro_f1_mean']:.3f} ± {pat_cv['macro_f1_std']:.3f} "
            f"(OOF: {pat_oof['macro_f1']:.3f}) | Shared pts/fold: 0"
        ),
        output_path=results_dir / "confusion_matrix_v2_image_vs_patient.png",
    )

    # 3. Side-by-side: v1 Patient-Level Frozen Baseline vs. v2 Patient-Level Unbiased End-to-End OOF
    plot_side_by_side_normalized(
        left_cm=cm_v1,
        right_cm=cm_pat,
        classes=classes,
        left_title=(
            f"v1: Frozen ResNet-18 + Logistic Regression\n"
            f"Single Patient-Level Split (N={int(cm_v1.sum())}) | "
            f"Acc: {v1['patient_level_split']['accuracy']:.3f} | Macro-F1: {v1['patient_level_split']['macro_f1']:.3f}"
        ),
        right_title=(
            f"v2: End-to-End Fine-Tuned ResNet-18 (Unbiased 3/1/1 5-Fold CV)\n"
            f"Patient-Level OOF (N={pat_oof['num_samples']}) | "
            f"Acc: {pat_oof['accuracy']:.3f} | OOF Macro-F1: {pat_oof['macro_f1']:.3f} "
            f"(CV: {pat_cv['macro_f1_mean']:.3f} ± {pat_cv['macro_f1_std']:.3f})"
        ),
        output_path=results_dir / "confusion_matrix_v1_vs_v2.png",
    )

    # Print exact comparison tables for documentation verification
    print("=== TABLE 1: v2 Image-Level (Leaky) vs. v2 Patient-Level (Unbiased) ===")
    print(f"{'Class':<6} {'Img_F1':>7} {'Pat_F1':>7} {'dF1(pp)':>9} | {'Img_Rec':>7} {'Pat_Rec':>7} {'Support':>7}")
    for c in classes:
        im_r = img["classification_report"][c]
        pa_r = pat["classification_report"][c]
        print(
            f"{c:<6} {im_r['f1-score']:7.4f} {pa_r['f1-score']:7.4f} {(pa_r['f1-score'] - im_r['f1-score']) * 100:+8.2f} | "
            f"{im_r['recall']:7.4f} {pa_r['recall']:7.4f} {int(pa_r['support']):7d}"
        )

    print("\n=== TABLE 2: v1 Patient-Level (Frozen) vs. v2 Patient-Level (Unbiased End-to-End) ===")
    print(f"{'Class':<6} {'v1_F1':>7} {'v2_F1':>7} {'dF1(pp)':>9} | {'v1_n':>4} {'v2_n':>5}")
    for c in classes:
        f1_1 = v1_cls[c]["f1"]
        f1_2 = pat["classification_report"][c]["f1-score"]
        print(
            f"{c:<6} {f1_1:7.4f} {f1_2:7.4f} {(f1_2 - f1_1) * 100:+8.2f} | "
            f"{v1_cls[c]['support']:4d} {int(pat['classification_report'][c]['support']):5d}"
        )

    print("\nSaved all 4 high-resolution plots to results/.")


if __name__ == "__main__":
    main()
