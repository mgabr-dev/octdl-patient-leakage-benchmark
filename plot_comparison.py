import json
from pathlib import Path

import matplotlib.pyplot as plt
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


def plot_multi_seed_leakage_gap(summary: dict, output_path: Path) -> None:
    """Plot 10-seed paired Image-Level vs. Patient-Level OOF Macro-F1 (7-class and 6-class ex-RAO)."""
    per_seed = summary["per_seed"]
    ps = summary["paired_summary"]

    panels = [
        (
            "All 7 Classes (incl. RAO)",
            [r["image_oof_macro_f1_7class"] for r in per_seed],
            [r["patient_oof_macro_f1_7class"] for r in per_seed],
            ps["oof_macro_f1_7class"],
        ),
        (
            "6 Classes Excluding RAO",
            [r["image_oof_macro_f1_6class_ex_rao"] for r in per_seed],
            [r["patient_oof_macro_f1_6class_ex_rao"] for r in per_seed],
            ps["oof_macro_f1_6class_ex_rao"],
        ),
    ]

    all_vals = [v for _, im_v, pa_v, _ in panels for v in (im_v + pa_v)]
    y_min = max(0.0, min(all_vals) - 0.025)
    y_max = min(1.0, max(all_vals) + 0.035)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), sharey=True, constrained_layout=True)
    x_img, x_pat = 0.0, 1.0

    for ax, (panel_title, im_vals, pa_vals, stats) in zip(axes, panels):
        # Individual paired seed slopes
        for idx, (im_v, pa_v) in enumerate(zip(im_vals, pa_vals)):
            is_inflated = im_v > pa_v
            line_color = "#2b6cb0" if is_inflated else "#c53030"
            ax.plot([x_img, x_pat], [im_v, pa_v], color=line_color, alpha=0.45, linewidth=1.5, zorder=2)
            ax.scatter([x_img], [im_v], color="#2b6cb0", s=40, alpha=0.75, zorder=3)
            ax.scatter([x_pat], [pa_v], color="#1a365d", s=40, alpha=0.75, zorder=3)

        # Min-max whiskers & bold mean markers for each regime
        for x_pos, vals, mean_v, color in (
            (x_img - 0.14, im_vals, stats["image_mean"], "#2b6cb0"),
            (x_pat + 0.14, pa_vals, stats["patient_mean"], "#1a365d"),
        ):
            v_lo, v_hi = min(vals), max(vals)
            ax.plot([x_pos, x_pos], [v_lo, v_hi], color=color, linewidth=2.2, zorder=4)
            ax.plot([x_pos - 0.04, x_pos + 0.04], [v_lo, v_lo], color=color, linewidth=2.0, zorder=4)
            ax.plot([x_pos - 0.04, x_pos + 0.04], [v_hi, v_hi], color=color, linewidth=2.0, zorder=4)
            ax.scatter([x_pos], [mean_v], color=color, edgecolor="white", s=95, linewidth=1.2, zorder=5)

        # Mean-to-mean dashed reference connector
        ax.plot(
            [x_img, x_pat],
            [stats["image_mean"], stats["patient_mean"]],
            color="#111111",
            linestyle="--",
            linewidth=2.0,
            zorder=4,
            label="10-seed mean",
        )

        mean_gap_pp = stats["mean_gap_image_minus_patient"] * 100.0
        min_gap_pp = stats["min_gap_image_minus_patient"] * 100.0
        max_gap_pp = stats["max_gap_image_minus_patient"] * 100.0
        wins = stats["seeds_image_gt_patient"]
        n_seeds = stats["num_seeds"]

        info_text = (
            f"Image mean:   {stats['image_mean']:.4f}  (range {stats['image_min']:.4f}–{stats['image_max']:.4f})\n"
            f"Patient mean: {stats['patient_mean']:.4f}  (range {stats['patient_min']:.4f}–{stats['patient_max']:.4f})\n"
            f"Mean gap (Img − Pat): {mean_gap_pp:+.2f} pp  (range {min_gap_pp:+.2f} to {max_gap_pp:+.2f} pp)\n"
            f"Image > Patient: {wins}/{n_seeds} seeds"
        )
        ax.text(
            0.5,
            0.03,
            info_text,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.8,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f7fafc", "edgecolor": "#cbd5e0", "alpha": 0.95},
            zorder=6,
        )

        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(y_min - 0.055, y_max)
        ax.set_xticks([x_img, x_pat], ["Image-Level\n(Leaky)", "Patient-Level\n(Unbiased)"], fontsize=10.5)
        ax.set_title(panel_title, fontsize=11.5, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Aggregated OOF Macro-F1 (N = 2,064)", fontsize=11)
    fig.suptitle(
        "10-Seed Paired Leakage Gap (Seeds 1–10): Image-Level vs. Patient-Level 3-Way 5-Fold OOF Macro-F1\n"
        "Blue lines: Image > Patient | Red lines: Patient ≥ Image | Side bars: 10-seed mean & min–max range",
        fontsize=11.5,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    results_dir = Path("results")
    v1_path = results_dir / "v1_results.json"
    v2_path = results_dir / "metrics.json"
    ms_path = results_dir / "multi_seed_summary.json"

    for p in (v1_path, v2_path, ms_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required metrics file: {p}")

    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    ms = json.loads(ms_path.read_text(encoding="utf-8"))

    classes = v2["classes"]
    assert classes == v1["classes"], f"Class order mismatch: {classes} vs {v1['classes']}"
    assert classes == ms["classes"], f"Class order mismatch: {classes} vs {ms['classes']}"

    cm_v1 = np.array(v1["patient_level_split"]["confusion_matrix"], dtype=int)
    pat = v2["patient_level"]
    img = v2["image_level"]
    cm_pat = np.array(pat["confusion_matrix_counts"], dtype=int)
    cm_img = np.array(img["confusion_matrix_counts"], dtype=int)

    # Verify archived v1 confusion matrix matches v1 summary metrics
    v1_cls = metrics_from_cm(cm_v1, classes)
    v1_macro_f1 = float(np.mean([v1_cls[c]["f1"] for c in classes]))
    v1_acc = float(np.trace(cm_v1) / cm_v1.sum())
    assert abs(round(v1_macro_f1, 4) - v1["patient_level_split"]["macro_f1"]) < 1e-4
    assert abs(round(v1_acc, 4) - v1["patient_level_split"]["accuracy"]) < 1e-4

    # 1. Seed-42 patient-level OOF counts & row-normalized recall plots
    pat_cv, pat_oof = pat["cv_summary"], pat["oof_overall"]
    pat_sub = (
        f"Seed 42 | 5-Fold Test CV: Acc {pat_cv['accuracy_mean']:.3f} ± {pat_cv['accuracy_std']:.3f} | "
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

    # 2. Seed-42 side-by-side: v2 Image-Level (Leaky) vs. v2 Patient-Level (Unbiased) OOF
    img_cv, img_oof, img_lk = img["cv_summary"], img["oof_overall"], img["leakage_summary"]
    plot_side_by_side_normalized(
        left_cm=cm_img,
        right_cm=cm_pat,
        classes=classes,
        left_title=(
            f"v2 Image-Level Split (Leaky, Seed 42 OOF, N={img_oof['num_samples']})\n"
            f"OOF Acc: {img_oof['accuracy']:.3f} | OOF Macro-F1: {img_oof['macro_f1']:.3f} | "
            f"Shared pts/fold: {img_lk['train_or_val_test_overlap_mean']:.1f}"
        ),
        right_title=(
            f"v2 Patient-Level Split (Unbiased, Seed 42 OOF, N={pat_oof['num_samples']})\n"
            f"OOF Acc: {pat_oof['accuracy']:.3f} | OOF Macro-F1: {pat_oof['macro_f1']:.3f} | "
            f"Shared pts/fold: 0"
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
            f"Patient-Level OOF (Seed 42, N={pat_oof['num_samples']}) | "
            f"Acc: {pat_oof['accuracy']:.3f} | OOF Macro-F1: {pat_oof['macro_f1']:.3f}"
        ),
        output_path=results_dir / "confusion_matrix_v1_vs_v2.png",
    )

    # 4. 10-Seed Paired Leakage Gap Figure (7-class & 6-class ex-RAO, strictly descriptive)
    plot_multi_seed_leakage_gap(ms, output_path=results_dir / "multi_seed_leakage_gap.png")

    print("Saved all 5 high-resolution figures cleanly into results/.")


if __name__ == "__main__":
    main()
