import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from dataset import load_octdl_dataframe, preload_resized_images
from train import execute_single_seed


def is_valid_seed_file(path: Path, expected_seed: int, expected_samples: int = 2064) -> bool:
    """Return True if a completed per-seed metrics JSON already exists and is valid."""
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (
            data.get("seed") == expected_seed
            and data.get("patient_level", {}).get("oof_overall", {}).get("num_samples") == expected_samples
            and data.get("image_level", {}).get("oof_overall", {}).get("num_samples") == expected_samples
        )
    except Exception:
        return False


def macro_f1_subset(report: dict, subset_classes: list[str]) -> float:
    return float(np.mean([report[c]["f1-score"] for c in subset_classes]))


def summarize_paired_metric(img_vals: list[float], pat_vals: list[float], ndigits: int = 4) -> dict:
    """Compute strictly descriptive paired summary statistics (NO p-values)."""
    img_arr = np.asarray(img_vals, dtype=float)
    pat_arr = np.asarray(pat_vals, dtype=float)
    gaps = img_arr - pat_arr  # positive => image-level (leaky) exceeds patient-level (unbiased)

    return {
        "image_mean": round(float(np.mean(img_arr)), ndigits),
        "image_min": round(float(np.min(img_arr)), ndigits),
        "image_max": round(float(np.max(img_arr)), ndigits),
        "patient_mean": round(float(np.mean(pat_arr)), ndigits),
        "patient_min": round(float(np.min(pat_arr)), ndigits),
        "patient_max": round(float(np.max(pat_arr)), ndigits),
        "mean_gap_image_minus_patient": round(float(np.mean(gaps)), ndigits),
        "min_gap_image_minus_patient": round(float(np.min(gaps)), ndigits),
        "max_gap_image_minus_patient": round(float(np.max(gaps)), ndigits),
        "seeds_image_gt_patient": int(np.sum(gaps > 1e-12)),
        "seeds_patient_gt_image": int(np.sum(gaps < -1e-12)),
        "seeds_tied": int(np.sum(np.abs(gaps) <= 1e-12)),
        "num_seeds": int(len(gaps)),
    }


def build_multi_seed_summary(seed_metrics: list[dict], seed42_path: Path, total_elapsed_sec: float) -> dict:
    classes = seed_metrics[0]["classes"]
    classes_ex_rao = [c for c in classes if c != "RAO"]
    rao_idx = classes.index("RAO")

    per_seed_rows: list[dict] = []
    img_accs, pat_accs = [], []
    img_f1_7, pat_f1_7 = [], []
    img_f1_6, pat_f1_6 = [], []
    img_rao_cnt, pat_rao_cnt = [], []
    per_class_img: dict[str, list[float]] = {c: [] for c in classes}
    per_class_pat: dict[str, list[float]] = {c: [] for c in classes}

    pat_val_minus_test_all_folds: list[float] = []
    img_val_minus_test_all_folds: list[float] = []
    img_tr_te_overlaps: list[float] = []
    img_trval_te_overlaps: list[float] = []

    cm_pat_sum = np.zeros((len(classes), len(classes)), dtype=int)
    cm_img_sum = np.zeros((len(classes), len(classes)), dtype=int)

    for m in seed_metrics:
        s = int(m["seed"])
        im = m["image_level"]
        pa = m["patient_level"]

        im_acc = float(im["oof_overall"]["accuracy"])
        pa_acc = float(pa["oof_overall"]["accuracy"])
        im_f7 = float(im["oof_overall"]["macro_f1"])
        pa_f7 = float(pa["oof_overall"]["macro_f1"])
        im_f6 = macro_f1_subset(im["classification_report"], classes_ex_rao)
        pa_f6 = macro_f1_subset(pa["classification_report"], classes_ex_rao)

        im_cm = np.asarray(im["confusion_matrix_counts"], dtype=int)
        pa_cm = np.asarray(pa["confusion_matrix_counts"], dtype=int)
        cm_img_sum += im_cm
        cm_pat_sum += pa_cm

        im_rao = int(im_cm[rao_idx, rao_idx])
        pa_rao = int(pa_cm[rao_idx, rao_idx])

        img_accs.append(im_acc)
        pat_accs.append(pa_acc)
        img_f1_7.append(im_f7)
        pat_f1_7.append(pa_f7)
        img_f1_6.append(im_f6)
        pat_f1_6.append(pa_f6)
        img_rao_cnt.append(im_rao)
        pat_rao_cnt.append(pa_rao)

        cls_row = {}
        for c in classes:
            f_im = float(im["classification_report"][c]["f1-score"])
            f_pa = float(pa["classification_report"][c]["f1-score"])
            per_class_img[c].append(f_im)
            per_class_pat[c].append(f_pa)
            cls_row[c] = {
                "image_f1": round(f_im, 4),
                "patient_f1": round(f_pa, 4),
                "gap_image_minus_patient": round(f_im - f_pa, 4),
            }

        for f in pa["per_fold"]:
            pat_val_minus_test_all_folds.append(round(float(f["val_macro_f1_best"] - f["test_macro_f1"]), 4))
        for f in im["per_fold"]:
            img_val_minus_test_all_folds.append(round(float(f["val_macro_f1_best"] - f["test_macro_f1"]), 4))
            img_tr_te_overlaps.append(float(f["train_test_patient_overlap"]))
            img_trval_te_overlaps.append(float(f["train_or_val_test_patient_overlap"]))

        per_seed_rows.append(
            {
                "seed": s,
                "elapsed_sec": m.get("total_elapsed_sec"),
                "image_oof_accuracy": round(im_acc, 4),
                "patient_oof_accuracy": round(pa_acc, 4),
                "gap_accuracy_image_minus_patient": round(im_acc - pa_acc, 4),
                "image_oof_macro_f1_7class": round(im_f7, 4),
                "patient_oof_macro_f1_7class": round(pa_f7, 4),
                "gap_macro_f1_7class_image_minus_patient": round(im_f7 - pa_f7, 4),
                "image_oof_macro_f1_6class_ex_rao": round(im_f6, 4),
                "patient_oof_macro_f1_6class_ex_rao": round(pa_f6, 4),
                "gap_macro_f1_6class_ex_rao_image_minus_patient": round(im_f6 - pa_f6, 4),
                "image_rao_correct_out_of_22": im_rao,
                "patient_rao_correct_out_of_22": pa_rao,
                "gap_rao_correct_image_minus_patient": im_rao - pa_rao,
                "image_train_or_val_test_overlap_mean": im["leakage_summary"]["train_or_val_test_overlap_mean"],
                "per_class_f1": cls_row,
            }
        )

    seed42_ref = None
    if seed42_path.is_file():
        s42 = json.loads(seed42_path.read_text(encoding="utf-8"))
        im42, pa42 = s42["image_level"], s42["patient_level"]
        im42_cm = np.asarray(im42["confusion_matrix_counts"], dtype=int)
        pa42_cm = np.asarray(pa42["confusion_matrix_counts"], dtype=int)
        s42_val_gaps = [round(float(f["val_macro_f1_best"] - f["test_macro_f1"]), 4) for f in pa42["per_fold"]]
        seed42_ref = {
            "seed": 42,
            "image_oof_accuracy": im42["oof_overall"]["accuracy"],
            "patient_oof_accuracy": pa42["oof_overall"]["accuracy"],
            "image_oof_macro_f1_7class": im42["oof_overall"]["macro_f1"],
            "patient_oof_macro_f1_7class": pa42["oof_overall"]["macro_f1"],
            "image_oof_macro_f1_6class_ex_rao": round(macro_f1_subset(im42["classification_report"], classes_ex_rao), 4),
            "patient_oof_macro_f1_6class_ex_rao": round(macro_f1_subset(pa42["classification_report"], classes_ex_rao), 4),
            "image_rao_correct_out_of_22": int(im42_cm[rao_idx, rao_idx]),
            "patient_rao_correct_out_of_22": int(pa42_cm[rao_idx, rao_idx]),
            "patient_val_minus_test_macro_f1_per_fold": s42_val_gaps,
            "patient_val_minus_test_macro_f1_mean": round(float(np.mean(s42_val_gaps)), 4),
            "patient_val_minus_test_macro_f1_min": round(float(np.min(s42_val_gaps)), 4),
            "patient_val_minus_test_macro_f1_max": round(float(np.max(s42_val_gaps)), 4),
        }

    return {
        "note": (
            "Descriptive paired statistics across 10 seeds reusing the same 820 OCTDL patients. "
            "No p-values are computed because repeated splits on the same cohort are not independent samples."
        ),
        "seeds": [int(m["seed"]) for m in seed_metrics],
        "num_seeds": len(seed_metrics),
        "device": seed_metrics[0]["device"],
        "gpu_name": seed_metrics[0]["gpu_name"],
        "amp_enabled": seed_metrics[0]["amp_enabled"],
        "total_multi_seed_elapsed_sec": round(float(total_elapsed_sec), 1),
        "classes": classes,
        "classes_ex_rao": classes_ex_rao,
        "leakage_overlap_across_50_image_folds": {
            "train_test_overlap_mean": round(float(np.mean(img_tr_te_overlaps)), 1),
            "train_test_overlap_min": int(min(img_tr_te_overlaps)),
            "train_test_overlap_max": int(max(img_tr_te_overlaps)),
            "train_or_val_test_overlap_mean": round(float(np.mean(img_trval_te_overlaps)), 1),
            "train_or_val_test_overlap_min": int(min(img_trval_te_overlaps)),
            "train_or_val_test_overlap_max": int(max(img_trval_te_overlaps)),
        },
        "paired_summary": {
            "oof_accuracy": summarize_paired_metric(img_accs, pat_accs, ndigits=4),
            "oof_macro_f1_7class": summarize_paired_metric(img_f1_7, pat_f1_7, ndigits=4),
            "oof_macro_f1_6class_ex_rao": summarize_paired_metric(img_f1_6, pat_f1_6, ndigits=4),
            "rao_correct_out_of_22": summarize_paired_metric(img_rao_cnt, pat_rao_cnt, ndigits=2),
            "per_class_oof_f1": {
                c: summarize_paired_metric(per_class_img[c], per_class_pat[c], ndigits=4)
                for c in classes
            },
        },
        "early_stopping_selection_gap_across_50_folds": {
            "patient_level_val_minus_test_macro_f1_mean": round(float(np.mean(pat_val_minus_test_all_folds)), 4),
            "patient_level_val_minus_test_macro_f1_min": round(float(np.min(pat_val_minus_test_all_folds)), 4),
            "patient_level_val_minus_test_macro_f1_max": round(float(np.max(pat_val_minus_test_all_folds)), 4),
            "image_level_val_minus_test_macro_f1_mean": round(float(np.mean(img_val_minus_test_all_folds)), 4),
            "image_level_val_minus_test_macro_f1_min": round(float(np.min(img_val_minus_test_all_folds)), 4),
            "image_level_val_minus_test_macro_f1_max": round(float(np.max(img_val_minus_test_all_folds)), 4),
        },
        "seed42_reference": seed42_ref,
        "per_seed": per_seed_rows,
        "summed_10seed_confusion_matrices": {
            "patient_level": cm_pat_sum.tolist(),
            "image_level": cm_img_sum.tolist(),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable 10-seed dual-regime (image-level vs. patient-level) 3-way 5-fold runner"
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--require-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir).resolve()
    seeds_dir = root_dir / "results" / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)

    df, classes = load_octdl_dataframe(data_dir)
    preloaded_images = None

    overall_start = time.perf_counter()
    loaded_seed_metrics: list[dict] = []

    for seed in args.seeds:
        seed_path = seeds_dir / f"metrics_seed_{seed}.json"
        if is_valid_seed_file(seed_path, expected_seed=seed, expected_samples=len(df)):
            print(f"[SKIP] Valid results already exist for seed={seed}: {seed_path}")
            loaded_seed_metrics.append(json.loads(seed_path.read_text(encoding="utf-8")))
            continue

        if preloaded_images is None:
            t0 = time.perf_counter()
            print(f"Preloading {len(df)} OCTDL images resized to 224x224 into RAM once...")
            preloaded_images = preload_resized_images(df["image_path"].tolist())
            print(f"Preloaded {len(preloaded_images)} images in {time.perf_counter() - t0:.1f}s.")

        seed_args = argparse.Namespace(
            data_dir=str(data_dir),
            output_json=str(seed_path),
            n_splits=args.n_splits,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=seed,
            num_workers=args.num_workers,
            preload_images=True,
            require_cuda=args.require_cuda,
        )
        metrics = execute_single_seed(
            seed_args,
            df=df,
            classes=classes,
            preloaded_images=preloaded_images,
            save_plots=False,
        )
        loaded_seed_metrics.append(metrics)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_elapsed = time.perf_counter() - overall_start
    summary = build_multi_seed_summary(
        loaded_seed_metrics,
        seed42_path=root_dir / "results" / "metrics.json",
        total_elapsed_sec=total_elapsed,
    )
    summary_path = root_dir / "results" / "multi_seed_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ps = summary["paired_summary"]
    print("\n================ 10-SEED DESCRIPTIVE PAIRED SUMMARY (image - patient) ================")
    for key, label in (
        ("oof_accuracy", "OOF Accuracy"),
        ("oof_macro_f1_7class", "OOF Macro-F1 (7 classes)"),
        ("oof_macro_f1_6class_ex_rao", "OOF Macro-F1 (6 classes, ex-RAO)"),
        ("rao_correct_out_of_22", "RAO correct (out of 22)"),
    ):
        d = ps[key]
        print(
            f"{label:<34} | img={d['image_mean']} ({d['image_min']}..{d['image_max']}) | "
            f"pat={d['patient_mean']} ({d['patient_min']}..{d['patient_max']}) | "
            f"mean_gap={d['mean_gap_image_minus_patient']:+} "
            f"[{d['min_gap_image_minus_patient']:+}, {d['max_gap_image_minus_patient']:+}] | "
            f"img>pat: {d['seeds_image_gt_patient']}/{d['num_seeds']}"
        )
    print(f"Saved multi-seed summary to: {summary_path}")


if __name__ == "__main__":
    main()
