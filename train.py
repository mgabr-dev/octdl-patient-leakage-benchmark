import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (
    RetinalOCTDataset,
    build_transforms,
    generate_three_way_folds,
    load_octdl_dataframe,
    preload_resized_images,
    seed_worker,
)
from evaluate import compute_regime_summary, save_metrics_and_patient_plots
from model import build_resnet18


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    use_amp = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    model.eval()
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    use_amp = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0))
    return y_true, y_pred, acc, macro_f1


def run_regime(
    df,
    classes: list[str],
    split_mode: str,
    split_description: str,
    args: argparse.Namespace,
    device: torch.device,
    ckpt_dir: Path,
    root_dir: Path,
    preloaded_images: list[Image.Image] | None = None,
) -> dict:
    """Run strict 5-fold 3-way (60% train / 20% val / 20% untouched test) rotation for one regime."""
    num_classes = len(classes)
    train_tf, eval_tf = build_transforms(pre_resized=(preloaded_images is not None))
    pin_mem = device.type == "cuda"
    num_workers = 0 if preloaded_images is not None else args.num_workers

    oof_preds = np.full(len(df), -1, dtype=int)
    oof_true = df["label"].to_numpy()
    fold_results: list[dict] = []
    regime_start = time.perf_counter()

    print(f"\n================ [Seed {args.seed}] REGIME: {split_mode.upper()} ================")
    print(f"Split strategy: {split_description}")

    for fold_idx, train_idx, val_idx, test_idx, overlap_stats in generate_three_way_folds(
        df, split_mode=split_mode, n_splits=args.n_splits, seed=args.seed
    ):
        fold_start = time.perf_counter()
        fold_seed = args.seed * 100 + fold_idx
        seed_everything(fold_seed)

        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        test_df = df.iloc[test_idx]

        if split_mode == "patient_level":
            tr_pts = set(train_df["patient_id"])
            va_pts = set(val_df["patient_id"])
            te_pts = set(test_df["patient_id"])
            assert tr_pts.isdisjoint(va_pts), f"Patient leakage train ∩ val in fold {fold_idx}!"
            assert tr_pts.isdisjoint(te_pts), f"Patient leakage train ∩ test in fold {fold_idx}!"
            assert va_pts.isdisjoint(te_pts), f"Patient leakage val ∩ test in fold {fold_idx}!"

        tr_imgs = [preloaded_images[i] for i in train_idx] if preloaded_images is not None else None
        va_imgs = [preloaded_images[i] for i in val_idx] if preloaded_images is not None else None
        te_imgs = [preloaded_images[i] for i in test_idx] if preloaded_images is not None else None

        train_ds = RetinalOCTDataset(train_df["image_path"].tolist(), train_df["label"].tolist(), train_tf, tr_imgs)
        val_ds = RetinalOCTDataset(val_df["image_path"].tolist(), val_df["label"].tolist(), eval_tf, va_imgs)
        test_ds = RetinalOCTDataset(test_df["image_path"].tolist(), test_df["label"].tolist(), eval_tf, te_imgs)

        gen = torch.Generator().manual_seed(fold_seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            worker_init_fn=seed_worker,
            generator=gen,
            persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=(num_workers > 0),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
        )

        # Class weights computed strictly from the 3-fold training split only
        cls_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.arange(num_classes),
            y=train_df["label"].to_numpy(),
        )
        weight_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)

        model = build_resnet18(num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_val_f1 = -1.0
        best_val_acc = 0.0
        best_epoch = 0
        no_improve = 0
        ckpt_path = ckpt_dir / f"seed_{args.seed}_{split_mode}_fold_{fold_idx}_best.pt"

        print(
            f"\n--- [seed={args.seed} | {split_mode}] Fold {fold_idx + 1}/{args.n_splits} "
            f"(train={len(train_idx)} / val={len(val_idx)} / test={len(test_idx)} imgs | "
            f"overlap train∩test={overlap_stats['train_test_patient_overlap']}, "
            f"(train∪val)∩test={overlap_stats['train_or_val_test_patient_overlap']}) ---"
        )

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
            scheduler.step()
            _, _, val_acc, val_f1 = evaluate_loader(model, val_loader, device, num_classes)

            improved = val_f1 > best_val_f1
            if improved:
                best_val_f1 = val_f1
                best_val_acc = val_acc
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
                        "seed": args.seed,
                        "regime": split_mode,
                        "fold": fold_idx,
                        "epoch": epoch,
                        "val_accuracy": val_acc,
                        "val_macro_f1": val_f1,
                        "classes": classes,
                        "model_state_dict": model.state_dict(),
                    },
                    ckpt_path,
                )
            else:
                no_improve += 1

            mark = " *" if improved else ""
            print(
                f"  Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
                f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e}{mark}"
            )
            if no_improve >= args.patience:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch={best_epoch}).")
                break

        # Evaluate best validation checkpoint ONCE on the strictly untouched test fold
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        y_test_true, y_test_pred, test_acc, test_f1 = evaluate_loader(model, test_loader, device, num_classes)
        assert np.array_equal(y_test_true, test_df["label"].to_numpy())
        oof_preds[test_idx] = y_test_pred

        fold_elapsed = time.perf_counter() - fold_start
        fold_results.append(
            {
                "fold": fold_idx + 1,
                "train_images": int(len(train_idx)),
                "val_images": int(len(val_idx)),
                "test_images": int(len(test_idx)),
                **overlap_stats,
                "best_epoch": int(best_epoch),
                "epochs_run": int(epoch),
                "val_accuracy_best": round(best_val_acc, 4),
                "val_macro_f1_best": round(best_val_f1, 4),
                "test_accuracy": round(test_acc, 4),
                "test_macro_f1": round(test_f1, 4),
                "elapsed_sec": round(fold_elapsed, 1),
                "checkpoint": str(ckpt_path.relative_to(root_dir).as_posix()),
            }
        )
        print(
            f"  [seed={args.seed} | {split_mode} Fold {fold_idx + 1} Held-Out Test @ ep {best_epoch}] "
            f"val_F1={best_val_f1:.4f} -> test_Acc={test_acc:.4f} | test_Macro-F1={test_f1:.4f} | {fold_elapsed:.1f}s"
        )

    assert (oof_preds >= 0).all(), f"Incomplete OOF coverage in regime {split_mode}!"
    regime_elapsed = time.perf_counter() - regime_start
    return compute_regime_summary(oof_true, oof_preds, fold_results, classes, split_description, regime_elapsed)


def execute_single_seed(
    args: argparse.Namespace,
    df=None,
    classes: list[str] | None = None,
    preloaded_images: list[Image.Image] | None = None,
    save_plots: bool = True,
) -> dict:
    """Run both patient-level and image-level 5-fold regimes for a single seed and write JSON output."""
    seed_everything(args.seed)
    root_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir).resolve()
    ckpt_dir = root_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA GPU is required (--require-cuda) but torch.cuda.is_available() is False.")

    if df is None or classes is None:
        df, classes = load_octdl_dataframe(data_dir)
    if preloaded_images is None and args.preload_images:
        preloaded_images = preload_resized_images(df["image_path"].tolist())

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"OCTDL v2 Dual-Regime Benchmark | Seed: {args.seed} | Images: {len(df)} | "
        f"Unique patients: {df['patient_id'].nunique()} | Classes ({len(classes)}): {classes}"
    )
    print(f"Device: {device} ({gpu_name}) | AMP: {device.type == 'cuda'} | Preloaded RAM: {preloaded_images is not None}")

    start_all = time.perf_counter()
    patient_res = run_regime(
        df,
        classes,
        split_mode="patient_level",
        split_description=(
            f"StratifiedGroupKFold(n_splits={args.n_splits}, shuffle=True, random_state={args.seed}) "
            "grouped by patient_id, 3/1/1 rotation"
        ),
        args=args,
        device=device,
        ckpt_dir=ckpt_dir,
        root_dir=root_dir,
        preloaded_images=preloaded_images,
    )
    image_res = run_regime(
        df,
        classes,
        split_mode="image_level",
        split_description=(
            f"StratifiedKFold(n_splits={args.n_splits}, shuffle=True, random_state={args.seed}) "
            "ignoring patient_id, 3/1/1 rotation"
        ),
        args=args,
        device=device,
        ckpt_dir=ckpt_dir,
        root_dir=root_dir,
        preloaded_images=preloaded_images,
    )
    total_elapsed = time.perf_counter() - start_all

    metrics = {
        "seed": args.seed,
        "device": str(device),
        "gpu_name": gpu_name,
        "amp_enabled": device.type == "cuda",
        "backbone": "resnet18 (ImageNet pretrained, fully unfrozen)",
        "optimizer": f"AdamW(lr={args.lr}, weight_decay={args.weight_decay})",
        "scheduler": f"CosineAnnealingLR(T_max={args.epochs})",
        "loss": "CrossEntropyLoss(weight=fold_train_balanced)",
        "fold_protocol": "3-way 5-fold rotation: 3 folds train (60%) / 1 fold val early-stopping (20%) / 1 fold untouched test (20%)",
        "n_splits": args.n_splits,
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "batch_size": args.batch_size,
        "num_images": int(len(df)),
        "num_unique_patients": int(df["patient_id"].nunique()),
        "total_elapsed_sec": round(total_elapsed, 1),
        "classes": classes,
        "patient_level": patient_res,
        "image_level": image_res,
    }

    output_json = Path(args.output_json)
    if not output_json.is_absolute():
        output_json = root_dir / output_json
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if save_plots:
        save_metrics_and_patient_plots(metrics, output_json.parent)

    print(f"\n================ [Seed {args.seed}] DUAL-REGIME 5-FOLD OOF SUMMARY ================")
    for name, res in (("image_level (leaky)", image_res), ("patient_level (unbiased)", patient_res)):
        cv, oof, lk = res["cv_summary"], res["oof_overall"], res["leakage_summary"]
        print(
            f"{name:<25} | 5-Fold Test Acc: {cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f} | "
            f"5-Fold Test Macro-F1: {cv['macro_f1_mean']:.4f} ± {cv['macro_f1_std']:.4f} | "
            f"OOF Macro-F1: {oof['macro_f1']:.4f} | "
            f"(train∪val)∩test overlap: {lk['train_or_val_test_overlap_mean']:.1f}"
        )
    print(f"Total Runtime (seed={args.seed}): {total_elapsed:.1f}s | Saved: {output_json}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OCTDL v2: Matched Image-Level vs. Patient-Level 5-Fold End-to-End ResNet-18 Benchmark"
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-json", type=str, default="results/metrics.json")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--preload-images", action="store_true", default=True)
    parser.add_argument("--no-preload-images", dest="preload_images", action="store_false")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    execute_single_seed(cli_args, save_plots=not cli_args.skip_plots)
