import argparse
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (
    RetinalOCTDataset,
    build_transforms,
    generate_patient_folds,
    load_octdl_dataframe,
    seed_worker,
)
from evaluate import compute_oof_summary, save_outputs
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
def evaluate_fold(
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
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0))
    return y_true, y_pred, acc, macro_f1


def run_training(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    v2_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir).resolve()
    results_dir = v2_dir / "results"
    ckpt_dir = v2_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA GPU is required (--require-cuda) but torch.cuda.is_available() is False.")

    df, classes = load_octdl_dataframe(data_dir)
    num_classes = len(classes)
    train_tf, val_tf = build_transforms()

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"OCTDL v2 | Images: {len(df)} | Unique patients: {df['patient_id'].nunique()} | "
        f"Classes ({num_classes}): {classes}"
    )
    print(f"Device: {device} ({gpu_name}) | AMP: {device.type == 'cuda'} | Seed: {args.seed}")

    oof_preds = np.full(len(df), -1, dtype=int)
    oof_true = df["label"].to_numpy()
    fold_results: list[dict] = []
    start_all = time.perf_counter()

    for fold_idx, train_idx, val_idx in generate_patient_folds(df, n_splits=args.n_splits, seed=args.seed):
        fold_start = time.perf_counter()
        seed_everything(args.seed + fold_idx)

        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        # Explicit per-fold patient-level leakage guard
        train_patients = set(train_df["patient_id"])
        val_patients = set(val_df["patient_id"])
        assert train_patients.isdisjoint(val_patients), f"Patient overlap detected in fold {fold_idx}!"

        train_ds = RetinalOCTDataset(train_df["image_path"].tolist(), train_df["label"].tolist(), train_tf)
        val_ds = RetinalOCTDataset(val_df["image_path"].tolist(), val_df["label"].tolist(), val_tf)

        gen = torch.Generator().manual_seed(args.seed + fold_idx)
        pin_mem = device.type == "cuda"
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
            worker_init_fn=seed_worker,
            generator=gen,
            persistent_workers=(args.num_workers > 0),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
            persistent_workers=(args.num_workers > 0),
        )

        # Class weights computed strictly from the training split of this fold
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

        best_macro_f1 = -1.0
        best_epoch = 0
        no_improve = 0
        ckpt_path = ckpt_dir / f"fold_{fold_idx}_best.pt"

        print(
            f"\n--- Fold {fold_idx + 1}/{args.n_splits} "
            f"(train={len(train_idx)} imgs / {len(train_patients)} pts, "
            f"val={len(val_idx)} imgs / {len(val_patients)} pts, overlap=0) ---"
        )

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
            scheduler.step()
            _, _, val_acc, val_f1 = evaluate_fold(model, val_loader, device, num_classes)

            improved = val_f1 > best_macro_f1
            if improved:
                best_macro_f1 = val_f1
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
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

        # Reload best checkpoint to guarantee OOF predictions match saved checkpoint exactly
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        y_val_true, y_val_pred, best_acc, best_f1 = evaluate_fold(model, val_loader, device, num_classes)
        assert np.array_equal(y_val_true, val_df["label"].to_numpy())
        oof_preds[val_idx] = y_val_pred

        fold_elapsed = time.perf_counter() - fold_start
        fold_results.append(
            {
                "fold": fold_idx + 1,
                "train_images": int(len(train_idx)),
                "val_images": int(len(val_idx)),
                "train_patients": len(train_patients),
                "val_patients": len(val_patients),
                "patient_overlap": 0,
                "best_epoch": int(best_epoch),
                "epochs_run": int(epoch),
                "val_accuracy": round(best_acc, 4),
                "val_macro_f1": round(best_f1, 4),
                "elapsed_sec": round(fold_elapsed, 1),
                "checkpoint": str(ckpt_path.relative_to(v2_dir).as_posix()),
            }
        )
        print(
            f"  [Fold {fold_idx + 1} Best @ ep {best_epoch}] "
            f"Acc={best_acc:.4f} | Macro-F1={best_f1:.4f} | Time={fold_elapsed:.1f}s"
        )

    assert (oof_preds >= 0).all(), "Some samples did not receive an Out-Of-Fold prediction!"

    total_elapsed = time.perf_counter() - start_all
    metadata = {
        "seed": args.seed,
        "device": str(device),
        "gpu_name": gpu_name,
        "amp_enabled": device.type == "cuda",
        "backbone": "resnet18 (ImageNet pretrained, fully unfrozen)",
        "optimizer": f"AdamW(lr={args.lr}, weight_decay={args.weight_decay})",
        "scheduler": f"CosineAnnealingLR(T_max={args.epochs})",
        "loss": "CrossEntropyLoss(weight=fold_train_balanced)",
        "n_splits": args.n_splits,
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "batch_size": args.batch_size,
        "num_images": int(len(df)),
        "num_unique_patients": int(df["patient_id"].nunique()),
        "total_elapsed_sec": round(total_elapsed, 1),
    }

    metrics, cm_counts, cm_norm = compute_oof_summary(oof_true, oof_preds, fold_results, classes, metadata)
    save_outputs(metrics, cm_counts, cm_norm, classes, results_dir)

    cv = metrics["cv_summary"]
    oof = metrics["oof_overall"]
    print("\n================ 5-FOLD OOF SUMMARY ================")
    print(f"5-Fold Mean ± Std Accuracy : {cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}")
    print(f"5-Fold Mean ± Std Macro-F1 : {cv['macro_f1_mean']:.4f} ± {cv['macro_f1_std']:.4f}")
    print(f"Aggregated OOF Accuracy    : {oof['accuracy']:.4f}")
    print(f"Aggregated OOF Macro-F1    : {oof['macro_f1']:.4f}")
    print(f"Total Runtime              : {total_elapsed:.1f}s")
    print(f"Saved outputs to           : {results_dir}")


def parse_args() -> argparse.Namespace:
    default_data = Path(__file__).resolve().parent.parent / "data"
    parser = argparse.ArgumentParser(description="OCTDL v2: End-to-End 5-Fold ResNet-18 Fine-Tuning")
    parser.add_argument("--data-dir", type=str, default=str(default_data))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--require-cuda", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
