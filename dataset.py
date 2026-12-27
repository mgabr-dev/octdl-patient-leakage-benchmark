from pathlib import Path
import random
from typing import Iterator

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def load_octdl_dataframe(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load OCTDL metadata and resolve verified image paths with deterministic class order."""
    csv_path = next(data_dir.rglob("OCTDL_labels.csv"), None)
    if csv_path is None:
        raise FileNotFoundError(f"OCTDL_labels.csv not found inside {data_dir}")

    df = pd.read_csv(csv_path)[["file_name", "disease", "patient_id"]].copy()
    img_root = data_dir / "OCTDL" if (data_dir / "OCTDL").is_dir() else csv_path.parent

    classes = sorted(df["disease"].unique().tolist())
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    resolved_paths: list[str] = []
    for row in df.itertuples(index=False):
        fname = str(row.file_name)
        if not fname.lower().endswith(".jpg"):
            fname = f"{fname}.jpg"
        img_path = img_root / str(row.disease) / fname
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing OCT image: {img_path}")
        resolved_paths.append(str(img_path))

    df["image_path"] = resolved_paths
    df["label"] = df["disease"].map(class_to_idx).astype(int)
    return df, classes


def preload_resized_images(image_paths: list[str]) -> list[Image.Image]:
    """Deterministically load and resize all RGB images to 224x224 once in RAM."""
    resizer = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    images: list[Image.Image] = []
    for path in image_paths:
        with Image.open(path) as img:
            images.append(resizer(img.convert("RGB")))
    return images


def build_transforms(pre_resized: bool = False) -> tuple[transforms.Compose, transforms.Compose]:
    """Return training (with augmentations) and strictly deterministic eval transforms."""
    resize_step = [] if pre_resized else [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    train_tf = transforms.Compose(
        resize_step
        + [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        resize_step
        + [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def generate_three_way_folds(
    df: pd.DataFrame,
    split_mode: str = "patient_level",
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray, dict]]:
    """
    Yield (fold_idx, train_idx, val_idx, test_idx, overlap_stats) using strict 3/1/1 rotation:
      - test  = fold k (20%, untouched during training, class weights, and early stopping)
      - val   = fold (k + 1) % 5 (20%, early stopping / checkpoint selection only)
      - train = remaining 3 folds (60%, model weights and class weights only)
    """
    if split_mode not in ("patient_level", "image_level"):
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    labels = df["label"].to_numpy()
    patients = df["patient_id"].to_numpy()

    if split_mode == "patient_level":
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_bins = [val_idx for _, val_idx in splitter.split(df, labels, groups=patients)]
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_bins = [val_idx for _, val_idx in splitter.split(df, labels)]

    for k in range(n_splits):
        test_idx = fold_bins[k]
        val_idx = fold_bins[(k + 1) % n_splits]
        train_idx = np.concatenate([fold_bins[(k + j) % n_splits] for j in range(2, n_splits)])

        assert len(set(train_idx) & set(val_idx)) == 0
        assert len(set(train_idx) & set(test_idx)) == 0
        assert len(set(val_idx) & set(test_idx)) == 0
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)

        train_pts = set(patients[train_idx])
        val_pts = set(patients[val_idx])
        test_pts = set(patients[test_idx])

        ov_train_val = len(train_pts & val_pts)
        ov_train_test = len(train_pts & test_pts)
        ov_val_test = len(val_pts & test_pts)
        ov_trainval_test = len((train_pts | val_pts) & test_pts)

        if split_mode == "patient_level":
            assert ov_train_val == 0, f"Patient leakage (train ∩ val) in fold {k}: {ov_train_val}"
            assert ov_train_test == 0, f"Patient leakage (train ∩ test) in fold {k}: {ov_train_test}"
            assert ov_val_test == 0, f"Patient leakage (val ∩ test) in fold {k}: {ov_val_test}"

        overlap_stats = {
            "train_patients": len(train_pts),
            "val_patients": len(val_pts),
            "test_patients": len(test_pts),
            "train_val_patient_overlap": ov_train_val,
            "train_test_patient_overlap": ov_train_test,
            "val_test_patient_overlap": ov_val_test,
            "train_or_val_test_patient_overlap": ov_trainval_test,
        }
        yield k, train_idx, val_idx, test_idx, overlap_stats


class RetinalOCTDataset(Dataset):
    def __init__(
        self,
        image_paths: list[str],
        labels: list[int],
        transform,
        preloaded_images: list[Image.Image] | None = None,
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.preloaded_images = preloaded_images

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.preloaded_images is not None:
            tensor = self.transform(self.preloaded_images[idx])
        else:
            with Image.open(self.image_paths[idx]) as img:
                tensor = self.transform(img.convert("RGB"))
        return tensor, self.labels[idx]


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
