from pathlib import Path
import random
from typing import Iterator

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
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


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Return training (medically valid augmentations) and deterministic validation transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


def generate_patient_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (fold_idx, train_idx, val_idx) using StratifiedGroupKFold with zero patient overlap."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    labels = df["label"].to_numpy()
    patients = df["patient_id"].to_numpy()

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(df, labels, groups=patients)):
        train_patients = set(patients[train_idx])
        val_patients = set(patients[val_idx])
        overlap = train_patients & val_patients
        assert len(overlap) == 0, (
            f"Patient leakage detected in fold {fold_idx}: {len(overlap)} shared patients"
        )
        yield fold_idx, train_idx, val_idx


class RetinalOCTDataset(Dataset):
    def __init__(self, image_paths: list[str], labels: list[int], transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.image_paths[idx]) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, self.labels[idx]


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
