import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

SEED = 42
DATA_DIR = Path("data")
BATCH_SIZE = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_metadata(data_dir: Path) -> pd.DataFrame:
    csv_path = next(data_dir.rglob("OCTDL_labels.csv"), None)
    if csv_path is None:
        raise FileNotFoundError(f"OCTDL_labels.csv not found inside {data_dir}")
    df = pd.read_csv(csv_path)[["file_name", "disease", "patient_id"]].copy()
    img_root = data_dir / "OCTDL" if (data_dir / "OCTDL").is_dir() else csv_path.parent
    paths = []
    for row in df.itertuples(index=False):
        fname = str(row.file_name)
        if not fname.lower().endswith(".jpg"):
            fname += ".jpg"
        p = img_root / str(row.disease) / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing image: {p}")
        paths.append(str(p))
    df["image_path"] = paths
    return df


class OCTDataset(Dataset):
    def __init__(self, paths: list[str], transform):
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as img:
            return self.transform(img.convert("RGB"))


def extract_features(paths: list[str], device: torch.device) -> np.ndarray:
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval().to(device)
    loader = DataLoader(OCTDataset(paths, weights.transforms()), batch_size=BATCH_SIZE, shuffle=False)
    with torch.inference_mode():
        return np.vstack([model(batch.to(device)).cpu().numpy() for batch in loader])


def evaluate_split(X, y, patients, tr_idx, te_idx, classes: list[str]) -> tuple[dict, np.ndarray]:
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    clf.fit(X[tr_idx], y[tr_idx])
    y_true, y_pred = y[te_idx], clf.predict(X[te_idx])
    recalls = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    tr_pat, te_pat = set(patients[tr_idx]), set(patients[te_idx])
    metrics = {
        "train_size": int(len(tr_idx)),
        "test_size": int(len(te_idx)),
        "train_patients": len(tr_pat),
        "test_patients": len(te_pat),
        "patient_overlap": len(tr_pat & te_pat),
        "test_class_counts": {c: int((y_true == c).sum()) for c in classes},
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)), 4),
        "per_class_recall": {c: round(float(r), 4) for c, r in zip(classes, recalls)},
        "confusion_matrix": cm.tolist(),
    }
    return metrics, cm


def plot_confusion_matrices(cms: dict[str, np.ndarray], metrics: dict[str, dict], classes: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    titles = {
        "random_split": "Random Stratified Split (Image-Level)",
        "patient_level_split": "Patient-Level Group Split (Zero Overlap)",
    }
    for ax, key in zip(axes, titles):
        cm, m = cms[key], metrics[key]
        im = ax.imshow(cm, cmap="Blues")
        thresh = cm.max() / 2.0
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=9)
        ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(
            f"{titles[key]}\nAcc: {m['accuracy']:.3f} | Macro-F1: {m['macro_f1']:.3f} | "
            f"Shared patients: {m['patient_overlap']}",
            fontsize=10.5,
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig("confusion_matrices.png", dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_metadata(DATA_DIR)
    classes = sorted(df["disease"].unique().tolist())
    y, patients = df["disease"].to_numpy(), df["patient_id"].to_numpy()
    print(f"Loaded {len(df)} images ({df['patient_id'].nunique()} unique patients) | Device: {device}")

    X = extract_features(df["image_path"].tolist(), device)
    idx = np.arange(len(df))
    r_tr, r_te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    p_tr, p_te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups=patients))
    assert set(patients[p_tr]).isdisjoint(patients[p_te]), "Patient leakage detected!"

    rand_m, rand_cm = evaluate_split(X, y, patients, r_tr, r_te, classes)
    pat_m, pat_cm = evaluate_split(X, y, patients, p_tr, p_te, classes)
    results = {
        "seed": SEED, "device": str(device), "num_images": int(len(df)),
        "num_unique_patients": int(df["patient_id"].nunique()), "classes": classes,
        "class_counts": {c: int((y == c).sum()) for c in classes},
        "random_split": rand_m, "patient_level_split": pat_m,
    }
    Path("results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_confusion_matrices({"random_split": rand_cm, "patient_level_split": pat_cm}, results, classes)
    for name in ("random_split", "patient_level_split"):
        m = results[name]
        print(f"\n[{name}] Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | Overlap={m['patient_overlap']}")
        print("  Per-class Recall:", m["per_class_recall"])


if __name__ == "__main__":
    main()
