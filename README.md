# OCTDL Patient-Leakage Benchmark (`v2.0`): End-to-End Fine-Tuned ResNet-18 with 5-Fold Patient-Level Cross-Validation

A leakage-free, reproducible PyTorch benchmark for 7-class retinal OCT classification on the public **OCTDL** dataset (2,064 B-scans, 820 unique `patient_id` values in `OCTDL_labels.csv`, CC BY 4.0).
Building on the v1 patient-leakage baseline, **v2** replaces frozen linear probing on a single 80/20 split with fully unfrozen end-to-end `ResNet-18` fine-tuning, GPU Automatic Mixed Precision (`torch.amp`), and full 5-fold patient-grouped cross-validation (`seed=42`).
Across all 2,064 out-of-fold images (zero patient overlap in every fold), end-to-end fine-tuning lifts **Macro-F1 by +14.66 pp (5-fold mean) / +15.54 pp (OOF)** and improves per-class F1 on all 7 retinal disease categories.

> **Version Archive:** The original v1 frozen-feature baseline and patient-leakage study (showing 252 leaked patients and an -11.18 pp Macro-F1 drop under naive image-level splitting) is archived under the [`v1.0` release](https://github.com/mgabr-dev/octdl-patient-leakage-benchmark/releases/tag/v1.0).

## What Changed (v1 → v2)

- **End-to-end fine-tuning:** Replaced v1's frozen ImageNet `ResNet-18` feature extractor + `LogisticRegression` linear head with a fully unfrozen `ResNet-18` (`fc` replaced for 7 classes) fine-tuned directly on retinal OCT B-scans.
- **Full 5-fold patient-level CV:** Upgraded from a single 80/20 patient-level split (`N=408`, where rare `RAO` had only `n=1` test image) to full 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped strictly by `patient_id`, evaluating all `2,064` images out-of-fold with explicit per-fold assertions verifying zero patient overlap.
- **CUDA GPU + Automatic Mixed Precision:** Moved from CPU feature extraction to GPU-accelerated training on an NVIDIA GeForce RTX 5070 Laptop GPU using `torch.amp.autocast` and `GradScaler`.
- **Leakage-free class-weighted loss:** Replaced linear-probe balancing with fold-training-only balanced class-weighted `CrossEntropyLoss` computed strictly from each fold's training split.
- **Medically valid training augmentations:** Added light, anatomically plausible augmentations to training splits only (`RandomHorizontalFlip(p=0.5)`, `RandomRotation(10)`), keeping validation transforms strictly deterministic (`224x224` resize + ImageNet normalization).
- **Modern optimization & Macro-F1 early stopping:** Trained with `AdamW(lr=1e-4, weight_decay=1e-4)` and `CosineAnnealingLR(T_max=20)` for up to 20 epochs/fold with early stopping (`patience=5`), saving the best checkpoint per fold (`checkpoints/fold_{0..4}_best.pt`) by validation **Macro-F1**.

## Direct v1 vs. v2 Comparison (Zero Patient Overlap)

All v1 numbers come directly from the [`v1.0` release](https://github.com/mgabr-dev/octdl-patient-leakage-benchmark/releases/tag/v1.0) `results.json` (`patient_level_split`, Fold 1 of `StratifiedGroupKFold`, `N=408`, with exact per-class F1 derived from its saved confusion matrix). All v2 numbers come from [`results/metrics.json`](results/metrics.json) (`5-fold CV` and aggregated `OOF`, `N=2,064`).

![Side-by-side row-normalized confusion matrices comparing v1 frozen ResNet-18 patient-level split and v2 5-fold end-to-end fine-tuned ResNet-18 OOF](results/confusion_matrix_v1_vs_v2.png)

### Overall & Per-Class F1 Comparison

| Metric / Class | v1 Patient-Level Split (Frozen ResNet-18 + LogReg) | v2 Patient-Level 5-Fold (End-to-End ResNet-18) | Delta (v2 - v1) |
| :--- | :---: | :---: | :---: |
| Evaluation Scope (Shared Patients) | Single 80/20 fold, `N=408` (`0` overlap) | 5-Fold OOF, `N=2,064` (`0` overlap / fold) | Full dataset evaluated |
| **Accuracy** | **0.8603** | **0.9201 ± 0.0039** (OOF: **0.9201**) | **+5.98 pp** |
| **Macro-F1** | **0.7087** | **0.8553 ± 0.0118** (OOF: **0.8641**) | **+14.66 pp** (CV) / **+15.54 pp** (OOF) |
| **AMD** F1 (support `n`) | 0.9430 (`261`) | **0.9666** (`1,231`) | +2.36 pp |
| **DME** F1 (support `n`) | 0.5306 (`24`) | **0.8153** (`147`) | **+28.47 pp** |
| **ERM** F1 (support `n`) | 0.6316 (`25`) | **0.8428** (`155`) | **+21.12 pp** |
| **NO** F1 (support `n`) | 0.8571 (`69`) | **0.9049** (`332`) | +4.78 pp |
| **RAO** F1 (support `n`) | 0.6667 (`1`)* | **0.9268** (`22`) | **+26.01 pp** |
| **RVO** F1 (support `n`) | 0.5625 (`17`) | **0.7317** (`101`) | **+16.92 pp** |
| **VID** F1 (support `n`) | 0.7692 (`11`) | **0.8608** (`76`) | +9.16 pp |

*\*In v1's single patient-level fold, `RAO` had `n=1` true image plus 1 false positive (`precision=0.50`, `recall=1.00`, `F1=0.6667`). On the exact same 408-image Fold 1 split, v2 alone increases Accuracy from `0.8603` → `0.9216` (`+6.13 pp`) and Macro-F1 from `0.7087` → `0.8620` (`+15.33 pp`), confirming the gains come from end-to-end fine-tuning rather than fold variance.*

## v2 Results & Error Analysis

Executed end-to-end on an **NVIDIA GeForce RTX 5070 Laptop GPU** (`torch 2.11.0+cu128`, `AMP=True`, `seed=42`, total runtime `441.2s`).

### 1. Per-Fold Validation Summary

| Fold | Train / Val Images | Train / Val Patients | Shared Patients | Best Epoch | Val Accuracy | Val Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1,656 / 408 | 658 / 162 | 0 | 6 / 11 | 0.9216 | 0.8620 |
| 2 | 1,612 / 452 | 655 / 165 | 0 | 16 / 20 | 0.9204 | 0.8730 |
| 3 | 1,661 / 403 | 655 / 165 | 0 | 8 / 13 | 0.9256 | 0.8492 |
| 4 | 1,677 / 387 | 656 / 164 | 0 | 9 / 14 | 0.9173 | 0.8466 |
| 5 | 1,650 / 414 | 656 / 164 | 0 | 9 / 14 | 0.9155 | 0.8458 |
| **5-Fold Mean ± Std** | — | — | **0** | — | **0.9201 ± 0.0039** | **0.8553 ± 0.0118** |
| **Aggregated OOF (`N=2,064`)** | — | **820** | **0** | — | **0.9201** | **0.8641** |

### 2. Full Per-Class OOF Classification Report (`N = 2,064`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **AMD** (Age-Related Macular Degeneration) | 0.9816 | 0.9521 | 0.9666 | 1,231 |
| **DME** (Diabetic Macular Edema) | 0.8357 | 0.7959 | 0.8153 | 147 |
| **ERM** (Epiretinal Membrane) | 0.8221 | 0.8645 | 0.8428 | 155 |
| **NO** (Normal) | 0.8674 | 0.9458 | 0.9049 | 332 |
| **RAO** (Retinal Artery Occlusion) | 1.0000 | 0.8636 | 0.9268 | 22 |
| **RVO** (Retinal Vein Occlusion) | 0.7212 | 0.7426 | 0.7317 | 101 |
| **VID** (Vitreomacular Interface Disease) | 0.8293 | 0.8947 | 0.8608 | 76 |
| **Macro Avg** | **0.8653** | **0.8656** | **0.8641** | **2,064** |
| **Weighted Avg** | **0.9227** | **0.9201** | **0.9208** | **2,064** |

### 3. v2 Aggregated OOF Confusion Matrices

![Aggregated OOF Confusion Matrix Counts](results/confusion_matrix_v2_counts.png)

![Row-Normalized OOF Confusion Matrix Recall](results/confusion_matrix_v2_normalized.png)

### 4. Clinical Error Analysis

- **Major minority-class recovery:** Unfreezing the backbone dramatically reduced v1's structural confusions—most notably cutting **DME → ERM** misclassification from `25.0%` (`6/24`) down to `6.1%` (`9/147`) and boosting **DME** F1 by `+28.47 pp` (`0.5306` → `0.8153`), **ERM** F1 by `+21.12 pp` (`0.6316` → `0.8428`), and **RAO** to `19/22` recalled with `1.0000` precision (`F1=0.9268`).
- **Residual RVO ↔ DME confusion:** The single largest remaining error mode is bidirectional confusion between **RVO** and **DME**—`16.8%` of `RVO` scans (`17/101`) are predicted as `DME`, and `9.5%` of `DME` scans (`14/147`) are predicted as `RVO`. Clinically, both pathologies produce intraretinal cystoid macular edema and retinal thickening on isolated structural OCT B-scans, where definitive vascular etiology often requires fundus photography or OCTA perfusion imaging.

## Repository Structure

```text
.
├── dataset.py            # OCTDL metadata loader, transforms, and zero-overlap StratifiedGroupKFold
├── model.py              # Unfrozen ImageNet-pretrained ResNet-18 with 7-class head
├── train.py              # 5-fold CUDA + AMP training loop with early stopping and OOF evaluation
├── evaluate.py           # OOF metrics aggregation, classification_report, and 300 DPI plotting
├── plot_comparison.py    # Side-by-side v1 vs. v2 normalized confusion matrix comparison plot
├── requirements.txt      # Python dependencies
├── results/
│   ├── metrics.json
│   ├── confusion_matrix_v1_vs_v2.png
│   ├── confusion_matrix_v2_counts.png
│   └── confusion_matrix_v2_normalized.png
├── checkpoints/          # Saved best fold checkpoints (gitignored)
└── data/                 # Local OCTDL dataset (gitignored)
```

## Setup & Run Commands

1. **Create a virtual environment and install dependencies:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # Install CUDA-enabled PyTorch matching your GPU (example: CUDA 12.8 for RTX 50-series)
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

   # Install remaining dependencies
   pip install -r requirements.txt
   ```

2. **Download and extract OCTDL into `./data/`:**

   Download `OCTDL_labels.csv` and `OCTDL.zip` from [Mendeley Data (v4, DOI: 10.17632/sncdhf53xc.4, CC BY 4.0)](https://data.mendeley.com/datasets/sncdhf53xc/4) into `./data/`, then extract:

   ```powershell
   python -c "import zipfile; zipfile.ZipFile('data/OCTDL.zip').extractall('data')"
   ```

3. **Run full 5-fold end-to-end training and OOF evaluation:**

   ```powershell
   python -u train.py --data-dir data --require-cuda --num-workers 2
   ```

   Outputs are written to `results/metrics.json`, `results/confusion_matrix_v2_counts.png`, `results/confusion_matrix_v2_normalized.png`, and `checkpoints/fold_{0..4}_best.pt`.

4. **(Optional) Regenerate the v1 vs. v2 comparison figure:**

   ```powershell
   python plot_comparison.py
   ```

## Limitations

- **Structural OCT vs. OCTA scope:** OCTDL provides structural cross-sectional B-scan **OCT** images only, not **OCTA** (Optical Coherence Tomography Angiography) microvascular flow maps; vascular occlusions (`RVO`, `RAO`) and `DME` share intraretinal fluid signatures on single B-scans, and results do not transfer to OCTA or multimodal imaging workflows.
- **Validation-fold early stopping:** Checkpoints are selected using each fold's validation Macro-F1 rather than a nested inner validation split, which can slightly optimistically bias per-fold CV estimates; external multi-center validation is needed for clinical deployment claims.
- **Single-center cohort and 224×224 resizing:** All scans originate from a single clinical device/source (`Optovue Avanti RTVue XR`), evaluate top-level `disease` labels only (omitting `subcategory`/`condition`), and resize anisotropic B-scans to `224x224`, which may attenuate fine inner-retinal layer detail.

## Dataset Citation

Kulyabin, M., Zhdanov, A., Nikiforova, A., et al. (2024). *OCTDL: Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods*. *Scientific Data*, 11, 365. DOI: [10.1038/s41597-024-03182-7](https://doi.org/10.1038/s41597-024-03182-7) · Dataset: [10.17632/sncdhf53xc.4](https://data.mendeley.com/datasets/sncdhf53xc/4) (CC BY 4.0).
