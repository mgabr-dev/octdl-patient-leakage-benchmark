# OCTDL Patient-Leakage Benchmark (`v2.0`): Unbiased 3-Way 5-Fold End-to-End ResNet-18

A leakage-free, reproducible PyTorch benchmark on the public **OCTDL** retinal OCT dataset (2,064 B-scans, 820 unique `patient_id` values in `OCTDL_labels.csv`, 7 disease classes, CC BY 4.0).
This release upgrades the pipeline to fully unfrozen end-to-end `ResNet-18` fine-tuning with GPU Automatic Mixed Precision (`torch.amp`) under a strict **3-way 5-fold Train / Val / Test rotation (60% / 20% / 20%)** that eliminates both **patient leakage** and **early-stopping model-selection leakage**.
Running matched 5-fold image-level (leaky) and patient-level (unbiased) regimes directly quantifies how patient overlap inflates Macro-F1, severely distorts ultra-rare pathology performance (`RAO` `-11.03 pp` F1), and understates cross-patient variance even in an end-to-end fine-tuned CNN.

> **Version Archive:** The original v1 frozen-feature baseline and patient-leakage study (showing 252 leaked patients and an `-11.18 pp` Macro-F1 drop under naive image-level splitting) is archived under the [`v1.0` release](https://github.com/mgabr-dev/octdl-patient-leakage-benchmark/releases/tag/v1.0).

## Key Methodological Design (Zero Patient Leakage & Zero Selection Leakage)

In standard 2-way k-fold cross-validation, selecting the best early-stopping epoch on the same validation fold used to report final metrics introduces optimistic model-selection bias. To prevent both **patient leakage** and **model-selection leakage**, every fold `k ∈ {0, 1, 2, 3, 4}` (`seed=42`) follows a strict 3-way rotation:

- **Test fold (`k`, 20%):** Strictly untouched during training, class-weight computation, and early-stopping checkpoint selection; evaluated **once** with the selected best checkpoint to generate unbiased Out-of-Fold (OOF) predictions across all 2,064 images.
- **Validation fold (`(k + 1) % 5`, 20%):** Used exclusively for early stopping (`patience=5`) and saving the best epoch checkpoint based on validation Macro-F1.
- **Training folds (remaining 3 folds, 60%):** Used exclusively for gradient updates and computing fold-specific balanced `CrossEntropyLoss` weights.

In the **patient-level** regime (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`), explicit assertions verify **zero `patient_id` overlap across all three pairs** (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`) in every fold. In the matched **image-level** regime (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), identical 60/20/20 proportions and hyperparameters are used while ignoring `patient_id`, leaking a mean of **`237.0 ± 3.9` patients** between `train` and `test` (**`262.8 ± 5.7` patients** between `train ∪ val` and `test`) per fold. Separating validation from test directly exposes a **`-1.19 pp`** early-stopping selection bias in the patient-level run (mean best validation Macro-F1 `0.8462` vs. unbiased held-out test Macro-F1 `0.8343`).

## What Changed (v1 → v2)

- **3-way Train / Val / Test rotation:** Replaced single-split evaluation with a 5-fold 60/20/20 rotation ensuring zero early-stopping selection leakage and full 2,064-image OOF coverage.
- **Matched leaky vs. leakage-free CNN benchmark:** Added an identical end-to-end 5-fold image-level regime alongside the patient-level regime to measure patient leakage directly in a fine-tuned CNN.
- **End-to-end ResNet-18 fine-tuning:** Replaced v1's frozen ImageNet `ResNet-18` + `LogisticRegression` linear probe with a fully unfrozen `ResNet-18` (`fc` replaced for 7 classes) trained with `AdamW(lr=1e-4, weight_decay=1e-4)` and `CosineAnnealingLR(T_max=20)`.
- **CUDA GPU + Automatic Mixed Precision:** Trained on an NVIDIA GeForce RTX 5070 Laptop GPU using `torch.amp.autocast` and `GradScaler`.
- **Fold-train-only class weights & medically valid augmentations:** Computed balanced `CrossEntropyLoss` weights strictly on each fold's 3-fold training split and applied `RandomHorizontalFlip(p=0.5)` and `RandomRotation(10)` to training splits only (deterministic `224x224` ImageNet normalization for validation and test).

## Headline Table 1 (Core Research Question): v2 Image-Level (Leaky) vs. v2 Patient-Level (Unbiased)

Both regimes use the exact same end-to-end `ResNet-18` architecture, hyperparameters, augmentations, and 3-way 5-fold protocol (`results/metrics.json`, `seed=42`, `N=2,064` OOF images).

![Side-by-side row-normalized OOF confusion matrices comparing v2 image-level leaky split and v2 patient-level unbiased split](results/confusion_matrix_v2_image_vs_patient.png)

| Metric / Class | v2 Image-Level (Leaky, 5-Fold OOF) | v2 Patient-Level (Unbiased, 5-Fold OOF) | Delta (Patient - Image) |
| :--- | :---: | :---: | :---: |
| Mean Shared Patients `train ∩ test` / fold | `237.0 ± 3.9` | **`0`** | **`-237.0`** |
| Mean Shared Patients `(train ∪ val) ∩ test` / fold | `262.8 ± 5.7` | **`0`** | **`-262.8`** |
| **5-Fold Test Accuracy (Mean ± Std)** | `0.9099 ± 0.0166` | **`0.9071 ± 0.0290`** | `-0.28 pp` (std `+75%`) |
| **5-Fold Test Macro-F1 (Mean ± Std)** | `0.8519 ± 0.0251` | **`0.8343 ± 0.0402`** | **`-1.76 pp`** (std `+60%`) |
| **Aggregated OOF Accuracy (`N=2,064`)** | `0.9099` | **`0.9060`** | `-0.39 pp` |
| **Aggregated OOF Macro-F1 (`N=2,064`)** | `0.8529` | **`0.8335`** | **`-1.94 pp`** |
| **AMD** OOF F1 (`n=1,231`) | 0.9636 | 0.9651 | +0.15 pp |
| **DME** OOF F1 (`n=147`) | 0.7577 | 0.7738 | +1.61 pp |
| **ERM** OOF F1 (`n=155`) | 0.8208 | 0.7879 | **-3.29 pp** |
| **NO** OOF F1 (`n=332`) | 0.8926 | 0.8776 | -1.50 pp |
| **RAO** OOF F1 (`n=22`) | 0.9524 | 0.8421 | **-11.03 pp** |
| **RVO** OOF F1 (`n=101`) | 0.6927 | 0.7094 | +1.67 pp |
| **VID** OOF F1 (`n=76`) | 0.8904 | 0.8784 | -1.20 pp |

**Takeaway:** Compared with v1's frozen linear probe (`-11.18 pp` Macro-F1 leakage inflation), end-to-end fine-tuning with data augmentation learns more transferable disease features, reducing mean Macro-F1 inflation to **`-1.76 pp` CV / `-1.94 pp` OOF**. However, image-level splitting still severely overstates generalization on low-patient-count pathologies—most dramatically **`RAO` (`-11.03 pp` F1**, recall `0.9091` → `0.7273`, where OCTDL contains only 11 patients) and **`ERM` (`-3.29 pp` F1)**—and artificially compresses cross-fold Macro-F1 standard deviation by 38% (`±0.0251` vs. true cross-patient `±0.0402`).

## Headline Table 2 (Baseline Upgrade): v1 Patient-Level (Frozen) vs. v2 Patient-Level (Unbiased End-to-End)

All v1 numbers are loaded from [`results/v1_results.json`](results/v1_results.json) (archived from [`v1.0`](https://github.com/mgabr-dev/octdl-patient-leakage-benchmark/releases/tag/v1.0), single patient-level split, `N=408`, exact per-class F1 verified from its saved confusion matrix). All v2 numbers come from [`results/metrics.json`](results/metrics.json) (`patient_level`, unbiased 3/1/1 OOF, `N=2,064`).

![Side-by-side row-normalized confusion matrices comparing v1 frozen ResNet-18 patient-level split and v2 unbiased 5-fold end-to-end fine-tuned ResNet-18 OOF](results/confusion_matrix_v1_vs_v2.png)

| Metric / Class | v1 Patient-Level (Frozen ResNet-18 + LogReg) | v2 Patient-Level (Unbiased End-to-End 5-Fold) | Delta (v2 - v1) |
| :--- | :---: | :---: | :---: |
| Evaluation Scope (Shared Patients) | Single 80/20 fold, `N=408` (`0` overlap) | 3/1/1 5-Fold OOF, `N=2,064` (`0` overlap) | Full dataset, unbiased test |
| **Accuracy** | `0.8603` | **`0.9071 ± 0.0290`** (OOF: **`0.9060`**) | **`+4.68 pp`** (CV) / **`+4.57 pp`** (OOF) |
| **Macro-F1** | `0.7087` | **`0.8343 ± 0.0402`** (OOF: **`0.8335`**) | **`+12.56 pp`** (CV) / **`+12.48 pp`** (OOF) |
| **AMD** F1 (support `n`) | 0.9430 (`261`) | **0.9651** (`1,231`) | +2.21 pp |
| **DME** F1 (support `n`) | 0.5306 (`24`) | **0.7738** (`147`) | **+24.32 pp** |
| **ERM** F1 (support `n`) | 0.6316 (`25`) | **0.7879** (`155`) | **+15.63 pp** |
| **NO** F1 (support `n`) | 0.8571 (`69`) | **0.8776** (`332`) | +2.05 pp |
| **RAO** F1 (support `n`) | 0.6667 (`1`)* | **0.8421** (`22`) | **+17.54 pp** |
| **RVO** F1 (support `n`) | 0.5625 (`17`) | **0.7094** (`101`) | **+14.69 pp** |
| **VID** F1 (support `n`) | 0.7692 (`11`) | **0.8784** (`76`) | **+10.92 pp** |

*\*In v1's single patient-level fold, `RAO` had `n=1` true image plus 1 false positive (`precision=0.50`, `recall=1.00`, `F1=0.6667`). On the exact same 408-image Fold 1 test split, v2's unbiased checkpoint (trained on only 60% of the data) still increases Accuracy from `0.8603` → `0.9314` (`+7.11 pp`) and Macro-F1 from `0.7087` → `0.8827` (`+17.40 pp`).*

## Detailed v2 Results & Clinical Error Analysis

Executed end-to-end on an **NVIDIA GeForce RTX 5070 Laptop GPU** (`torch 2.11.0+cu128`, `AMP=True`, `seed=42`, total dual-regime runtime `845.5s`: `442.1s` patient-level + `400.9s` image-level).

### 1. Per-Fold Held-Out Test Results (Patient-Level Unbiased vs. Image-Level Leaky)

| Fold | Patient-Level Train/Val/Test | Patient-Level Overlap (`tr∩te` / `(tr∪va)∩te`) | Patient-Level Best Val F1 → Test Acc / Test Macro-F1 | Image-Level Overlap (`tr∩te` / `(tr∪va)∩te`) | Image-Level Best Val F1 → Test Acc / Test Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1,204 / 452 / 408 | 0 / 0 | 0.8720 → 0.9314 / 0.8827 | 234 / 257 | 0.8565 → 0.9153 / 0.8526 |
| 2 | 1,209 / 403 / 452 | 0 / 0 | 0.7979 → 0.8606 / 0.7788 | 238 / 261 | 0.8586 → 0.9201 / 0.8868 |
| 3 | 1,274 / 387 / 403 | 0 / 0 | 0.7955 → 0.9305 / 0.8451 | 232 / 260 | 0.8283 → 0.8814 / 0.8166 |
| 4 | 1,263 / 414 / 387 | 0 / 0 | 0.8686 → 0.9121 / 0.8539 | 240 / 264 | 0.8776 → 0.9225 / 0.8467 |
| 5 | 1,242 / 408 / 414 | 0 / 0 | 0.8972 → 0.9010 / 0.8109 | 241 / 272 | 0.8946 → 0.9102 / 0.8567 |
| **Mean ± Std** | — | **0 / 0** | **0.8462 → 0.9071 ± 0.0290 / 0.8343 ± 0.0402** | **237.0 ± 3.9 / 262.8 ± 5.7** | **0.8631 → 0.9099 ± 0.0166 / 0.8519 ± 0.0251** |

### 2. Full Per-Class OOF Classification Report — v2 Patient-Level Unbiased (`N = 2,064`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **AMD** (Age-Related Macular Degeneration) | 0.9864 | 0.9448 | 0.9651 | 1,231 |
| **DME** (Diabetic Macular Edema) | 0.7468 | 0.8027 | 0.7738 | 147 |
| **ERM** (Epiretinal Membrane) | 0.8239 | 0.7548 | 0.7879 | 155 |
| **NO** (Normal) | 0.8076 | 0.9608 | 0.8776 | 332 |
| **RAO** (Retinal Artery Occlusion) | 1.0000 | 0.7273 | 0.8421 | 22 |
| **RVO** (Retinal Vein Occlusion) | 0.7059 | 0.7129 | 0.7094 | 101 |
| **VID** (Vitreomacular Interface Disease) | 0.9028 | 0.8553 | 0.8784 | 76 |
| **Macro Avg** | **0.8534** | **0.8227** | **0.8335** | **2,064** |
| **Weighted Avg** | **0.9117** | **0.9060** | **0.9071** | **2,064** |

### 3. v2 Unbiased Patient-Level OOF Confusion Matrices

![Aggregated OOF Confusion Matrix Counts](results/confusion_matrix_v2_counts.png)

![Row-Normalized OOF Confusion Matrix Recall](results/confusion_matrix_v2_normalized.png)

### 4. Clinical Error Analysis (Grounded Strictly in the OOF Matrices)

- **Bidirectional RVO ↔ DME confusion:** The largest cross-pathology confusion pair in the unbiased OOF matrix is between **RVO** and **DME**—`17.8%` of `RVO` scans (`18/101`) are predicted as `DME`, and `9.5%` of `DME` scans (`14/147`) are predicted as `RVO`. Clinically, both RVO and DME commonly cause **intraretinal cystoid macular edema (CME) and macular thickening** on single cross-sectional structural OCT B-scans, where distinguishing underlying vascular etiology often requires fundus exam or OCTA perfusion imaging.
- **ERM missed as Normal (`NO`) and DME:** `9.7%` of `ERM` scans (`15/155`) are predicted as `NO` and `8.4%` (`13/155`) as `DME`; subtle epiretinal membranes with minimal foveal distortion can lose thin inner-surface hyperreflective detail after `224x224` resizing, while tractional macular thickening overlaps visually with `DME`. Similarly, `9.2%` of `VID` scans (`7/76`) are predicted as `ERM`, reflecting shared vitreoretinal interface involvement.
- **RAO sensitivity drop without patient leakage:** Under strict patient separation, `RAO` maintains `1.0000` precision (`0` false positives) and `0/22` confusions with `DME`—consistent with RAO presenting clinically with acute **inner retinal hyperreflectivity and inner retinal layer thickening from ischemia** (rather than cystoid macular edema). However, recall falls from `90.9%` (`20/22`, leaky) to `72.7%` (`16/22`, unbiased), with the 6 missed scans split evenly between `NO` (`3`) and `RVO` (`3`), reflecting the difficulty of generalizing across only 11 RAO patients.
- **AMD → NO false negatives:** `3.9%` of `AMD` scans (`48/1,231`) are predicted as `NO`, likely reflecting subtle early/intermediate drusen attenuated by downsampling to `224x224`.

## Repository Structure

```text
.
├── dataset.py            # OCTDL loader, transforms, and 3-way StratifiedGroupKFold / StratifiedKFold
├── model.py              # Unfrozen ImageNet-pretrained ResNet-18 with 7-class head
├── train.py              # Dual-regime 5-fold 3/1/1 CUDA + AMP training and unbiased OOF evaluation
├── evaluate.py           # Per-fold & OOF summary, leakage stats, and 300 DPI confusion matrix plots
├── plot_comparison.py    # Standalone script regenerating all 4 plots from results/*.json
├── requirements.txt      # Python dependencies
├── results/
│   ├── metrics.json                              # Full v2 patient-level & image-level metrics
│   ├── v1_results.json                           # Archived v1.0 metrics for standalone comparison
│   ├── confusion_matrix_v2_image_vs_patient.png  # v2 leaky vs. unbiased OOF comparison
│   ├── confusion_matrix_v1_vs_v2.png             # v1 frozen vs. v2 unbiased end-to-end comparison
│   ├── confusion_matrix_v2_counts.png            # v2 patient-level OOF integer counts
│   └── confusion_matrix_v2_normalized.png        # v2 patient-level OOF row-normalized recall
├── checkpoints/          # Saved best fold checkpoints per regime (gitignored)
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

3. **Run full dual-regime 5-fold 3-way training and OOF evaluation:**

   ```powershell
   python -u train.py --data-dir data --require-cuda --num-workers 2
   ```

4. **Regenerate all 4 high-resolution confusion matrix figures standalone:**

   ```powershell
   python plot_comparison.py
   ```

## Limitations

- **Structural OCT vs. OCTA scope:** OCTDL contains structural cross-sectional B-scan **OCT** images only, not **OCTA** (Optical Coherence Tomography Angiography) microvascular flow maps; single structural B-scans lack angiographic perfusion information that aids differentiation of retinal vascular occlusions (`RVO`, `RAO`) and `DME`, and these findings do not transfer to OCTA or multimodal OCT+OCTA pipelines.
- **60% training budget per fold:** Enforcing a strict 3-way (60% train / 20% val / 20% test) rotation eliminates early-stopping selection leakage at the cost of training each fold on 60% rather than 80% of the cohort (especially noticeable for rare `RAO` with only 11 total patients across 5 folds). Full nested cross-validation or external cohort validation would increase training data per outer fold.
- **Single-center cohort and 224×224 resizing:** All scans originate from a single clinical source/scanner (`Optovue Avanti RTVue XR`), evaluate top-level `disease` labels only (omitting `subcategory`/`condition`), and downsample anisotropic B-scans to `224x224`, which can attenuate subtle inner-retinal or drusen features.

## Dataset Citation

Kulyabin, M., Zhdanov, A., Nikiforova, A., et al. (2024). *OCTDL: Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods*. *Scientific Data*, 11, 365. DOI: [10.1038/s41597-024-03182-7](https://doi.org/10.1038/s41597-024-03182-7) · Dataset: [10.17632/sncdhf53xc.4](https://data.mendeley.com/datasets/sncdhf53xc/4) (CC BY 4.0).
