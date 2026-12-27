# OCTDL Patient-Leakage Benchmark (`v2.0`): 10-Seed 3-Way 5-Fold End-to-End ResNet-18

A leakage-free, reproducible PyTorch benchmark on the public **OCTDL** retinal OCT dataset (2,064 B-scans, 820 unique `patient_id` values in `OCTDL_labels.csv`, 7 disease classes, CC BY 4.0).
This release trains a fully unfrozen end-to-end `ResNet-18` with GPU Automatic Mixed Precision (`torch.amp`) under a strict **3-way 5-fold Train / Val / Test rotation (60% / 20% / 20%)** that separates early-stopping checkpoint selection from held-out test evaluation.
Across 10 matched dual-regime seeds (`seeds 1–10`, 100 folds total), naive image-level splitting exceeds patient-level splitting by an average of **+3.64 pp in 7-class OOF Macro-F1** (range `+2.12` to `+7.02 pp`, `10/10` seeds) and **+3.31 pp in 6-class OOF Macro-F1 excluding RAO** (range `+1.76` to `+6.15 pp`, `10/10` seeds), while `RAO` drops from an average of `18.7` to `16.7` correct out of `22` scans (range `17–21` vs. `15–19`; `20` vs. `16` correct out of `22` on seed 42).

> **Version Archive:** The original v1 frozen-feature baseline and single-split patient-leakage study (252 leaked patients and an `-11.18 pp` Macro-F1 gap) is archived under the [`v1.0` release](https://github.com/mgabr-dev/octdl-patient-leakage-benchmark/releases/tag/v1.0).

## Key Methodological Design (Zero Patient Leakage & Zero Selection Leakage)

In standard 2-way k-fold cross-validation, selecting the best early-stopping epoch on the same validation fold used to report final metrics introduces optimistic model-selection bias. To separate model selection from final evaluation, every fold `k ∈ {0, 1, 2, 3, 4}` follows a 3-way rotation:

- **Test fold (`k`, 20%):** Strictly untouched during training, class-weight computation, and early-stopping checkpoint selection; evaluated **once** with the selected best checkpoint to generate Out-of-Fold (OOF) predictions across all 2,064 images.
- **Validation fold (`(k + 1) % 5`, 20%):** Used exclusively for early stopping (`patience=5`) and saving the best epoch checkpoint based on validation Macro-F1.
- **Training folds (remaining 3 folds, 60%):** Used exclusively for gradient updates and computing fold-specific balanced `CrossEntropyLoss` weights.

In the **patient-level** regime (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`), explicit assertions verify **zero `patient_id` overlap across all three pairs** (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`) in every fold. In the matched **image-level** regime (`StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`), identical 60/20/20 proportions and hyperparameters are used while ignoring `patient_id`, leaking a mean of **`233.8` patients** (range `215–251`) between `train` and `test` and **`263.4` patients** (range `245–278`) between `train ∪ val` and `test` across the 50 image-level folds (10 seeds × 5 folds).

Separating the validation fold from the test fold gives a **rough estimate** of early-stopping selection bias (`val_macro_f1_best − test_macro_f1`): on seed 42 the 5-fold mean difference is `+1.20 pp` (`0.8462` vs. `0.8343`), but individual folds vary widely from `-4.96 pp` to `+8.63 pp` (`[-0.0107, +0.0191, -0.0496, +0.0147, +0.0863]`). Across all 50 patient-level folds (`seeds 1–10`), the mean difference is `+2.09 pp` with single-fold differences ranging from `-17.80 pp` to `+20.98 pp` (image-level 50-fold mean `+1.88 pp`, range `-7.61 pp` to `+8.27 pp`).

## What Changed (v1 → v2)

- **10-seed matched dual-regime benchmark:** Added a resumable multi-seed runner (`run_multi_seed.py`) executing 10 paired seeds (`1..10`) across both image-level (leaky) and patient-level (unbiased) 5-fold regimes, reporting strictly descriptive paired statistics (mean gap, min–max range, and seed win count) without invalid significance tests across resampled splits.
- **3-way Train / Val / Test rotation:** Replaced single-split evaluation with a 5-fold 60/20/20 rotation separating early-stopping validation from untouched test evaluation across all 2,064 images.
- **End-to-end ResNet-18 fine-tuning:** Replaced v1's frozen ImageNet `ResNet-18` + `LogisticRegression` linear probe with a fully unfrozen `ResNet-18` (`fc` replaced for 7 classes) trained with `AdamW(lr=1e-4, weight_decay=1e-4)` and `CosineAnnealingLR(T_max=20)`.
- **CUDA GPU + Automatic Mixed Precision:** Trained on an **NVIDIA GeForce RTX 5070 Laptop GPU** (`torch 2.11.0+cu128`, `AMP=True`) using `torch.amp.autocast` and `GradScaler`, with deterministic one-time `224x224` RAM preloading (`48m 07s` / `2,887.2s` total for all 10 seeds = 100 folds; `845.5s` for the seed-42 reference run).
- **Fold-train-only class weights & augmentations:** Computed balanced `CrossEntropyLoss` weights strictly on each fold's 3-fold training split and applied `RandomHorizontalFlip(p=0.5)` and `RandomRotation(10)` augmentations to training splits only (deterministic `224x224` ImageNet normalization for validation and test).

## Headline Table 1 (Core Research Question): 10-Seed Image-Level (Leaky) vs. Patient-Level (Unbiased)

All numbers below come directly from [`results/multi_seed_summary.json`](results/multi_seed_summary.json) (`seeds 1–10`, 3-way 5-fold OOF across all `2,064` images per seed). Because all 10 seeds reuse the same 820 OCTDL patients, only descriptive paired summaries are reported (no p-values).

![10-seed paired leakage gap comparing image-level and patient-level 3-way 5-fold OOF Macro-F1 across all 7 classes and 6 classes excluding RAO](results/multi_seed_leakage_gap.png)

### 10-Seed Descriptive Paired Summary (`Gap = Image − Patient`)

| Metric / Class | Image-Level Mean (Min–Max) | Patient-Level Mean (Min–Max) | Mean Gap (Min–Max) | Seeds `Image > Patient` |
| :--- | :---: | :---: | :---: | :---: |
| **OOF Accuracy (`N=2,064`)** | `0.9167` (`0.9113–0.9239`) | **`0.9003`** (`0.8866–0.9128`) | **`+1.64 pp`** (`+0.48` to `+3.20 pp`) | **`10/10`** |
| **OOF Macro-F1 (All 7 classes)** | `0.8604` (`0.8488–0.8771`) | **`0.8240`** (`0.7956–0.8395`) | **`+3.64 pp`** (`+2.12` to `+7.02 pp`) | **`10/10`** |
| **OOF Macro-F1 (6 classes, ex-RAO)** | `0.8522` (`0.8438–0.8725`) | **`0.8191`** (`0.7931–0.8366`) | **`+3.31 pp`** (`+1.76` to `+6.15 pp`) | **`10/10`** |
| **RAO Correct (out of 22, 11 pts)** | `18.7` (`17–21`) | **`16.7`** (`15–19`) | **`+2.0` scans** (`-1` to `+6` scans) | **`7/10`** *(1 pat>img, 2 tied)* |
| **AMD** OOF F1 (`n=1,231`) | `0.9655` (`0.9642–0.9674`) | `0.9600` (`0.9562–0.9665`) | `+0.55 pp` (`+0.04` to `+0.87 pp`) | `10/10` |
| **DME** OOF F1 (`n=147`) | `0.8055` (`0.7930–0.8259`) | `0.7544` (`0.7181–0.7751`) | **`+5.11 pp`** (`+1.79` to `+7.87 pp`) | **`10/10`** |
| **ERM** OOF F1 (`n=155`) | `0.8560` (`0.8235–0.8831`) | `0.8066` (`0.7588–0.8456`) | **`+4.94 pp`** (`-0.78` to `+10.94 pp`) | `9/10` |
| **NO** OOF F1 (`n=332`) | `0.8857` (`0.8762–0.8992`) | `0.8766` (`0.8610–0.8964`) | `+0.91 pp` (`-1.43` to `+3.68 pp`) | `7/10` |
| **RAO** OOF F1 (`n=22`) | `0.9093` (`0.8718–0.9524`) | `0.8532` (`0.8108–0.9268`) | **`+5.61 pp`** (`-0.62` to `+12.25 pp`) | `8/10` *(1 pat>img, 1 tied)* |
| **RVO** OOF F1 (`n=101`) | `0.7318` (`0.7024–0.7795`) | `0.6952` (`0.6535–0.7404`) | **`+3.66 pp`** (`+0.19` to `+6.65 pp`) | **`10/10`** |
| **VID** OOF F1 (`n=76`) | `0.8689` (`0.8497–0.8974`) | `0.8221` (`0.7763–0.8609`) | **`+4.68 pp`** (`-0.91` to `+10.35 pp`) | `8/10` |

### Key Takeaways from the 10-Seed Benchmark

- **Leakage persists outside RAO in every seed:** Excluding `RAO` leaves `+3.31 pp` of the `+3.64 pp` Macro-F1 gap intact (`10/10` seeds), driven primarily by consistent minority-pathology inflation on **DME** (`+5.11 pp`, `10/10` seeds), **ERM** (`+4.94 pp`, `9/10` seeds), **VID** (`+4.68 pp`, `8/10` seeds), and **RVO** (`+3.66 pp`, `10/10` seeds).
- **Plain RAO counts show both leakage and small-sample noise:** Across seeds 1–10, `RAO` averages `18.7` correct out of `22` (range `17–21`) under image-level splitting vs. `16.7` out of `22` (range `15–19`) under patient-level splitting (`+2.0` scans on average, ranging from `-1` to `+6`; `7/10` seeds image > patient). On the seed-42 reference run (`results/metrics.json`), `RAO` dropped from `20` to `16` correct out of `22`.
- **v1 vs. v2 leakage gaps cannot be directly compared:** v1's `-11.18 pp` Macro-F1 gap and v2's `~2–4 pp` gap (seed 42: `-1.94 pp` OOF; 10-seed average: `-3.64 pp` OOF) **cannot be directly compared**, because v1 used a single 80/20 split and a different (frozen ImageNet + linear) model rather than an end-to-end 3-way 5-fold CNN.

### Per-Seed Breakdown (`seeds 1–10`)

| Seed | Image OOF Acc | Patient OOF Acc | Acc Gap | Image 7-Cls F1 | Patient 7-Cls F1 | 7-Cls Gap | Image 6-Cls (ex-RAO) F1 | Patient 6-Cls (ex-RAO) F1 | 6-Cls Gap | RAO Correct (`Img` / `Pat` of 22) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.9176 | 0.9128 | +0.48 pp | 0.8607 | 0.8395 | +2.12 pp | 0.8542 | 0.8366 | +1.76 pp | 18 / 18 |
| 2 | 0.9191 | 0.9021 | +1.70 pp | 0.8631 | 0.8334 | +2.97 pp | 0.8569 | 0.8319 | +2.50 pp | 18 / 16 |
| 3 | 0.9113 | 0.9036 | +0.77 pp | 0.8525 | 0.8311 | +2.14 pp | 0.8438 | 0.8244 | +1.94 pp | 19 / 17 |
| 4 | 0.9152 | 0.8953 | +1.99 pp | 0.8494 | 0.8155 | +3.39 pp | 0.8457 | 0.8051 | +4.05 pp | 17 / 18 |
| 5 | 0.9133 | 0.8953 | +1.80 pp | 0.8488 | 0.8174 | +3.14 pp | 0.8450 | 0.8133 | +3.17 pp | 17 / 16 |
| 6 | 0.9186 | 0.8983 | +2.03 pp | 0.8623 | 0.8111 | +5.12 pp | 0.8516 | 0.8112 | +4.04 pp | 19 / 15 |
| 7 | 0.9186 | 0.8866 | +3.20 pp | 0.8658 | 0.7956 | +7.02 pp | 0.8545 | 0.7931 | +6.15 pp | 21 / 15 |
| 8 | 0.9138 | 0.9012 | +1.26 pp | 0.8600 | 0.8369 | +2.31 pp | 0.8489 | 0.8219 | +2.70 pp | 19 / 19 |
| 9 | 0.9239 | 0.9046 | +1.93 pp | 0.8771 | 0.8320 | +4.51 pp | 0.8725 | 0.8290 | +4.35 pp | 19 / 17 |
| 10 | 0.9157 | 0.9031 | +1.26 pp | 0.8641 | 0.8273 | +3.68 pp | 0.8494 | 0.8249 | +2.45 pp | 20 / 16 |
| **Mean** | **0.9167** | **0.9003** | **+1.64 pp** | **0.8604** | **0.8240** | **+3.64 pp** | **0.8522** | **0.8191** | **+3.31 pp** | **18.7 / 16.7** |

## Headline Table 2 (Baseline Upgrade): v1 Patient-Level (Frozen) vs. v2 Patient-Level (Unbiased End-to-End)

All v1 numbers come from [`results/v1_results.json`](results/v1_results.json) (archived from [`v1.0`](https://github.com/mgabr-dev/octdl-patient-leakage-benchmark/releases/tag/v1.0), single patient-level split, `N=408`, exact per-class F1 computed from its saved confusion matrix). v2 shows both the 10-seed unbiased patient-level OOF mean (min–max) from [`results/multi_seed_summary.json`](results/multi_seed_summary.json) and the seed-42 reference run from [`results/metrics.json`](results/metrics.json) (`N=2,064`).

![Side-by-side row-normalized confusion matrices comparing v1 frozen ResNet-18 patient-level split and v2 unbiased 5-fold end-to-end fine-tuned ResNet-18 OOF](results/confusion_matrix_v1_vs_v2.png)

| Metric / Class | v1 Patient-Level (Frozen, `N=408`) | v2 Patient-Level Seed 42 OOF (`N=2,064`) | v2 Patient-Level 10-Seed Mean (Min–Max) | Delta (10-Seed Mean − v1) |
| :--- | :---: | :---: | :---: | :---: |
| **OOF Accuracy** | `0.8603` | `0.9060` *(5-fold: `0.9071 ± 0.0290`)* | **`0.9003`** (`0.8866–0.9128`) | **`+4.00 pp`** |
| **OOF Macro-F1 (7 classes)** | `0.7087` | `0.8335` *(5-fold: `0.8343 ± 0.0402`)* | **`0.8240`** (`0.7956–0.8395`) | **`+11.53 pp`** |
| **AMD** F1 (`n=261` / `1,231`) | `0.9430` | `0.9651` | **`0.9600`** (`0.9562–0.9665`) | `+1.70 pp` |
| **DME** F1 (`n=24` / `147`) | `0.5306` | `0.7738` | **`0.7544`** (`0.7181–0.7751`) | **`+22.38 pp`** |
| **ERM** F1 (`n=25` / `155`) | `0.6316` | `0.7879` | **`0.8066`** (`0.7588–0.8456`) | **`+17.50 pp`** |
| **NO** F1 (`n=69` / `332`) | `0.8571` | `0.8776` | **`0.8766`** (`0.8610–0.8964`) | `+1.95 pp` |
| **RAO** F1 (`n=1`* / `22`) | `0.6667` | `0.8421` | **`0.8532`** (`0.8108–0.9268`) | **`+18.65 pp`** |
| **RVO** F1 (`n=17` / `101`) | `0.5625` | `0.7094` | **`0.6952`** (`0.6535–0.7404`) | **`+13.27 pp`** |
| **VID** F1 (`n=11` / `76`) | `0.7692` | `0.8784` | **`0.8221`** (`0.7763–0.8609`) | **`+5.29 pp`** |

*\*In v1's single patient-level fold, `RAO` had `n=1` true image plus 1 false positive (`precision=0.50`, `recall=1.00`, `F1=0.6667`).*

## Seed-42 Reference Details & Clinical Error Analysis

### 1. Seed-42 Side-by-Side Confusion Matrix (Image-Level vs. Patient-Level OOF)

![Side-by-side row-normalized OOF confusion matrices comparing v2 image-level leaky split and v2 patient-level unbiased split on seed 42](results/confusion_matrix_v2_image_vs_patient.png)

### 2. Seed-42 Per-Fold Held-Out Test Results (`results/metrics.json`)

| Fold | Patient-Level Train/Val/Test | Patient-Level Overlap (`tr∩te` / `(tr∪va)∩te`) | Patient-Level Best Val F1 → Test Acc / Test Macro-F1 | Image-Level Overlap (`tr∩te` / `(tr∪va)∩te`) | Image-Level Best Val F1 → Test Acc / Test Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1,204 / 452 / 408 | 0 / 0 | 0.8720 → 0.9314 / 0.8827 | 234 / 257 | 0.8565 → 0.9153 / 0.8526 |
| 2 | 1,209 / 403 / 452 | 0 / 0 | 0.7979 → 0.8606 / 0.7788 | 238 / 261 | 0.8586 → 0.9201 / 0.8868 |
| 3 | 1,274 / 387 / 403 | 0 / 0 | 0.7955 → 0.9305 / 0.8451 | 232 / 260 | 0.8283 → 0.8814 / 0.8166 |
| 4 | 1,263 / 414 / 387 | 0 / 0 | 0.8686 → 0.9121 / 0.8539 | 240 / 264 | 0.8776 → 0.9225 / 0.8467 |
| 5 | 1,242 / 408 / 414 | 0 / 0 | 0.8972 → 0.9010 / 0.8109 | 241 / 272 | 0.8946 → 0.9102 / 0.8567 |
| **Mean ± Std** | — | **0 / 0** | **0.8462 → 0.9071 ± 0.0290 / 0.8343 ± 0.0402** | **237.0 ± 3.9 / 262.8 ± 5.7** | **0.8631 → 0.9099 ± 0.0166 / 0.8519 ± 0.0251** |

### 3. Seed-42 Full Per-Class OOF Classification Report — Patient-Level Unbiased (`N = 2,064`)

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

### 4. Seed-42 Unbiased Patient-Level OOF Confusion Matrices

![Aggregated OOF Confusion Matrix Counts](results/confusion_matrix_v2_counts.png)

![Row-Normalized OOF Confusion Matrix Recall](results/confusion_matrix_v2_normalized.png)

### 5. Clinical Error Analysis (Grounded Strictly in the Saved Confusion Matrices)

- **Bidirectional RVO ↔ DME confusion:** The largest cross-pathology error pair is between **RVO** and **DME**—on seed 42, `17.8%` of `RVO` scans (`18/101`) are predicted as `DME` and `9.5%` of `DME` scans (`14/147`) are predicted as `RVO` (similarly across all 10 summed patient-level seeds: `144/1,010` RVO → DME [`14.3%`] and `195/1,470` DME → RVO [`13.3%`]). Clinically, both RVO and DME frequently produce **intraretinal cystoid macular edema (CME) and macular thickening** on single cross-sectional structural OCT B-scans, where distinguishing underlying vascular etiology often requires fundus examination or OCTA perfusion imaging.
- **ERM vs. Normal (`NO`) and DME:** On seed 42, `9.7%` of `ERM` scans (`15/155`) are predicted as `NO` and `8.4%` (`13/155`) as `DME` (10-seed summed patient-level: `130/1,550` [`8.4%`] as `NO`, `73/1,550` [`4.7%`] as `DME`); subtle epiretinal membranes can lose thin inner-surface hyperreflective detail after `224x224` resizing, while tractional macular thickening overlaps with `DME`. Similarly, `7/76` (`9.2%`) of `VID` scans on seed 42 (`55/760` [`7.2%`] across 10 seeds) are predicted as `ERM`, reflecting shared vitreoretinal interface involvement.
- **RAO error profile:** Clinically, `RAO` presents primarily with acute **inner retinal hyperreflectivity and inner retinal layer thickening from ischemia** (rather than cystoid macular edema). Consistently, `0/22` `RAO` scans on seed 42 (and only `4/220` [`1.8%`] across all 10 patient-level seeds) are predicted as `DME`. On seed 42, `RAO` achieves `16/22` correct (`1.0000` precision, `0` false positives) with the 6 missed scans split between `NO` (`3`) and `RVO` (`3`); across all 10 patient-level seeds (`220` OOF evaluations), `167/220` (`75.9%`) are correct with misses primarily predicted as `NO` (`33`) and `RVO` (`14`).
- **AMD → NO false negatives:** `3.9%` of `AMD` scans (`48/1,231`) on seed 42 (`472/12,310` [`3.8%`] across 10 seeds) are predicted as `NO`, consistent with subtle early/intermediate drusen attenuated by `224x224` resizing.

## Related Work

- Tampu, I. E., Eklund, A., & Haj-Hosseini, N. (2022). *Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images*. *Scientific Data*, 9, 580. https://doi.org/10.1038/s41597-022-01618-6

## Repository Structure

```text
.
├── .gitignore            # Excludes data/, checkpoints/, .venv/, backups, and weights
├── dataset.py            # OCTDL loader, 224x224 preloader, augmentations, and 3-way fold generator
├── model.py              # Unfrozen ImageNet-pretrained ResNet-18 with 7-class head
├── train.py              # Single-seed dual-regime 5-fold 3/1/1 CUDA + AMP training script
├── run_multi_seed.py     # Resumable 10-seed runner (seeds 1..10) + descriptive aggregator
├── evaluate.py           # Per-fold & OOF summary, leakage stats, and 300 DPI plotting helpers
├── plot_comparison.py    # Standalone script regenerating all 5 plots from results/*.json
├── requirements.txt      # Python dependencies
├── results/
│   ├── metrics.json                              # Seed-42 dual-regime 3-way 5-fold metrics
│   ├── multi_seed_summary.json                   # 10-seed descriptive paired summary (no p-values)
│   ├── v1_results.json                           # Archived v1.0 metrics for standalone comparison
│   ├── seeds/
│   │   └── metrics_seed_{1..10}.json             # Individual per-seed dual-regime outputs
│   ├── multi_seed_leakage_gap.png                # 10-seed 7-class & 6-class (ex-RAO) gap plot
│   ├── confusion_matrix_v2_image_vs_patient.png  # Seed-42 leaky vs. unbiased OOF comparison
│   ├── confusion_matrix_v1_vs_v2.png             # v1 frozen vs. v2 unbiased end-to-end comparison
│   ├── confusion_matrix_v2_counts.png            # Seed-42 patient-level OOF integer counts
│   └── confusion_matrix_v2_normalized.png        # Seed-42 patient-level OOF row-normalized recall
├── checkpoints/          # Saved best fold checkpoints per seed & regime (gitignored)
└── data/                 # Local OCTDL dataset (gitignored)
```

## Setup & Run Commands

**Hardware & Runtime Reference:** Tested on an **NVIDIA GeForce RTX 5070 Laptop GPU** (8 GB VRAM, `torch 2.11.0+cu128`, CUDA `torch.amp`). With one-time `224x224` RAM preloading, all 10 dual-regime seeds (100 folds total) completed in **`2,887.2s` (~48 min)** (~4.8 min/seed).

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

3. **Run the 10-seed matched dual-regime benchmark (resumable):**

   ```powershell
   python -u run_multi_seed.py --data-dir data --require-cuda
   ```

4. **(Optional) Run a single seed (e.g., seed 42 reference):**

   ```powershell
   python -u train.py --data-dir data --seed 42 --output-json results/metrics.json --require-cuda
   ```

5. **Regenerate all 5 high-resolution figures standalone:**

   ```powershell
   python plot_comparison.py
   ```

## Limitations

- **Repeated seeds are not independent patients:** Running 10 seeds (`1..10`) resamples the exact same **820 OCTDL patients** rather than collecting new independent patients; consequently, paired statistical significance tests (such as paired t-tests or Wilcoxon tests across seeds) would be invalid and are intentionally omitted in favor of descriptive mean, min–max range, and seed win counts.
- **Persistent RAO small-sample noise:** `RAO` contains only **11 patients (22 scans)** across the entire dataset, so its score stays noisy (ranging from `15` to `19` correct out of `22` across patient-level seeds, with paired gaps from `-1` to `+6` scans) regardless of how many seeds are run.
- **Structural OCT vs. OCTA scope:** OCTDL contains structural cross-sectional B-scan **OCT** images only, not **OCTA** (Optical Coherence Tomography Angiography) microvascular flow maps; single structural B-scans lack angiographic perfusion information that aids differentiation of retinal vascular occlusions (`RVO`, `RAO`) and `DME`, and these findings do not transfer to OCTA or multimodal OCT+OCTA workflows.
- **60% training budget per fold:** Enforcing a 3-way (60% train / 20% val / 20% test) rotation separates early stopping from test evaluation at the cost of training each fold on 60% rather than 80% of the cohort. Full nested cross-validation or external multi-center validation would provide larger training folds and external generalization estimates.
- **Single-center cohort and 224×224 resizing:** All scans originate from a single clinical source/scanner (`Optovue Avanti RTVue XR`), evaluate top-level `disease` labels only (omitting `subcategory`/`condition`), and downsample anisotropic B-scans to `224x224`, which can attenuate subtle inner-retinal or drusen features.

## Dataset Citation

Kulyabin, M., Zhdanov, A., Nikiforova, A., et al. (2024). *OCTDL: Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods*. *Scientific Data*, 11, 365. DOI: [10.1038/s41597-024-03182-7](https://doi.org/10.1038/s41597-024-03182-7) · Dataset: [10.17632/sncdhf53xc.4](https://data.mendeley.com/datasets/sncdhf53xc/4) (CC BY 4.0).
