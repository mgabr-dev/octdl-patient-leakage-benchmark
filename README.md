# Patient-Level Leakage and Class Imbalance in Retinal OCT Classification (OCTDL)

A minimal, reproducible benchmark evaluating image-level vs. patient-level train/test splits on the public **OCTDL** retinal OCT dataset (2,064 B-scans, 7 disease classes, CC BY 4.0).
Frozen ImageNet-pretrained `ResNet-18` embeddings (512-D) are classified with `LogisticRegression(class_weight="balanced", max_iter=1000)` across matched 80/20 splits (`seed=42`).
The experiment quantifies both patient-leakage inflation under naive image-level splitting and the distortion of overall Accuracy under clinical class imbalance.

## Key Findings

- **Patient leakage substantially inflates performance:** A stratified image-level 80/20 split leaks **252 patients** across train and test, overstating generalization by **+11.18 pp in Macro-F1** (`0.8205` vs. `0.7087`) and **+3.80 pp in Accuracy** (`0.8983` vs. `0.8603`).
- **Accuracy masks weak minority-class recall:** Under zero patient overlap, Accuracy remains high at **86.03%**, while Macro-F1 falls to **70.87%** (-15.16 pp gap), driven by missed vascular/edematous pathologies (**RVO** recall `0.5294`, **DME** recall `0.5417`).
- **Rare-class estimates are high-variance:** `RAO` comprises only 22 images (11 patients) in total and `n=1` image in the patient-level test fold, making single-split rare-class recall unreliable.

## Results

All values are taken directly from [`results.json`](results.json) (`seed=42`, `device=cpu`, 2,064 images, 820 unique `patient_id` values in `OCTDL_labels.csv`; per-disease patient counts sum to 821 because 1 patient appears in two disease categories).

![Side-by-side confusion matrices for random stratified split and patient-level group split on OCTDL](confusion_matrices.png)

### 1. Overall Metrics

| Metric | Random Stratified (Image-Level) | Patient-Level Group (Zero Overlap) | Delta (Patient - Random) |
| :--- | :---: | :---: | :---: |
| Train / Test Images | 1,651 / 413 | 1,656 / 408 | — |
| Train / Test Patients | 754 / 318 | 658 / 162 | — |
| **Shared Patients (Leakage)** | **252** | **0** | **-252** |
| **Accuracy** | **0.8983** | **0.8603** | **-0.0380 (-3.80 pp)** |
| **Macro-F1** | **0.8205** | **0.7087** | **-0.1118 (-11.18 pp)** |

### 2. Per-Class Recall

| Disease | Total Images (%) | Random Recall (n) | Patient-Level Recall (n) | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **AMD** (Age-Related Macular Degeneration) | 1,231 (59.6%) | 0.9593 (246) | 0.9195 (261) | -3.98 pp |
| **NO** (Normal) | 332 (16.1%) | 0.9403 (67) | 0.8696 (69) | -7.07 pp |
| **ERM** (Epiretinal Membrane) | 155 (7.5%) | 0.7419 (31) | 0.7200 (25) | -2.19 pp |
| **DME** (Diabetic Macular Edema) | 147 (7.1%) | 0.6000 (30) | 0.5417 (24) | -5.83 pp |
| **RVO** (Retinal Vein Occlusion) | 101 (4.9%) | 0.6500 (20) | 0.5294 (17) | -12.06 pp |
| **VID** (Vitreomacular Interface Disease) | 76 (3.7%) | 1.0000 (15) | 0.9091 (11) | -9.09 pp |
| **RAO** (Retinal Artery Occlusion) | 22 (1.1%) | 0.7500 (4) | 1.0000 (1) | +25.00 pp* |

*\*`RAO` has `n=1` image in the patient-level test fold (`1/1`); interpret with caution.*

## Why Accuracy Misleads Under Class Imbalance

`AMD` alone represents **59.6%** of OCTDL (1,231 / 2,064), and `AMD` + `NO` together account for **75.7%** (1,563 / 2,064). Because overall Accuracy weights every image equally, strong recall on the two majority classes (`AMD` `0.9195`, `NO` `0.8696`) produces an ostensibly strong **86.03%** patient-level Accuracy despite missing nearly half of **RVO** (`0.5294`) and **DME** (`0.5417`) cases. In imbalanced clinical screening cohorts, Macro-F1, per-class recall, and confusion matrices must be reported alongside Accuracy.

## Experimental Protocol

- **Feature extractor:** Frozen `ResNet-18` (`ResNet18_Weights.DEFAULT`, `fc` replaced with `nn.Identity()`), evaluated once per image using standard ImageNet transforms (no dataset-fitted normalization).
- **Classifier:** `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)`.
- **Splits (`seed=42`):**
  - *Random split:* `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`.
  - *Patient-level split:* First fold of `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `patient_id`, verified via assertion to have zero patient overlap.
- **Dataset citation:** Kulyabin et al. (2024), *OCTDL: Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods*, *Scientific Data* 11, 365 ([Mendeley Data v4, DOI: 10.17632/sncdhf53xc.4](https://data.mendeley.com/datasets/sncdhf53xc/4), CC BY 4.0).

## Setup & Run Commands

1. **Create a virtual environment and install dependencies:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   *(`experiment.py` automatically uses CUDA if available and falls back to CPU otherwise. To run on an NVIDIA GPU, install a matching CUDA build of `torch` and `torchvision` from [pytorch.org](https://pytorch.org/get-started/locally/) before `pip install -r requirements.txt`.)*

2. **Download and extract OCTDL into `./data/`:**

   Download `OCTDL_labels.csv` and `OCTDL.zip` from https://data.mendeley.com/datasets/sncdhf53xc/4 into `./data/`, then extract:

   ```powershell
   .\.venv\Scripts\python.exe -c "import zipfile; zipfile.ZipFile('data/OCTDL.zip').extractall('data')"
   ```

3. **Run the experiment:**

   ```powershell
   .\.venv\Scripts\python.exe experiment.py
   ```

   Outputs are written to `results.json` and `confusion_matrices.png`.

## Limitations

- **Single 80/20 split and `RAO` (`n=1`) variance:** Evaluating one fold yields very small test support for rare classes—most notably `RAO` (22 images / 11 patients overall, `n=1` in the patient-level test set). Full 5-fold patient-level cross-validation is needed to report variance across folds.
- **Structural OCT vs. OCTA scope:** OCTDL contains structural cross-sectional B-scan **OCT** images only, not **OCTA** (Optical Coherence Tomography Angiography) microvascular/perfusion maps. Vascular occlusions such as `RVO`, `RAO`, and `DME` often rely clinically on angiographic perfusion findings not captured by single structural B-scans, and these results do not transfer to OCTA or multimodal OCT+OCTA pipelines.
- **Frozen ImageNet backbone without OCT fine-tuning:** A frozen `ResNet-18` with a default linear head provides a clean, fast baseline, but excludes end-to-end OCT fine-tuning, retinal-specific preprocessing/augmentation, and hyperparameter tuning.
- **Single-center cohort and coarse labels:** OCTDL originates from a single clinical source/scanner and is evaluated here on 7 top-level `disease` labels only (omitting `subcategory` and `condition`), without external multi-center validation or probability calibration analysis.
