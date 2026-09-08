# EuroSAT Land Cover Classification with ResNet18

Transfer learning project that fine-tunes a ResNet18 convolutional neural network to classify Sentinel-2 satellite imagery into 10 land-cover categories using the EuroSAT RGB dataset.

## Key Results

| Metric | Score |
|---|---|
| **Test Accuracy** | **98.81%** (4,050 test images) |
| **Macro F1** | **98.77%** |
| **Weighted F1** | **98.82%** |

- 27,000 images, 10 classes
- Stratified split: 70% train / 15% validation / 15% test (18,900 / 4,050 / 4,050)
- Best checkpoint selected at epoch 17 (lowest validation loss); training stopped early at epoch 24

All metrics are computed on the held-out test set and are available verbatim in [`outputs/classification_report.txt`](outputs/classification_report.txt).

## Problem / Objective

Land-cover classification from satellite imagery is a supervised multi-class image classification problem: given a small RGB patch of a Sentinel-2 scene, predict which of 10 land-cover types it shows (e.g., annual crop, forest, residential area, river).

The objective of this project is to show that a ResNet18 pretrained on ImageNet can be adapted to this domain with transfer learning, achieving high accuracy on a modest dataset by reusing general visual features learned from natural images. The pipeline covers the full ML workflow: dataset validation, stratified splitting, augmentation, fine-tuning, early stopping, test-set evaluation, and error analysis.

## Dataset

**EuroSAT RGB** — 27,000 georeferenced RGB image patches (originally 64x64 pixels) derived from Sentinel-2 satellite scenes, labeled with 10 land-cover classes.

The dataset is not included in this repository (large file size). Download it separately and place it under `dataset/EuroSAT/` as shown below.

### Class Distribution

| Class | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| AnnualCrop | 3,000 | 2,100 | 450 | 450 |
| Forest | 3,000 | 2,100 | 450 | 450 |
| HerbaceousVegetation | 3,000 | 2,100 | 450 | 450 |
| Highway | 2,500 | 1,750 | 375 | 375 |
| Industrial | 2,500 | 1,750 | 375 | 375 |
| Pasture | 2,000 | 1,400 | 300 | 300 |
| PermanentCrop | 2,500 | 1,750 | 375 | 375 |
| Residential | 3,000 | 2,100 | 450 | 450 |
| River | 2,500 | 1,750 | 375 | 375 |
| SeaLake | 3,000 | 2,100 | 450 | 450 |
| **Total** | **27,000** | **18,900** | **4,050** | **4,050** |

The split is stratified per class (`random_state=42`), so every class keeps the same 70/15/15 proportion. Source: [`outputs/dataset_distribution.csv`](outputs/dataset_distribution.csv).

### Expected Dataset Structure

```
dataset/
└── EuroSAT/
    ├── AnnualCrop/
    ├── Forest/
    ├── HerbaceousVegetation/
    ├── Highway/
    ├── Industrial/
    ├── Pasture/
    ├── PermanentCrop/
    ├── Residential/
    ├── River/
    └── SeaLake/
```

Each class folder contains the corresponding `.jpg` images.

## Methodology

```
Dataset
   ↓
Stratified Split (70/15/15, seeded)
   ↓
Preprocessing & Augmentation (train only: flip, rotation)
   ↓
ResNet18 Transfer Learning (ImageNet weights, new 10-class head)
   ↓
Training (Adam, ReduceLROnPlateau, early stopping)
   ↓
Validation / Model Selection (best validation loss)
   ↓
Test Evaluation (accuracy, precision, recall, F1, confusion matrix)
   ↓
Error Analysis (top misclassified pairs)
```

- The validation set drives model selection and early stopping. The test set is reserved for final evaluation and is not used for training, hyperparameter adjustment, early stopping, or model selection.
- Training and validation/test images never overlap (verified: zero path overlap across `outputs/train.csv`, `outputs/val.csv`, `outputs/test.csv`).

## Preprocessing & Augmentation

All images are resized from 64x64 to 224x224 to match the ResNet18 input size, converted to tensors, and normalized with ImageNet statistics (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`).

**Training transform** (includes random augmentation):

- Resize to 224x224
- RandomHorizontalFlip
- RandomRotation(10 degrees)
- ImageNet normalization

**Validation / test transform** (deterministic, no random augmentation):

- Resize to 224x224
- ImageNet normalization

Augmentation is applied to training images only, so validation and test metrics are computed on unmodified (resized, normalized) images.

## Model

- **Architecture:** ResNet18 with pretrained ImageNet weights (`ResNet18_Weights.IMAGENET1K_V1`)
- **Modification:** final fully connected layer replaced with a new head mapping 512 features to 10 EuroSAT classes
- **Input:** 224 x 224 x 3
- **Total parameters:** 11,181,642 (all trainable)
- **New FC head:** (512 + 1) x 10 = 5,130 parameters

Source: [`outputs/model_summary.txt`](outputs/model_summary.txt).

## Training Configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Batch size | 32 |
| Loss function | CrossEntropyLoss |
| LR scheduler | ReduceLROnPlateau (factor 0.1, patience 3, on validation loss) |
| Early stopping patience | 7 epochs (on validation loss) |
| Maximum epochs | 30 |
| Actual epochs run | 24 (early stopping) |
| Best checkpoint | Epoch 17 (validation loss 0.0381) |
| Random seed | 42 |

Learning rate decayed 1e-4 → 1e-5 → 1e-6 during training as validation loss plateaued. Full per-epoch log: [`outputs/training_history.csv`](outputs/training_history.csv).

## Evaluation Results

Evaluation is run on the 4,050 held-out test images with the best checkpoint (lowest validation loss).

### Summary

| Metric | Score |
|---|---|
| Test Accuracy | 0.9881 |
| Macro Avg Precision / Recall / F1 | 0.9877 / 0.9878 / 0.9877 |
| Weighted Avg Precision / Recall / F1 | 0.9882 / 0.9881 / 0.9882 |

### Per-Class F1

| Class | F1-Score |
|---|---:|
| AnnualCrop | 0.9791 |
| Forest | 0.9967 |
| HerbaceousVegetation | 0.9844 |
| Highway | 0.9880 |
| Industrial | 0.9880 |
| Pasture | 0.9784 |
| PermanentCrop | 0.9771 |
| Residential | 0.9933 |
| River | 0.9947 |
| SeaLake | 0.9978 |

Source: [`outputs/classification_report.txt`](outputs/classification_report.txt).

### Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

![Normalized Confusion Matrix](outputs/confusion_matrix_normalized.png)

### Training Curves

![Loss Curve](outputs/loss_plot.png)

![Accuracy Curve](outputs/accuracy_plot.png)

### Sample Predictions

![Sample Predictions](outputs/sample_predictions.png)

## Error Analysis

Out of 4,050 test images, 48 were misclassified (1.19% error rate). The most frequent confusions ([`outputs/misclassification_summary.csv`](outputs/misclassification_summary.csv)):

| True Class | Predicted As | Errors |
|---|---|---:|
| PermanentCrop | AnnualCrop | 7 |
| Pasture | AnnualCrop | 5 |
| PermanentCrop | HerbaceousVegetation | 4 |
| HerbaceousVegetation | Pasture | 4 |
| HerbaceousVegetation | PermanentCrop | 3 |
| Residential | Industrial | 3 |
| Industrial | Highway | 3 |

The pattern is intuitive: most confusions occur between visually similar vegetation classes (crop vs. pasture vs. herbaceous vegetation) and between built-up classes (residential vs. industrial vs. highway). Water-related classes (River, SeaLake) are nearly perfectly separated.

## Project Structure

```
resnet18-eurosat-uas/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── check_setup.py        # verify libraries and CUDA availability
│   ├── check_dataset.py      # verify dataset structure and per-class counts
│   ├── create_splits.py      # stratified 70/15/15 split -> CSV manifests
│   ├── train_resnet18.py     # fine-tune ResNet18 with early stopping
│   ├── evaluate_resnet18.py  # evaluate best checkpoint on the test set
│   ├── analyze_errors.py     # summarize top misclassification pairs
│   └── model_summary.py      # parameter count and model summary
├── outputs/                  # committed experiment artifacts
│   ├── train.csv / val.csv / test.csv        # split manifests (image path + label)
│   ├── label_map.json                        # class name -> index
│   ├── dataset_distribution.csv              # per-class split counts
│   ├── training_history.csv                  # per-epoch metrics
│   ├── classification_report.txt / .csv      # test metrics
│   ├── confusion_matrix.csv / .png          # raw confusion matrix
│   ├── confusion_matrix_normalized.png      # row-normalized confusion matrix
│   ├── misclassification_summary.csv        # error pairs ranked by count
│   ├── model_summary.txt                    # parameter summary
│   ├── loss_plot.png / accuracy_plot.png    # training curves
│   └── sample_predictions.png               # grid of predicted test images
├── dataset/                  # NOT tracked (place EuroSAT RGB here)
└── models/                   # NOT tracked (checkpoint saved here during training)
```

## Installation

Python 3.11+ is recommended.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

**GPU (CUDA) is optional.** The code automatically uses CUDA when available and falls back to CPU otherwise. To run with GPU acceleration, install the CUDA-enabled PyTorch wheels as described in `requirements.txt` (e.g., PyTorch 2.7.1 + CUDA 11.8 via the PyTorch wheel index).

**Recommended environment:** Python 3.11+, PyTorch 2.7.1, torchvision 0.22.1 (see `requirements.txt` for the full pinned set).

To be clear about provenance:

- Python 3.11+ is a **recommended** environment for running this project, not a record of the original setup.
- PyTorch 2.7.1 and torchvision 0.22.1 are taken from this project's original dependency pins.
- The exact Python version and the GPU used for the original experiment are **not recorded** in this repository.

## How to Run

> **Important:** run all commands from the **repository root**. Paths inside the scripts are relative to the root directory.

```bash
# 1. Verify the environment (libraries, CUDA)
python src/check_setup.py

# 2. Verify the dataset (structure, per-class counts)
python src/check_dataset.py

# 3. Create the stratified split manifests
python src/create_splits.py

# 4. Train (fine-tune ResNet18, early stopping, saves best checkpoint)
python src/train_resnet18.py

# 5. Evaluate the best checkpoint on the test set
python src/evaluate_resnet18.py

# 6. Summarize top misclassification pairs
python src/analyze_errors.py

# 7. Print the model parameter summary
python src/model_summary.py
```

Notes:

- The **dataset is not stored in this repository** — download EuroSAT RGB and place it under `dataset/EuroSAT/` before running steps 2–4.
- The **trained checkpoint (`.pth`) is not stored in this repository** either. From a fresh clone, you must run training (step 4) to produce `models/best_resnet18_eurosat.pth` before you can run evaluation (step 5).
- Step 5 (evaluation) requires **both** the EuroSAT dataset (the test manifests in `test.csv` store image paths, so the images must be present) **and** the trained checkpoint.
- Step 6 (error analysis) only reads `outputs/confusion_matrix.csv`; it does not require the dataset.
- Step 7 (model summary) only builds the model architecture to count parameters; it requires neither the dataset nor a trained checkpoint.

## Reproducibility

What makes this experiment reproducible:

- **Fixed random seed** (`RANDOM_STATE = 42`) used for the split, model init order, training, and evaluation sampling.
- **Committed split manifests** (`outputs/train.csv`, `outputs/val.csv`, `outputs/test.csv`) — the exact train/validation/test assignment is part of the repository, so the split does not depend on re-running `create_splits.py`.
- **Committed label map** (`outputs/label_map.json`) — class-to-index mapping is fixed.
- **Committed training history and evaluation artifacts** (`outputs/training_history.csv`, classification report, confusion matrices, error summary) — all numbers in this README trace back to these files.
- **Committed code snapshot**: the tag `results-v1` marks the exact source code revision that produced the committed experiment results.

Honest caveats:

- **Model weights are not committed** (`.pth` files are excluded via `.gitignore`), so reproducing the reported metrics requires re-running training.
- **GPU training is not bitwise deterministic.** Although seeds are fixed, CUDA/cuDNN operations (non-deterministic kernels, atomic reductions) can introduce small run-to-run differences even with identical seeds. Expect metrics close to, but not necessarily identical with, the reported values when re-training on GPU.

## Limitations

1. **Random image-level split.** EuroSAT images are tiles cut from larger Sentinel-2 scenes. A random per-image split can place spatially adjacent tiles from the same scene into different splits, so the reported test accuracy may be slightly optimistic compared to a scene-level or spatially disjoint split.
2. **No model checkpoint included.** The trained `.pth` file is not part of the repository; evaluation requires re-training.
3. **Single experiment run.** Results come from one split and one training run, without cross-validation or repeated-seed averaging, so run-to-run variance is not quantified.
4. **RGB only.** Only the 3-band RGB variant of EuroSAT is used; the full 13-band multispectral Sentinel-2 data is not exploited.
5. **Geographic scope.** EuroSAT covers European landscapes; generalization to other regions is not guaranteed.
6. **Single architecture.** Only ResNet18 is used; no comparison against other CNN architectures is included.

These are documented trade-offs, not bugs; the methodology was deliberately kept simple and consistent with the committed results.

## Tech Stack

- Python
- PyTorch (training, model)
- Torchvision (ResNet18, transforms, pretrained weights)
- NumPy
- Pandas
- scikit-learn (stratified split, metrics)
- Matplotlib (plots)
- Pillow (image loading)
- tqdm (progress bars)

## Author

**Bagus Pramana** — Computer Science Student

This project was originally developed as the final assignment for a university Machine Learning course, then cleaned up and documented as a portfolio piece.
