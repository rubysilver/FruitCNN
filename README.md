# Fruits-360 Classification — College Project

A PyTorch project that trains a **custom CNN (from scratch)** and compares it with **ResNet‑18, MobileNetV2, EfficientNet‑B0** (also trained from scratch) on the **Fruits‑360** dataset. The task is multi‑class image classification of fruits.

## Prerequisites

When you download the project on your local machine, do the following:

1. Download (https://www.kaggle.com/datasets/moltean/fruits) and put the dataset into the project folder. 
2. Create an /outputs folder.

You're done!

---

## 1) Overview

- **Goal:** classify fruit images into 63 classes (on 'fruits-360_original_size).
- **From scratch:** no pretrained weights; architectures initialized randomly.
- **Outputs:** per‑model metrics (accuracy, macro precision/recall/F1), confusion matrices, classification reports, training curves.

---

## 2) Dataset

- **Dataset:** Fruits‑360 (Kaggle). Folder layout usually contains `Training/` and `Test/`, each with a subfolder per class.
- **Images:** \~100×100 original dataset; you can train at **100, 128, 160, 224** etc.
- **Normalization:** mean/std computed from training data sample.

---

## 3) Project Structure

```
fruit360_clean_project/
  fruitvision/
    __init__.py
    config.py          # paths + hyperparameters
    utils.py           # seeding, device, mkdir
    data.py            # loaders, transforms, custom images, mapped Test loader
    engine.py          # train loop, evaluation API
    models/
      __init__.py
      scratch.py       # your custom CNN (ScratchCNN)
      factory.py       # build_model(name, num_classes)
  notebooks/
      data_analysis.ipynb # analyzing some basic data about the dataset
  scripts/
    train.py           # train models from config
    test_models.py     # for testing individual models
    clean_data.py      # cleaning data
  custom_images/       # custom images for training purposes
  outputs/             # metrics, curves, confusion matrices, checkpoints, etc.
  requirements.txt
  README.md
```

---

## 4) Quick Start

To use the project, simply adjust the absolute paths of DATA_DIR, CUSTOM_IMAGES_DIR, and OUTPUT_DIR. Also, scripts use absolute paths.

## 5) Configuration (edit `fruitvision/config.py`)

- `DATA_DIR` – folder containing `Training/` and (optionally) `Test/`.
- `CUSTOM_IMAGES_DIR` – optional enrichment folder (see §9).
- `OUTPUT_DIR` – where metrics/plots/checkpoints are written.
- `IMG_SIZE` – **working resolution** (e.g., 100, 128, 160, 224). Larger = slower.
- `BATCH_SIZE` – try 64 for 100×100, 16–32 for 224×224.
- `EPOCHS`, `PATIENCE` – early stopping on macro‑F1.
- `LEARNING_RATE` (1e‑3), `WEIGHT_DECAY` (1e‑4).
- `VAL_SPLIT` – fraction of training used for validation.
- `MODELS_TO_RUN` – list of models to train/evaluate.

---

## 6) Models

### ScratchCNN (custom)

- **Stem:** 3×3 convs, stride 1, padding 1 + BatchNorm + ReLU.
- **Blocks:** 4 conv blocks with **MaxPool 2×2** between blocks.
- **Head:** `AdaptiveAvgPool2d(1)` → `Linear(256→128)` → `Linear(128→num_classes)` with dropout.
- **Why:** small, clear, works well on Fruits‑360; adaptive pool makes it resolution‑agnostic.

---

## 7) Training Details

- **Loss:** CrossEntropy with label smoothing (0.1).
- **Optimizer:** AdamW (lr=1e‑3, wd=1e‑4).
- **Scheduler:** CosineAnnealingLR.
- **Augmentation:** RandomResizedCrop, flip, rotation, color jitter, (optionally) RandomPerspective.
- **AMP:** mixed precision via `torch.amp.autocast` + `GradScaler`.
- **Early stopping:** patience on macro‑F1.

---

## 8) Outputs & Artifacts (in `outputs/`)

- `best_<model>.pt` – best checkpoint by validation macro‑F1.
- `results.csv` – validation summary per model.
- `results_test.csv` – test set summary (if `Test/` exists).
- `history_<model>.csv` – per‑epoch metrics.
- `confusion_matrix_<model>.png` and `_norm_*.png` – raw/normalized.
- `classification_report_<model>.txt` – per‑class precision/recall/F1.
