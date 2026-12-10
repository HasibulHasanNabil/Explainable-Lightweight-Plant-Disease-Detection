# 🌿 Explainable and Lightweight Deep Learning for Plant Leaf Disease and Stress Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-PlantVillage%20(15%20Classes)-green.svg)](https://www.kaggle.com/datasets/emmarex/plantdisease)
[![Explainability](https://img.shields.io/badge/XAI-Grad--CAM-orange.svg)](#8-explainability-analysis-grad-cam)

An end-to-end, leak-free, and visually explainable deep learning pipeline for automated plant leaf disease and biotic stress diagnosis across **15 crop-disease categories** (**Tomato**, **Potato**, and **Bell Pepper**). Designed for resource-constrained edge and mobile deployment, this project systematically benchmarks lightweight convolutional architectures against a heavyweight baseline while validating lesion-level model decisions through **Gradient-weighted Class Activation Mapping (Grad-CAM)**.

---

## 📌 Table of Contents
- [1. Overview & Motivation](#1-overview--motivation)
- [2. Key Contributions](#2-key-contributions)
- [3. Dataset Auditing & Leak-Free Split](#3-dataset-auditing--leak-free-split)
- [4. System Architecture & Methodology](#4-system-architecture--methodology)
- [5. Quantitative Benchmark Results](#5-quantitative-benchmark-results)
- [6. Visual Explainability (Grad-CAM)](#6-visual-explainability-grad-cam)
- [7. Repository Structure](#7-repository-structure)
- [8. Getting Started](#8-getting-started)
- [9. References](#9-references)

---

## 1. Overview & Motivation
Early and accurate identification of foliar diseases and physiological stress is critical for preventing crop yield losses and reducing excessive pesticide application. While heavyweight convolutional neural networks (e.g., ResNet50) achieve strong diagnostic accuracy, they suffer from:
1. **High Parameter & Memory Overhead:** Impractical for offline deployment on low-cost smartphones or edge agricultural devices.
2. **Severe Class Imbalance:** Skewed sample distributions across crop diseases lead to poor recall on minority stress classes.
3. **Data Leakage Risks:** Exact duplicate images across training and test splits artificially inflate evaluation metrics.
4. **Black-Box Predictions:** Lack of spatial transparency reduces trust among farmers and agronomists.

This repository addresses all four challenges in a unified, reproducible PyTorch pipeline.

---

## 2. Key Contributions
* **Cryptographic Data Auditing:** Scanned **20,638** raw PlantVillage images, verified file integrity, removed **14 exact duplicates** via MD5 hashing, standardized color channels, and constructed a strict stratified **70% / 15% / 15%** split (**20,624 clean unique images**).
* **Imbalance-Aware Two-Stage Fine-Tuning:** Mitigated the **21.11×** class imbalance ratio (`3,208` majority vs. `152` minority samples) using train-only inverse-frequency class weighting, label smoothing ($\epsilon = 0.05$), and two-stage transfer learning with Cosine Annealing.
* **Superior Accuracy-to-Efficiency Trade-Off:** **`EfficientNet-B0`** achieves **99.39% test accuracy** and **0.9934 Macro F1** using only **4.03M parameters**—reducing parameter count by **82.88% (`5.84×` smaller)** compared to **`ResNet50`** (`23.54M` parameters, `99.48%` accuracy).
* **Lesion-Grounded Explainability:** Integrated **Grad-CAM** overlays confirming that predictions focus directly on necrotic and chlorotic leaf lesions rather than studio backgrounds.

---

## 3. Dataset Auditing & Leak-Free Split
Experiments are conducted on the **PlantVillage** dataset (`emmarex/plantdisease`) spanning 15 foliar classes across Pepper, Potato, and Tomato.

| Audit / Split Stage | Image Count | Notes |
| :--- | :---: | :--- |
| Raw Files Scanned | 20,638 | Initial directory scan across 15 classes |
| Corrupted Files Removed | 0 | Verified via `PIL.Image.verify()` |
| Exact Duplicates Removed | -14 | Detected via MD5 checksum hashing prior to splitting |
| **Clean Unique Dataset** | **20,624** | **15 classes (Imbalance Ratio: 21.11×)** |
| Training Split (70%) | 14,436 | Stratified split (`SEED = 42`) with online augmentation |
| Validation Split (15%) | 3,094 | Clean evaluation without augmentation |
| Held-Out Test Split (15%) | 3,094 | Evaluated once using best validation Macro F1 checkpoint |

<p align="center">
  <img src="figures/eda_class_distribution.png" alt="Clean Class Distribution Across PlantVillage" width="85%">
  <br>
  <em>Figure 1: Class distribution across the 15 cleaned PlantVillage categories (20,624 unique images).</em>
</p>

---

## 4. System Architecture & Methodology

```text
+-----------------------------------------------------------------------------+
|                        1. DATA AUDITING & LEAK-FREE SPLIT                   |
|  Raw PlantVillage (20,638) ---> MD5 Deduplication (-14) ---> Clean (20,624) |
|  Stratified Split (Seed=42): Train (14,436) | Val (3,094) | Test (3,094)    |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                    2. PREPROCESSING & ONLINE AUGMENTATION                   |
|  Train: Resize(224x224) -> H/V Flip -> Rotate(20 deg) -> ColorJitter -> Norm|
|  Val/Test: Resize(224x224) -> ImageNet Normalization (Zero Augmentation)    |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                 3. TWO-STAGE TRANSFER LEARNING & BENCHMARKING               |
|  Backbones: [EfficientNet-B0 (4.03M)] | [MobileNetV2 (2.24M)] | [ResNet50]  |
|  - Stage 1 (4 Epochs): Frozen Backbone, Train Dropout(0.3)+Linear Head      |
|  - Stage 2 (6 Epochs): Unfreeze All Layers, AdamW + Cosine Annealing LR     |
|  - Loss: Inverse-Frequency Class-Weighted Cross-Entropy + Label Smoothing   |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|               4. MULTI-METRIC EVALUATION & GRAD-CAM EXPLAINABILITY          |
|  Metrics: Accuracy, Macro Precision/Recall/F1, Confusion Matrix, Params (M) |
|  XAI: Grad-CAM on Final Conv Block -> Spatial Lesion Localization Heatmaps  |
+-----------------------------------------------------------------------------+




Explainable-Lightweight-Plant-Disease-Detection/
├── README.md                        # Project documentation, methodology, and results
├── Leaf_Disease.ipynb               # Complete end-to-end PyTorch Colab notebook
└── figures/
    ├── eda_class_distribution.png   # Clean 15-class dataset distribution chart
    ├── cm_efficientnet-b0.png       # Test confusion matrix for EfficientNet-B0
    ├── cm_mobilenetv2.png           # Test confusion matrix for MobileNetV2
    ├── cm_resnet50.png              # Test confusion matrix for ResNet50
    └── gradcam_explanations.png     # Grad-CAM lesion attribution visualizations
