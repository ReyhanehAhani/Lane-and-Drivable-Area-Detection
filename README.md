# Lane and Drivable Area Detection 🚗🛣️

This project implements deep learning models for **lane detection** and **drivable area segmentation**, which are critical tasks for Advanced Driver Assistance Systems (ADAS) and autonomous vehicles. The project is structured in two phases and extensively evaluates different model versions—from baseline CNNs to customized Attention U-Nets with hyperparameter tuning using **Ray Tune**.

> 📍 Developed by: Reyhaneh Ahani Manghotay  
> 🗓️ Final Project - ENSC 813 | April 2025

---

## 🔍 Table of Contents

- [Project Overview](#project-overview)
- [Phase 1: Lane Detection](#phase-1-lane-detection)
- [Phase 2: Drivable Area Detection](#phase-2-drivable-area-detection)
- [Dataset Descriptions](#dataset-descriptions)
- [Model Architectures](#model-architectures)
- [Loss Functions](#loss-functions)
- [Training & Evaluation](#training--evaluation)
- [Results](#results)
- [Setup & Requirements](#setup--requirements)
- [How to Run](#how-to-run)
- [Future Work](#future-work)
- [References](#references)

---

## 🚘 Project Overview

This project explores the use of deep learning architectures for:
- **Lane Detection** (thin, sparse, and often occluded features)
- **Drivable Area Segmentation** (broad and more continuous structures)

The goal is to build **robust and deployable models** that generalize across real-world scenarios such as:
- Night-time driving
- Occlusions (e.g., traffic)
- Shadow, glare, or poor lighting
- Unstructured roads or intersections

---

## 🧠 Phase 1: Lane Detection

### 📌 Stages
- **Baseline**: CNN-based binary segmentation with BCE loss.
- **Mid Version**: Custom **Attention U-Net** with dilated convolutions and Focal loss.
- **Final Version**: Refined Attention U-Net with:
  - Ray Tune optimization
  - Dice + Focal loss (DiceFocalLoss)
  - α tuned to 0.7 for better shape preservation

### 📊 Final Metrics
- Dice Score: `0.7051`
- IoU: `0.5450`

### 📁 Files
- `phase1-baseline-threshold0.3.ipynb`
- `phase1-mid-version.ipynb`
- `phase1-final-version.ipynb`

---

## 🛣️ Phase 2: Drivable Area Detection

### 📌 Stages
- **Baseline**: Simple CNN with BCE loss.
- **Mid Version**: Attention U-Net with Focal loss.
- **Final Version**: Enhanced Attention U-Net with:
  - DiceFocalLoss (α = 0.5)
  - Hyperparameter tuning using Ray Tune

### 📊 Final Metrics
- Dice Score: `0.8489`
- IoU: `0.7383`

### 📁 Files
- `phase2-baseline-threshold0.3.ipynb`
- `phase2-mid-version.ipynb`
- `phase2-final-version.ipynb`

---

## 📂 Dataset Descriptions

### 1. [CULane](https://www.kaggle.com/datasets/greatgamedota/culane) – *Phase 1*
- 133K+ images from diverse driving scenes.
- 9 categories: Normal, Night, Curve, No-line, etc.
- Pixel-level annotations for lane markings.

### 2. [Object Detection & Drivable Lane Masking](https://www.kaggle.com/datasets/nguyentrongquocdat/object-detection-and-drivable-lane-masking) – *Phase 2*
- ~6.8K images with segmentation masks for:
  - Lane (label 1)
  - Drivable area (label 2)
- Derived from BDD100K-like data

---

## 🏗️ Model Architectures

| Version        | Architecture                   | Features |
|----------------|--------------------------------|----------|
| Baseline       | Simple CNN                     | No skip connections |
| Mid Version    | Custom Attention U-Net         | Dilated conv, attention, skip connections |
| Final Version  | Attention U-Net (tuned)        | No dilation, Ray Tune optimization |

---

## 🎯 Loss Functions

| Version        | Loss Function           | Notes |
|----------------|-------------------------|-------|
| Baseline       | BCE / BCEWithLogits     | Sensitive to imbalance |
| Mid Version    | Focal Loss (γ = 2)       | Focuses on hard examples |
| Final Version  | DiceFocalLoss (α = 0.5 / 0.7) | Best overlap + balanced learning |

---

## 📈 Training & Evaluation

- **Framework**: PyTorch with `segmentation_models_pytorch`
- **Augmentations**: Albumentations (flip, brightness, contrast)
- **Optimizers**: Adam + LambdaLR scheduler
- **Mixed Precision**: Enabled with PyTorch AMP
- **Hyperparameter Tuning**: `Ray Tune` + `ASHAScheduler`

---

## 📊 Results

### Lane Detection (Phase 1)

| Model     | Dice Score | IoU Score | Notes |
|-----------|------------|-----------|-------|
| Baseline (CNN) | ~0.27 – 0.35 | Low | Fragmented predictions |
| Mid Version | 0.5684 | — | Better structure, needs tuning |
| Final Version | **0.7051** | **0.5450** | Best spatial precision |

### Drivable Area Detection (Phase 2)

| Model     | Dice Score | IoU Score | Notes |
|-----------|------------|-----------|-------|
| Baseline (CNN) | >0.9 | >0.85 | Inflated due to class dominance |
| Mid Version | 0.7530 | — | Better edges, low-light still hard |
| Final Version | **0.8489** | **0.7383** | Sharpest, most generalizable |

---

## ⚙️ Setup & Requirements

```bash
pip install segmentation-models-pytorch albumentations ray[tune] torch torchvision
```

---

## ▶️ How to Run

1. **Clone the repo**  
   ```bash
   git clone https://github.com/ReyhanehAhani/Lane-and-Drivable-Area-Detection.git
   cd Lane-and-Drivable-Area-Detection
   ```

2. **Select phase notebook**:  
   - Phase 1: `phase1-final-version.ipynb`
   - Phase 2: `phase2-final-version.ipynb`

3. **Upload dataset via Kaggle Dataset API or manual upload**

4. **Run training cell-by-cell**

---

## 🚀 Future Work

- Integrate video-based **temporal consistency** (ConvLSTM or Transformers).
- Add **multi-modal input** (e.g., LiDAR + RGB).
- Try encoder backbones like **EfficientNet**, **ResNet34**, or **MobileNetV3** for better trade-off between accuracy and speed.
- Deploy with **ONNX** or **TensorRT** for embedded systems.

---

## 📚 References

See the [📄 full report](https://github.com/ReyhanehAhani/Lane-and-Drivable-Area-Detection) for full citations.
