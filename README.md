# PSLBridge — Real-Time Pakistani Sign Language Recognition & Translation

## Overview

**PSLBridge** is a deep learning and computer vision project aimed at recognizing dynamic Pakistani Sign Language (PSL) using skeleton-based pose sequences extracted via MediaPipe Holistic.

The system reproduces the **Efficient-Sign B0** architecture proposed in the PakSign paper and extends it with:

* **Leave-One-Signer-Out (LOSO) evaluation**
* **Mobile deployment support** (PyTorch Mobile)
* **Offline Urdu Text-to-Speech**
* **Real-time Android inference pipeline**

*Note: This project focuses on highly efficient skeleton-based recognition rather than computationally heavy raw RGB video processing.*

---

## 📋 Project Information

| Field | Details |
| --- | --- |
| **Project** | PSLBridge |
| **Domain** | Computer Vision + Deep Learning |
| **University** | National University of Sciences and Technology (NUST) |
| **Department** | SEECS |
| **Dataset** | WLPSL / PakSign |
| **Framework** | PyTorch |
| **Deployment** | Android + PyTorch Mobile |
| **Developers** | Rimsha Mahmood & Huma Ejaz |

---

## ❗ Problem Statement

Existing PSL systems suffer from several critical limitations:

* Mostly support static alphabets only.
* Lack dynamic, word-level temporal recognition.
* No signer-independent evaluation (models fail on unseen people).
* No offline mobile deployment support.
* No spoken Urdu output for accessibility.

**PSLBridge** addresses all these gaps using the lightweight Efficient-Sign B0 architecture and skeleton-based temporal learning.

---

## 📊 Dataset (WLPSL)

The project utilizes the **WLPSL (Word-Level Pakistani Sign Language)** dataset introduced in the PakSign paper.

### Dataset Statistics

| Property | Value |
| --- | --- |
| **Total Signs** | 52 Urdu word-level signs |
| **Total Samples** | 1,280 pose sequences |
| **Signers** | 5 |
| **Input Format** | JSON keypoints |
| **Keypoints** | 65 joints |
| **Input Shape** | `[C=2, T=64, V=65]` |

### Dataset Structure

```text
dataset/
├── annotations.txt
├── P1_S1_V1/
│   ├── image_00000_keypoints.json
│   ├── image_00001_keypoints.json
│   └── ...
├── P1_S1_V2/
└── ...

```

*Example annotation (`annotations.txt`):*

```text
Sample_id    Class    Start_frame    End_frame
P1_S1_V1     0        1              118

```

### Keypoint Representation

Each frame contains coordinates for **65 joints** (body + hands) formatted as `(65, 2)`, representing `x` and `y` coordinates.

---

## ⚙️ Data Preprocessing Pipeline

The preprocessing pipeline strictly follows the PakSign paper:

1. **Load JSON Pose Sequences:** Raw dimensions `[T_raw, 65, 2]`.
2. **Coordinate Normalization:** Shifted by `[-0.5, -0.5]` and scaled by `2` to center the skeleton around zero.
3. **Temporal Standardization:** Fixed to `T = 64` frames (random frame sampling during training; padding/repeating the last frame if shorter).
4. **Joint Stream Features:** Absolute positions and relative shoulder-centered positions.
5. **Bone Stream Features:** Bone lengths and angular directions.
6. **Data Augmentation:** Horizontal flipping and Gaussian noise injection.

---

## 🧠 Model Architecture

**Efficient-Sign B0** is a lightweight, multi-stream Spatio-Temporal Graph Convolutional Network (ST-GCN).

### Architecture Flow

```text
Joint Stream  ─┐
               ├── Fusion ── STJA ── Classification
Bone Stream   ─┘

```

### Core Components

* **Spatial Graph Convolution (SGCN):** Models skeleton joints as graph nodes.
* **Temporal Convolution:** Captures movement across time.
* **STJA Attention:** Spatio-Temporal Joint Attention dynamically learns important joints, frames, and motion patterns.

### Training Hyperparameters

| Hyperparameter | Value |
| --- | --- |
| **Epochs** | 120 |
| **Batch Size** | 16 |
| **Optimizer** | SGD + Nesterov |
| **Learning Rate** | 0.1 |
| **Weight Decay** | 0.0001 |
| **Momentum** | 0.9 |
| **Dropout** | 0.4 |
| **Frames (T)** | 64 |

---

## 📂 Repository Structure

```text
pslbridge/
├── README.md
├── requirements.txt
├── configs/
│   ├── train_config.yaml
│   └── model_config.yaml
├── notebooks/
│   └── (EDA and experimentation notebooks)
├── scripts/
│   ├── train.sh
│   └── evaluate.sh
├── assets/
├── data/
└── src/
    ├── data/          # dataset.py, keypoint_loader.py, preprocessing.py, etc.
    ├── models/        # stgcn.py, efficient_sign.py, attention.py, layers.py
    ├── training/      # train.py, trainer.py, losses.py, scheduler.py
    ├── evaluation/    # evaluate.py, metrics.py, confusion_matrix.py, inference.py
    ├── utils/         # graph_utils.py, logger.py, visualization.py
    └── main.py

```

---

## 🚀 Installation

1. **Clone Repository**

```bash
git clone https://github.com/yourusername/pslbridge.git
cd pslbridge

```

2. **Create & Activate Environment**

```bash
# Create venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

```

3. **Install Dependencies**

```bash
pip install -r requirements.txt

```

---

## 💻 Running The Project

**1. Preprocessing**

```bash
python src/data/preprocessing.py

```

**2. Train Model**

```bash
python src/training/train.py
# Or use the script: bash scripts/train.sh

```

**3. Evaluate**

```bash
python src/evaluation/evaluate.py

```

**4. Inference**

```bash
python src/evaluation/inference.py

```

---

## 📈 Evaluation & Deployment

### Metrics Used

* Top-1 Accuracy, Precision, Recall, F1-score
* **LOSO Accuracy (Novel Contribution):** Leave-One-Signer-Out evaluation isolates 1 signer for testing and trains on the rest, ensuring strict **signer-independent generalization**.
* Inference Latency

### Mobile Deployment

The model is exported via PyTorch Mobile for an offline Android application utilizing:

* **PyTorch Mobile** for on-device inference.
* **CameraX** & **MediaPipe Holistic** for real-time edge processing.
* **Urdu Text-to-Speech** for accessible translation.

---

## 🎯 Expected Outcomes & Future Work

**Expected Outcomes:**

* ~87% Top-1 Accuracy.
* Real-time PSL recognition on edge devices.
* Offline mobile inference with Urdu speech output.
* Establishment of a signer-independent evaluation benchmark.

**Future Improvements:**

* Explore Transformer-based architectures.
* Extend to real-time continuous sentence generation.
* Multilingual support & Cloud synchronization.
* Live translation overlays (AR).

---

## 📚 References & Acknowledgements

**References:**

* PakSign (2025)
* ST-GCN (Spatial Temporal Graph Convolutional Networks)
* EfficientGCN
* MIPA-ResGCN

**Acknowledgements:**
Special thanks to the **National University of Sciences and Technology (NUST)**, **SEECS**, the **PakSign Research Team**, and the open-source Computer Vision community.

---

## ✍️ Authors

* **Rimsha Mahmood** — BS Data Science, SEECS
* **Huma Ejaz** — BS Data Science, SEECS

## 📄 License

This project is licensed under the [MIT License](https://www.google.com/search?q=LICENSE).