# 🍎 FruitQ: Dual-Head Deep Learning System for Fruit Quality Assessment & Explainable AI

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Explainable AI](https://img.shields.io/badge/XAI-Grad--CAM-brightgreen.svg?style=for-the-badge)](https://arxiv.org/abs/1610.02391)

An end-to-end intelligent computer vision platform for automated fruit sorting and freshness grading. Powered by a custom **Multi-Head Convolutional Neural Network (CNN)** and **Grad-CAM (Gradient-weighted Class Activation Mapping)**, **FruitQ** provides both high-accuracy categorization and human-interpretable visual evidence for automated sorting pipelines, cold storage monitoring, and retail quality inspection.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [System Architecture](#-system-architecture)
- [Image Enhancement & Denoising](#-image-enhancement--denoising)
- [Key Features](#-key-features)
- [Dataset Specifications](#-dataset-specifications)
- [Performance & Benchmarks](#-performance--benchmarks)
- [Repository Structure](#-repository-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Interactive Web Application](#-interactive-web-application)
- [Explainability with Grad-CAM](#-explainability-with-grad-cam)
- [Future Roadmap](#-future-roadmap)
- [License & Acknowledgments](#-license--acknowledgments)

---

## 🌟 Project Overview

Automating quality inspection in the agricultural and post-harvest supply chain is critical to reducing food waste and ensuring consumer safety. Traditional single-label classifiers struggle when tasked with understanding both biological variety and condition simultaneously. 

**FruitQ** solves this by formulating fruit grading as a multi-task learning problem:
1. **Fruit Type Classification**: Identifies fruit category (Apple, Banana, Guava, Orange).
2. **Quality Condition Classification**: Evaluates surface condition (Good / Bad).
3. **Visual Defect Localization**: Computes Grad-CAM attention heatmaps to localize bruises, mold, brown rot, and surface defects without requiring pixel-level segmentation masks.

```
[Input Fruit Image] ──▶ [Shared CNN Feature Extractor] ──┬──▶ [Head 1: Fruit Type] ──▶ "Apple" (98.4%)
                                                          └──▶ [Head 2: Quality]    ──▶ "Bad"   (99.7%)
                                                                      │
                                                                      ▼
                                                          [Grad-CAM Heatmap Overlay] (Lesion Localization)
```

---

## 🏗️ System Architecture

The core model adopts a **multi-headed branching architecture** built upon a shared deep convolutional backbone:

<p align="center">
  <img src="assets/architecture_diagram.jpg" alt="FruitQ Multi-Head CNN Architecture" width="850"/>
</p>

### Architecture Breakdown:
- **Input Dimension**: $224 \times 224 \times 3$ RGB images normalized to $[0, 1]$.
- **Shared Backbone**: Multiple blocks of `Conv2D` layers with progressive filter scaling (32 $\rightarrow$ 64 $\rightarrow$ 128 $\rightarrow$ 256), paired with `BatchNormalization`, `ReLU` activations, and `MaxPooling2D`.
- **Feature Pooling**: `GlobalAveragePooling2D` to collapse spatial feature maps into a dense 1D representation while preserving global semantics.
- **Fruit Type Head**: Dense layer ($128$ units) $\rightarrow$ Dropout ($0.3$) $\rightarrow$ Dense Output ($4$ classes) with **Softmax** activation (loss: `categorical_crossentropy`).
- **Quality Condition Head**: Dense layer ($128$ units) $\rightarrow$ Dropout ($0.3$) $\rightarrow$ Dense Output ($1$ unit) with **Sigmoid** activation (loss: `binary_crossentropy`).

---

## 🔬 Image Enhancement & Denoising

In real-world agricultural sorting facilities, conveyor cameras frequently suffer from sensor noise, uneven lighting, dust, and motion blur. FruitQ incorporates a robust preprocessing and deep denoising pipeline:

<p align="center">
  <img src="assets/denoising_approach.jpg" alt="FruitQ Denoising Approach" width="800"/>
</p>

### Deep Learning Denoising with DnCNN:
To restore degraded sorting images before feature extraction, a **Denoising Convolutional Neural Network (DnCNN)** architecture is employed:

<p align="center">
  <img src="assets/dncnn_architecture.jpg" alt="DnCNN Architecture" width="800"/>
</p>

- **Residual Learning Formulation**: Instead of mapping noisy images directly to clean images, DnCNN predicts the residual noise formulation $\mathcal{R}(y) = y - x$, optimizing convergence speed.
- **Architecture**: 17 convolutional layers with $3 \times 3$ kernels, Batch Normalization, and ReLU activations without pooling to maintain full spatial resolution.

---

## ✨ Key Features

- ⚡ **Simultaneous Dual-Head Inference**: Predicts both fruit type and freshness in a single forward pass, slashing inference latency in half compared to sequential models.
- 🔍 **Explainable AI (XAI)**: Dual-stream Grad-CAM heatmaps highlight exact morphological reasons for classifications (e.g., highlighting spots, bruises, or stem irregularities).
- 🌐 **Modern Streamlit Dashboard**: Clean, responsive UI with interactive confidence meters, webcam capture, and downloadable results.
- 🛡️ **Robust Image Preprocessing**: Automatic alpha-channel handling (RGBA $\rightarrow$ RGB conversion) and input normalization.
- 📊 **Confidence Calibration**: Transparent probability outputs for downstream automated sorting gates and threshold-based alarms.

---

## 📊 Dataset Specifications

The model was trained and evaluated on the **FruitNet Indian Fruits Dataset**:

| Fruit Variety | Good Quality | Bad Quality | Total Samples | Class Ratio |
|:--------------|:------------:|:-----------:|:-------------:|:-----------:|
| 🍎 **Apple**  | 1,149        | 1,141       | 2,290         | 1:1         |
| 🍌 **Banana** | 1,113        | 1,087       | 2,200         | 1:1         |
| 🥭 **Guava**  | 1,152        | 1,129       | 2,281         | 1:1         |
| 🍊 **Orange** | 1,216        | 1,159       | 2,375         | 1:1         |
| **Total**     | **4,630**    | **4,516**   | **9,146**     | **Balanced**|

### Data Augmentation Pipeline:
- Random rotation ($\pm 20^\circ$)
- Width and height shifts ($15\%$)
- Shear and zoom transformations ($15\%$)
- Random horizontal flips

---

## 📈 Performance & Benchmarks

The multi-headed network exhibits exceptional convergence and balanced accuracy across all evaluation sets:

| Evaluation Metric | Training Set | Validation Set | Test Set |
|:------------------|:------------:|:--------------:|:--------:|
| **Fruit Type Accuracy** | **97.75%** | **97.71%** | **96.80%** |
| **Quality Condition Accuracy** | **98.21%** | **99.18%** | **98.50%** |
| **Fruit Macro F1-Score** | 0.978 | 0.976 | 0.972 |
| **Quality F1-Score** | 0.991 | 0.992 | 0.989 |
| **Average Inference Time (CPU)** | — | — | ~65 ms/image |

---

## 📁 Repository Structure

```plaintext
Fruitq/
├── assets/                                          # Architecture diagrams & visuals
│   ├── architecture_diagram.jpg
│   ├── denoising_approach.jpg
│   └── dncnn_architecture.jpg
├── docs/                                            # Presentation and documentation
│   └── FruitQ_GradeX_Review_Presentation.pptx
├── multi_cnn.py                                     # 🌟 Primary Streamlit App (Multi-Head + Grad-CAM)
├── app.py                                           # Baseline Streamlit App (Single-Head Classifier)
├── fruit_condition_model.h5                         # Pre-trained Multi-Head CNN Weights (6.4 MB)
├── fruit_encoder_classes.npy                        # Encoded Label Metadata
├── model.h5                                         # Baseline Single-Head Model (574 KB)
├── multi-headed-cnn-fruit-quality-predi-classi.ipynb# Complete Training & Evaluation Notebook
├── apple-banana-quality-classification.ipynb        # Exploratory Baseline Notebook
├── requirements.txt                                 # Python dependencies
├── LICENSE                                          # MIT Open Source License
└── README.md                                        # Project Documentation
```

---

## 🚀 Installation & Quickstart

### Prerequisites
- Python 3.8 – 3.11
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/varunhirthik/Fruitq.git
cd Fruitq
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Packages
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🖥️ Interactive Web Application

Launch the full multi-headed application with real-time Grad-CAM interpretability:

```bash
streamlit run multi_cnn.py
```

After executing, open your browser at `http://localhost:8501`.

### App Walkthrough:
1. **Upload or Capture**: Select an image file (PNG, JPG, JPEG) or use the live camera toggle.
2. **Real-Time Classification**: Instant categorization into fruit type and condition with confidence percentages.
3. **Inspect Grad-CAM Visualizations**:
   - **Original Image**: Resized $224 \times 224$ view.
   - **Fruit Type Heatmap**: Visualizes structural features identifying species.
   - **Quality Heatmap**: Highlights localized blemishes, decay, or bruising.

---

## 🔍 Explainability with Grad-CAM

To ensure model decisions are trustworthy and auditable, FruitQ computes gradients from the final convolutional layer:

$$L^c_{\text{Grad-CAM}} = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$

where the importance weights $\alpha_k^c$ are calculated via Global Average Pooling over feature gradients:

$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$

This produces localized heatmaps highlighting the exact pixels driving the prediction, confirming that the model attends to true biological rot rather than background artifacts.

---

## 🔮 Future Roadmap

- [ ] Support additional fruit classes (Mango, Papaya, Strawberry).
- [ ] Export to ONNX and TensorFlow Lite (TFLite) for edge execution on Raspberry Pi / NVIDIA Jetson.
- [ ] Multi-object detection and bounding box localization using YOLOv8 for automated conveyor belts.
- [ ] IoT sorting arm integration via serial relay communication.

---

## 📜 License & Acknowledgments

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

- **Developer**: [Varun Hirthik](https://github.com/varunhirthik)
- **Dataset Credit**: FruitNet Research Community
