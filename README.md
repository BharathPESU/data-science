# Brain Tumor Detection using YOLOv10

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![YOLOv10](https://img.shields.io/badge/Ultralytics-YOLOv10-realgreen.svg)](https://docs.ultralytics.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C.svg)](https://pytorch.org/)

An end-to-end computer vision project for detecting and classifying brain tumors from MRI scans using the state-of-the-art **YOLOv10** object detection architecture.

---

## 📌 Project Overview

Brain tumor identification from magnetic resonance imaging (MRI) scans is critical for early medical intervention. This repository provides a complete pipeline to train, evaluate, and run inference with **YOLOv10 Nano (`yolov10n.pt`)** for real-time brain tumor localization and classification.

### Key Features
- **Binary Classification & Detection**: Classifies scans and draws bounding boxes for `negative` (no tumor) vs. `positive` (tumor present).
- **YOLOv10 Architecture**: Leverages NMS-free training, lightweight architecture, and optimized feature extraction.
- **Data Augmentation**: Configured with spatial and scale augmentations (horizontal flips, translation, scaling) to improve generalization.
- **Modular Pipeline**: Easy execution via Jupyter Notebooks for training and inference.

---

## 📁 Repository Structure

```text
.
├── brain-tumor/
│   ├── brain-tumor.yaml       # Dataset config reference with dataset download URL
│   └── LICENSE.txt            # Dataset license (AGPL-3.0)
├── datasets/                  # Dataset directory in YOLO format
│   ├── images/
│   │   ├── train/             # Training images
│   │   └── val/               # Validation images
│   └── labels/
│       ├── train/             # Training YOLO annotation bounding box files (.txt)
│       └── val/               # Validation YOLO annotation bounding box files (.txt)
├── brain-tumor.ipynb          # Jupyter Notebook for model initialization & training
├── brain-tumor-test1.ipynb    # Jupyter Notebook for testing & inference on trained weights
├── data.yaml                  # Local dataset configuration (paths & class labels)
├── yolov10n.pt                # Pretrained YOLOv10 Nano base weights
├── tumor.jpg                  # Sample test image for inference demonstration
├── brain-tumor.zip            # Archived dataset download
└── README.md                  # Project documentation
```

---

## 📊 Dataset & Classes

The dataset contains MRI brain scan images formatted for YOLO object detection, split into training and validation subsets.

### Classes
| Class ID | Class Name | Description |
| :---: | :---: | :--- |
| `0` | **negative** | Normal brain scan (no tumor detected) |
| `1` | **positive** | Brain scan containing identified tumor regions |

### Dataset Configuration (`data.yaml`)
```yaml
path: '/path/to/projects/data-science/datasets'
train: images/train
val: images/val

names:
  0: negative
  1: positive
```

---

## ⚙️ Installation & Setup

### Prerequisites
- **Python 3.10+** (Python 3.12 recommended)
- **PyTorch** (CPU or GPU with CUDA support)

### Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/BharathPESU/data-science.git
   cd data-science
   ```

2. **Install Required Packages**
   ```bash
   pip install ultralytics torch torchvision opencv-python jupyterlab
   ```

---

## 🚀 Usage Guide

### 1. Model Training

Open and run `brain-tumor.ipynb` or use Python directly:

```python
from ultralytics import YOLO

# Load pretrained YOLOv10 Nano model
model = YOLO('yolov10n.pt')

# Configure training parameters
params = {
    'data': 'data.yaml',
    'epochs': 30,
    'imgsz': 640,
    'cache': False,
    'patience': 10,
    'lr0': 0.01,
    'lrf': 0.001,
    'translate': 0.1,
    'scale': 0.5,
    'fliplr': 0.5
}

# Start training
model.train(**params)
```

Alternatively, train via the **Ultralytics CLI**:
```bash
yolo task=detect mode=train model=yolov10n.pt data=data.yaml epochs=30 imgsz=640
```

### 2. Model Evaluation & Inference

After training, model checkpoints and metrics will be saved in `runs/detect/train/weights/best.pt`.

To perform inference on sample images using `brain-tumor-test1.ipynb` or Python:

```python
from ultralytics import YOLO

# Load trained model
trained_model = YOLO('runs/detect/train/weights/best.pt')

# Run prediction on sample image
results = trained_model('tumor.jpg')

# Display or save results
results[0].show()
```

---

## 🛠️ Model Parameters & Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :---: | :--- |
| **Model** | `YOLOv10n` | Nano model architecture (2.7M parameters, 8.4 GFLOPs) |
| **Input Resolution** | `640 x 640` | Image dimensions for input tensors |
| **Epochs** | `30` | Number of training epochs |
| **Initial LR (`lr0`)** | `0.01` | Initial learning rate |
| **Final LR (`lrf`)** | `0.001` | Final learning rate ratio |
| **Horizontal Flip (`fliplr`)** | `0.5` | Left-right flip probability |
| **Translation (`translate`)** | `0.1` | Image translation fraction |
| **Scaling (`scale`)** | `0.5` | Image gain scale multiplier |

---

## 📜 License & References

- **Ultralytics YOLOv10**: [Ultralytics Documentation](https://docs.ultralytics.com/)
- **Dataset Source**: [Ultralytics Brain Tumor Dataset](https://docs.ultralytics.com/datasets/detect/brain-tumor/)
