# Face Mask Detection using YOLOv8

A real-time **Face Mask Detection** system built using **YOLOv8** and trained on a custom dataset. The model detects whether a person is wearing a face mask or not and supports inference on images, videos, and live webcam streams. The trained model is also exported to **ONNX** for deployment.

---

## Project Overview

This project implements an end-to-end object detection pipeline using **YOLOv8**. A custom face mask dataset was prepared in YOLO format, and the model was fine-tuned using transfer learning. After training, the model was evaluated using standard object detection metrics including Precision, Recall, mAP@50 and mAP@50-95.

The project demonstrates:

- Custom dataset preparation
- YOLOv8 model training
- Model evaluation
- Image detection
- Video detection
- Webcam detection
- ONNX model export

---

## Features

- Real-time Face Mask Detection
- Custom YOLOv8 Training
- Image Detection
- Video Detection
- Live Webcam Detection
- ONNX Model Export
- CUDA GPU Training Support

---

## Technologies Used

- Python
- PyTorch
- Ultralytics YOLOv8
- OpenCV
- NumPy
- ONNX

---

## Project Structure

```text
Face-Mask-Detection-YOLOv8/
│
├── dataset/
│   ├── data.yaml
│   └── classes.txt
│
├── results/
│
├── training output images/
│
├── validation output images/
│
├── weights/
│   ├── best.pt
│   └── best.onnx
│
├── train.py
├── predict.py
├── webcam.py
├── export.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Dataset

The dataset is not included in this repository because of its size.

Download it from Kaggle:

:contentReference[oaicite:0]{index=0}

The dataset contains approximately **6900 images** divided into **Train**, **Validation**, and **Test** sets with two classes: **mask** and **no-mask**. :contentReference[oaicite:1]{index=1}

After downloading, organize it as:

```text
dataset/

├── train/
│   ├── images/
│   └── labels/

├── validate/
│   ├── images/
│   └── labels/

├── test/
│   ├── images/
│   └── labels/

├── classes.txt
└── data.yaml
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/Krish01-bit/Face-Mask-Detection-YOLOv8.git

cd Face-Mask-Detection-YOLOv8
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Training

Run

```bash
python train.py
```

Training Configuration

| Parameter | Value |
|-----------|------:|
| Model | YOLOv8 Nano |
| Epochs | 50 |
| Image Size | 640×640 |
| Batch Size | 16 |
| Optimizer | Auto |
| GPU | NVIDIA RTX 3050 Laptop GPU |

---

## Image Detection

```bash
python predict.py
```

---

## Webcam Detection

```bash
python webcam.py
```

---

## Export Model

```bash
python export.py
```

or

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
model.export(format="onnx")
```

---

## Model Performance

| Metric | Score |
|--------|------:|
| Precision | **96.6%** |
| Recall | **94.9%** |
| mAP@50 | **97.9%** |
| mAP@50-95 | **74.7%** |

---

## Training Results

The repository includes:

- Training Curves
- Precision–Recall Curve
- Precision Curve
- Recall Curve
- F1 Curve
- Confusion Matrix
- Training Batch Visualizations
- Validation Predictions

---

## Future Improvements

- TensorRT Optimization
- YOLOv8s / YOLOv8m Training
- Web Application Deployment
- NVIDIA Jetson Deployment
- Larger and More Diverse Dataset

---

