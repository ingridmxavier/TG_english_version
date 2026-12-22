# 🚗📱 DriveSafe Vision — Embedded Detection of Mobile Phone Use While Driving

[![Paper](https://img.shields.io/badge/Paper-JPAUT%20v.9%20n.2%20(2026)-informational)](https://jpaut.com.br/index.php/jpaut/article/view/108)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-YOLOv8n-blueviolet)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-MobileNetV2-orange?logo=tensorflow&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Hardware-Raspberry%20Pi%204-C51A4A?logo=raspberrypi&logoColor=white)
![Telegram API](https://img.shields.io/badge/Alerts-Telegram%20Bot%20API-26A5E4?logo=telegram&logoColor=white)

**DriveSafe Vision** is an embedded Computer Vision and Deep Learning (Edge AI) system designed to detect, automatically and in real time, improper mobile phone use by drivers while the vehicle is in motion.

Developed as an undergraduate thesis in **Information Engineering** at the **Federal University of ABC (UFABC)**, Brazil, the system runs autonomously on a **Raspberry Pi 4 Model B** single-board computer connected to a **Logitech Brio 100** laboratory webcam (Full HD 1080p, USB-A connection via V4L2/OpenCV). It uses a hybrid two-stage architecture (**YOLOv8n + MobileNetV2**) and sends instant photo alerts to fleet management through the **Telegram API**, with no need for continuous video recording.

📄 **Published paper:** [Real-Time Mobile Phone Detection in Driving Environments](https://jpaut.com.br/index.php/jpaut/article/view/108), *Journal of Production and Automation (JPAUT)*, 2026. If you use this work, please [cite it](#-how-to-cite).

---

## 💻 Technologies and Libraries

All of the system's source code was written in **Python** (`Python 3.10+` / `Python 3.13`), using the following libraries and inference engines:

| Library / Tool | Where and How It Is Used in the Project |
|:---|:---|
| **`Python 3`** | Main development language for all modules: capture, preprocessing, cascaded inference, temporal state machine and report generation. |
| **`OpenCV` (`cv2`)** | Video capture directly from the USB laboratory webcam (**Logitech Brio 100**) via V4L2 (`VideoCapture`), resizing with bilinear interpolation (`resize` to `640×640` and `256×256`), color space conversion (`cvtColor` from `BGR` to `RGB`), drawing of the on-screen display/HUD (`rectangle`, `putText`) and JPEG compression of the evidence frame directly in RAM (`imencode`). |
| **`ONNX Runtime` (`onnxruntime`)** | Lightweight C++ inference engine used in the embedded version (**Raspberry Pi 4**) to run the first-stage detector (**YOLOv8n** exported to `.onnx`) on the CPU (`CPUExecutionProvider`), removing the dependency on PyTorch. |
| **`LiteRT / TensorFlow Lite` (`ai_edge_litert` / `tflite_runtime`)** | Lightweight interpreter used in the second stage to run the **MobileNetV2** classifier converted to a static `.tflite` graph (`float32`), speeding up inference by ~6× on the Raspberry Pi CPU with no loss of accuracy. |
| **`Ultralytics` (`ultralytics`)** | Used in the benchtop version (**PC**) to load the **YOLOv8n** detector weights (`yolov8n.pt`) and to export the model to the open **ONNX** format. |
| **`TensorFlow / Keras` (`tensorflow.keras`)** | Used for supervised training, domain fine-tuning, the `preprocess_input` normalization function and the comparative tests between `.keras` and `.tflite` on the computer. |
| **`NumPy` (`numpy`)** | High-performance matrix operations on image tensors: conversion to `float32`, pixel value normalization (`[0, 1]` and `[-1, 1]`), channel transposition (`HWC` → `CHW` for ONNX), addition of the batch dimension (`expand_dims`), selection of the winning class (`argmax`) and latency statistics (mean, variance, standard deviation). |
| **`Pandas` (`pandas`)** | Organization of telemetry records into DataFrames and automatic export of the two final CSV reports: a detailed frame-by-frame log (`resultados_yolo_mob.csv`) and a consolidated session summary (`resumo_yolo_mob.csv`). |
| **`Requests` (`requests`)** | HTTP client used to communicate with the **Telegram REST API**, sending text notifications (`sendMessage`) and photos of the violation from a memory buffer (`sendPhoto`) through `POST` requests with timeout control. |
| **`Collections` (`deque`), `Time`, `OS` and `Argparse`** | Native Python modules used for: the sliding-window moving average of predictions (`deque`), high-precision timing (`perf_counter`) and persistence/cooldown control (`time`), secure reading of credentials from environment variables (`os.environ`, `CAM_INDEX`) and command-line arguments (`argparse`: `--video`, `--keras`). |

---

## 🎯 Key Features

- **Hybrid Two-Stage Architecture (Zero False Positives):**
  - **Stage 1 (Spatial Filter — YOLOv8n via ONNX Runtime):** locates mobile phones in the scene (class 67 of the MS COCO dataset), discarding visually similar objects held by the driver (water bottles, aluminum cans, snack packaging, glasses).
  - **Stage 2 (Contextual Validator — MobileNetV2 via TensorFlow Lite):** triggered conditionally to analyze the driver's posture and confirm actual phone use at the wheel (threshold $\tau = 0.05$).
- **Edge AI Optimization:**
  - Conversion of the classifier to a static **TensorFlow Lite (`float32`)** graph, giving a **~6× CPU speedup** (from 15.76 FPS to 93.08 FPS on a computer) with no loss of numerical accuracy (`divergence = 0.0000`).
  - Object detector executed through **ONNX Runtime**, eliminating the memory overhead of training frameworks (PyTorch/TensorFlow) on the Raspberry Pi 4.
- **Digital Image Processing with OpenCV:**
  - Standardized capture at 640 × 480 pixels directly from the **Logitech Brio 100** USB laboratory webcam via the Linux V4L2 driver;
  - Color correction (BGR → RGB), resampling with bilinear interpolation (640 × 640 and 256 × 256) and pixel value normalization ([0, 1] and [-1, 1]);
  - Rendering of a dynamic status bar, bounding boxes and a high-visibility violation timer.
- **Temporal State Machine and Telegram Alerts:**
  - **Minimum use persistence (2.0 s):** filters out quick, natural driving movements;
  - **Tolerance to brief occlusions (2.0 s):** keeps the timer from resetting during quick changes in hand or steering wheel angle;
  - **Cooldown interval (30.0 s):** prevents a flood of repeated notifications and respects the Telegram API limits;
  - **In-memory sending:** compresses the evidence frame to JPEG directly in a volatile memory buffer and sends it to Telegram over HTTPS, sparing the microSD card and preserving the driver's privacy.

---

## 🧠 System Architecture

```mermaid
flowchart LR
    A["USB Webcam (Logitech Brio 100)<br/>(640x480 px)"] --> B["OpenCV Preprocessing<br/>(BGR to RGB, Resize, Norm.)"]
    B --> C{"Stage 1: YOLOv8n<br/>(ONNX Runtime)<br/>Phone detected?"}
    C -- No --> D["Status: NO PHONE<br/>(Safe Driving)"]
    C -- Yes --> E{"Stage 2: MobileNetV2<br/>(TFLite float32)<br/>Probability > 0.05?"}
    E -- No --> D
    E -- Yes --> F{"Temporal Persistence<br/>Continuous use >= 2.0 s<br/>and outside Cooldown (30 s)?"}
    F -- Yes --> G["In-Memory JPEG Compression<br/>+ Sending via Telegram API"]
```

---

## 📊 Main Experimental Results

### 1. Comparison of 8 Deep Learning Architectures (Test 1 — CPU)
All eight architectures were trained/fine-tuned for up to 80 epochs on the *Multi-Class Driver Behavior Image Dataset* (5,726 images split into 70% training, 20% validation and 10% test):

| Rank | Model | Paradigm | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | CPU Latency (ms/img) | FPS (CPU) |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 1st | **RetinaNet** | Detector (one-stage) | 99.65 | 99.65 | 99.65 | 99.65 | 79.4 | 12.6 |
| 1st | **ResNet50** | Classifier | 99.65 | 99.65 | 99.65 | 99.65 | 103.7 | 9.6 |
| **3rd** | **MobileNetV2** ⭐ | **Classifier** | **99.30** | **99.30** | **99.30** | **99.30** | **68.4** | **14.6** |
| 4th | **Faster R-CNN** | Detector (two-stage) | 98.26 | 99.29 | 97.21 | 98.24 | 251.7 | 3.9 |
| 5th | **AlexNet** | Classifier | 98.08 | 97.26 | 98.95 | 98.10 | 63.3 | 15.8 |
| 6th | **VGG16** | Classifier | 97.91 | 97.58 | 98.26 | 97.92 | 132.8 | 7.5 |
| 6th | **SSD300** | Detector (one-stage) | 97.91 | 98.26 | 97.58 | 97.92 | 235.3 | 4.2 |
| **8th** | **YOLOv8n** ⭐ | **Detector (one-stage)** | **84.67** | **79.53** | **93.38** | **85.90** | **51.2** | **19.5** |

> ⭐ **Engineering choice:** **YOLOv8n** (~3.2M parameters, the fastest network on CPU) was selected as the first-stage spatial locator, and **MobileNetV2** (~3.4M parameters, 99.30% F1-Score) as the second-stage contextual validator.

### 2. Keras vs. TensorFlow Lite Optimization (32-bit)
| Metric | Keras Model (`.keras`) | TFLite Model (`.tflite` float32) | Gain |
|:---|:---:|:---:|:---:|
| Mean inference time | 62.89 ms | **9.93 ms** | **6.3× faster** |
| Total cycle per frame | 63.72 ms | **10.74 ms** | **-83.1% latency** |
| Frame rate (FPS) | 15.76 FPS | **93.08 FPS** | **5.9× higher throughput** |
| Numerical divergence | Reference | **0.0000** | **Zero accuracy loss** |

### 3. Validation on the Authors' Own Datasets (`ImgWC` and `ImgRP`)
Evaluation on **908 manually annotated real images** (457 frames captured with the **Logitech Brio 100** laboratory webcam and 451 frames from the embedded test):

| Dataset + Format | Total | TP | TN | FP | FN | Accuracy (%) | Precision (%) | Recall (%) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ImgWC` (Logitech Brio 100 Webcam) + Keras / TFLite | 457 | 298 | 138 | **0** | 21 | **95.40%** | **100.00%** | 93.42% |
| `ImgRP` (Embedded Test) + Keras / TFLite | 451 | 91 | 350 | **0** | 10 | **97.78%** | **100.00%** | 90.10% |

---

## 🛠️ Hardware Used in the Project

- **Embedded Computer:** Raspberry Pi 4 Model B (Broadcom BCM2711 SoC, Quad-Core ARM Cortex-A72 CPU @ 1.5 GHz, 4 GB LPDDR4 RAM)
- **Operating System:** Raspberry Pi OS 64-bit (Debian 12 *Bookworm*)
- **Camera:** **Logitech Brio 100** USB laboratory webcam
  - **Manufacturer:** Logitech
  - **Resolution:** Full HD 1080p / HD 720p @ 30 FPS
  - **Optical Features:** RightLight 2 technology (automatic light balancing), 58° diagonal field of view (dFOV)
  - **Interface:** USB-A connection using the standard Linux Video4Linux2 (V4L2) driver
- **Storage:** 32 GB Class 10 UHS-I microSD card

---

## 📁 Repository Scripts

- **[`telegram_RP_explicado.py`](telegram_RP_explicado.py):** Complete code with explanatory comments for real-time execution on the **Raspberry Pi 4** with a USB webcam (V4L2), ONNX Runtime, Google AI Edge LiteRT and Telegram alerts.
- **[`telegram_RP.py`](telegram_RP.py):** Lean version of the embedded code for production use on the Raspberry Pi 4 with a USB webcam.
- **[`yolo_mob_telegram_explicado.py`](yolo_mob_telegram_explicado.py):** Complete, commented code for benchtop use (**PC / laptop**), with the option to switch between `.keras` and `.tflite` and to test recorded videos or a local webcam.
- **[`yolo_mob_telegram.py`](yolo_mob_telegram.py):** Lean version of the benchtop/desktop script.

> Code comments, on-screen labels and alert messages are in Portuguese.

---

## 📚 How to Cite

> Xavier, I. M., Suyama, R., & Kurashima, C. S. (2026). Real-Time Mobile Phone Detection in Driving Environments. *Journal of Production and Automation (JPAUT)*, *9*(2), 61–72. https://jpaut.com.br/index.php/jpaut/article/view/108

```bibtex
@article{xavier2026drivesafe,
  author  = {Xavier, Ingrid Mara and Suyama, Ricardo and Kurashima, Celso Setsuo},
  title   = {Real-Time Mobile Phone Detection in Driving Environments},
  journal = {Journal of Production and Automation (JPAUT)},
  volume  = {9},
  number  = {2},
  pages   = {61--72},
  year    = {2026},
  issn    = {2595-9573},
  url     = {https://jpaut.com.br/index.php/jpaut/article/view/108}
}
```

---

## 👩‍💻 Author and Advisors

- **Author:** Ingrid Mara Xavier
- **Advisor:** Prof. Dr. Celso Setsuo Kurashima
- **Co-advisor:** Prof. Dr. Ricardo Suyama
- **Institution:** Federal University of ABC (UFABC) — Center for Engineering, Modeling and Applied Social Sciences (CECS) — Information Engineering
- **Year:** 2026
