# 🚗📱 DriveSafe Vision — Embedded Detection of Cell Phone Use While Driving

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-YOLOv8n-blueviolet)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-MobileNetV2-orange?logo=tensorflow&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Hardware-Raspberry%20Pi%204-C51A4A?logo=raspberrypi&logoColor=white)
![Telegram API](https://img.shields.io/badge/Alerts-Telegram%20Bot%20API-26A5E4?logo=telegram&logoColor=white)

**DriveSafe Vision** is an embedded Computer Vision and Deep Learning (*Edge AI*) system designed to automatically detect improper cell phone use by drivers in real time while driving.

Developed as an Undergraduate Thesis in **Information Engineering** at the **Federal University of ABC (UFABC)**, the system operates autonomously on a **Raspberry Pi 4 Model B** single-board computer integrated with a **Logitech Brio 100** laboratory webcam (Full HD 1080p, USB-A connection via V4L2/OpenCV protocol), using a two-stage hybrid architecture (**YOLOv8n + MobileNetV2**) that sends instant photographic alerts to fleet management via the **Telegram API**, without requiring continuous video recording.

---

## 💻 Technologies and Libraries Used

The entire system source code was developed in **Python** (`Python 3.10+` / `Python 3.13`), integrating the following libraries and inference engines:

| Library / Tool | Where and How It Was Used in the Project |
|:---|:---|
| **`Python 3`** | Primary development language for all capture, preprocessing, cascade inference, temporal state machine, and reporting modules. |
| **`OpenCV` (`cv2`)** | Video capture directly from the laboratory USB webcam (**Logitech Brio 100**) via V4L2 (`VideoCapture`), resizing via bilinear interpolation (`resize` to `640×640` and `256×256`), color space conversion (`cvtColor` from `BGR` to `RGB`), visual panel/HUD rendering (`rectangle`, `putText`), and JPEG compression of the evidence frame directly in RAM (`imencode`). |
| **`ONNX Runtime` (`onnxruntime`)** | Lightweight C++ inference engine used in the embedded version (**Raspberry Pi 4**) to run the 1st-stage detector (**YOLOv8n** exported to `.onnx`) on the CPU (`CPUExecutionProvider`), eliminating the PyTorch dependency. |
| **`LiteRT / TensorFlow Lite` (`ai_edge_litert` / `tflite_runtime`)** | Lightweight interpreter used in the 2nd stage to run the **MobileNetV2** classifier converted to a static `.tflite` graph (`float32`), accelerating inference by ~6× on the Raspberry Pi CPU with no loss of accuracy. |
| **`Ultralytics` (`ultralytics`)** | Used in the benchtop version (**PC**) to load the **YOLOv8n** detector weights (`yolov8n.pt`) and to export the model to the open **ONNX** standard. |
| **`TensorFlow / Keras` (`tensorflow.keras`)** | Used for supervised training, domain *fine-tuning*, the `preprocess_input` normalization function, and comparative tests between `.keras` and `.tflite` on the computer. |
| **`NumPy` (`numpy`)** | High-performance matrix manipulation on image tensors: conversion to `float32`, radiometric normalization (`[0, 1]` and `[-1, 1]`), channel transposition (`HWC` $\to$ `CHW` for ONNX), batch dimension expansion (`expand_dims`), winning class lookup (`argmax`), and statistical latency calculations (mean, variance, standard deviation). |
| **`Pandas` (`pandas`)** | Structuring telemetry records into *DataFrames* and automatically exporting the two final CSV reports: detailed frame-by-frame log (`resultados_yolo_mob.csv`) and consolidated session summary (`resumo_yolo_mob.csv`). |
| **`Requests` (`requests`)** | HTTP client used to communicate with the **Telegram REST API**, sending text notifications (`sendMessage`) and violation photos from a memory buffer (`sendPhoto`) via `POST` requests with timeout control. |
| **`Collections` (`deque`), `Time`, `OS`, and `Argparse`** | Native Python modules used for: sliding window moving average of predictions (`deque`), high-precision timing (`perf_counter`) and persistence/cooldown control (`time`), secure reading of credentials from environment variables (`os.environ`, `CAM_INDEX`), and command-line argument parsing (`argparse`: `--video`, `--keras`). |

---

## 🎯 Key Features

- **Two-Stage Hybrid Architecture (Zero False Positives):**
  - **1st Stage (Spatial Filter — YOLOv8n via ONNX Runtime):** spatially locates cell phones in the scene (class 67 of the MS COCO dataset), discarding visually similar objects held by the driver (water bottles, aluminum cans, snack packages, glasses).
  - **2nd Stage (Contextual Validator — MobileNetV2 via TensorFlow Lite):** conditionally triggered to analyze the driver's posture and confirm actual cell phone use while driving (threshold $\tau = 0.05$).
- **Edge Computing Optimization (*Edge AI*):**
  - Conversion of the classifier to a static **TensorFlow Lite (`float32`)** graph, delivering a **~6× CPU speedup** (from 15.76 FPS to 93.08 FPS on PC) with zero numerical accuracy loss (`divergence = 0.0000`).
  - Execution of the object detector via **ONNX Runtime**, eliminating the memory overhead of training frameworks (PyTorch/TensorFlow) on the Raspberry Pi 4.
- **Digital Image Processing with OpenCV:**
  - Standardized capture at $640 \times 480$ pixels directly from the **Logitech Brio 100** laboratory USB webcam via the Linux V4L2 driver;
  - Color correction ($\text{BGR} \to \text{RGB}$), bilinear interpolation resampling ($640 \times 640$ and $256 \times 256$), and radiometric normalization ($[0, 1]$ and $[-1, 1]$);
  - High-visibility rendering of a dynamic status bar, bounding boxes, and violation timer.
- **Temporal State Machine and Telegram Alerts:**
  - **Minimum usage persistence ($2.0\text{ s}$):** filters out quick, natural driving movements;
  - **Brief occlusion tolerance ($2.0\text{ s}$):** prevents resetting the timer during quick changes in hand or steering wheel angle;
  - **Cooldown interval ($30.0\text{ s}$):** avoids repeated notification overload and respects Telegram API rate limits;
  - **In-RAM transmission:** compresses the evidence frame to JPEG directly in a volatile memory buffer and sends it via HTTPS to Telegram, preserving the microSD card and driver privacy.

---

## 🧠 System Architecture

```mermaid
flowchart LR
    A["USB Webcam (Logitech Brio 100)\n(640x480 px)"] --> B["OpenCV Preprocessing\n(BGR->RGB, Resize, Norm.)"]
    B --> C{"1st Stage: YOLOv8n\n(ONNX Runtime)\nPhone detected?"}
    C -- No --> D["Status: NO PHONE\n(Safe Driving)"]
    C -- Yes --> E{"2nd Stage: MobileNetV2\n(TFLite float32)\nProbability > 0.05?"}
    E -- No --> D
    E -- Yes --> F{"Temporal Persistence\nContinuous use >= 2.0s\nand outside Cooldown (30s)?"}
    F -- Yes --> G["JPEG Compression in RAM\n+ Send via Telegram API"]