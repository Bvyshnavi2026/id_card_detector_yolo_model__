# 🪪 ID Card Wearing Detection System

A **production-ready** Computer Vision system that detects whether people are visibly wearing ID cards — powered by **YOLO deep learning** and a **FastAPI + custom HTML/CSS/JS** web interface.

---

## 🚀 Quick Start

### 1. Activate the virtual environment

```bash
# Windows
.venv\Scripts\activate
```

### 2. Start the web server

```bash
python server.py
```

### 3. Open your browser

```
http://localhost:8000
```

---

## 🌟 Features

| Feature | Details |
|---------|---------|
| 📤 **Photo Upload** | Drag & drop or browse — instant detection with side-by-side comparison |
| 📷 **Live Camera** | Real-time webcam stream; capture a frame and detect in one click |
| 📊 **Benchmark Suite** | Auto-tests all sample images and shows annotated results |
| ⚡ **Fast API** | FastAPI backend — much faster than Streamlit, full UI control |
| 🎨 **Dark UI** | Beautiful dark-themed custom HTML/CSS/JS dashboard |
| ⬇️ **Download Results** | Save annotated detection output as JPEG |

---

## 📐 Detection Pipeline (4 Stages)

1. **Person Detection** — Pretrained YOLOv11n (COCO) locates all humans
2. **Blur / Distance Filter** — Laplacian variance flags far/blurry subjects as UNCERTAIN
3. **ID Card Detection** — Fine-tuned YOLO (`best.pt`) detects badges & lanyards
4. **Geometric Association** — Verifies card is within the person's upper-body bounds

### Decision logic

| Result | Condition |
|--------|-----------|
| ✅ **ID CARD DETECTED** | Card centre inside upper/mid torso bounding region |
| ❌ **NO ID CARD** | No card detected in person's bounds |
| ⚠️ **UNCERTAIN** | Person too small/blurry to assess |

---

## 📂 Project Structure

```
id_card_detector/
├── server.py              ← FastAPI backend  ★ START HERE
├── static/
│   └── index.html         ← Full web UI (HTML + CSS + JS)
├── webcam.py              ← Standalone OpenCV webcam script
├── detect_image.py        ← CLI image detection
├── train.py               ← Model training
├── evaluate.py            ← Model evaluation (mAP metrics)
├── prepare_dataset.py     ← Dataset preparation
├── data.yaml              ← YOLO dataset config
├── yolo11n.pt             ← Pretrained person detector
├── runs/detect/id_card_training/weights/
│   └── best.pt            ← Trained ID card model
├── datasets/id_cards/     ← Training / validation / test splits
└── sample_media/          ← Built-in benchmark images
```

---

## 🛠️ Tech Stack

- **YOLO**: Ultralytics YOLOv11 — person + ID card detection
- **OpenCV**: Image preprocessing and annotation
- **FastAPI**: High-performance Python web framework
- **Uvicorn**: ASGI server
- **Vanilla JS**: No framework bloat — pure, fast frontend

---

## 🔄 Other Execution Modes

```bash
# CLI image detection
python detect_image.py sample_media/test_wearing_card.jpg

# Standalone OpenCV webcam (separate window)
python webcam.py

# Model training
python train.py --epochs 60 --batch 8

# Model evaluation
python evaluate.py --split test
```
