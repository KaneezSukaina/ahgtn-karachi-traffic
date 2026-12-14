# AHGTN — Adaptive & Explainable Hybrid AI for Karachi Traffic Flow & Congestion Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0f766e.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Format: IEEE](https://img.shields.io/badge/Report-IEEE%206--Page%20Conference-6d28d9.svg)](paper/ahgtn_ieee_report.pdf)
[![Demo Video](https://img.shields.io/badge/Demo-Watch%20Video-dc2626.svg)](https://drive.google.com/file/d/1sH0vKr1E_dfzG9PLEzmuqwYWrLp56Yxu/view?usp=drive_link)

> **Advanced AI Project — Fall 2026**  
> **Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Karachi Campus  
> **Team:** Kaneez Sukaina (26K-7643) · Sayera Liaquat (26K-7622) · Ayla Imran (26K-7609)  
> **Study Area:** University Road Pilot Corridor (6 junctions: Jail Chowrangi → Hassan Square → Bait-ul-Mukarram → NIPA Chowrangi → Safari Park → NED / KU Gate)  
> **Demo Video:** [Watch Portal Walkthrough on Google Drive](https://drive.google.com/file/d/1sH0vKr1E_dfzG9PLEzmuqwYWrLp56Yxu/view?usp=drive_link)

---

## Overview

Urban traffic in Karachi is highly heterogeneous—motorcycles, cars, rickshaws, buses/minibuses, and freight trucks share lanes under uneven lane discipline, signalized bottlenecks, monsoon rain, and recurring incidents. This project implements the proposed **Adaptive Heterogeneous Graph-Temporal Network (AHGTN)** prototype end to end:

1. **Privacy-Preserving CCTV Adapter (`src/vision/`)**  
   Modular YOLOv8 + ByteTrack adapter (`detector_tracker.py`) and time-window aggregator (`feature_extractor.py`) mapping detections into 14-D corridor features (class-wise counts, total flow, PCU-weighted flow, occupancy, queue proxy, and context). Includes automated Gaussian blur hooks for faces/plates, **no ANPR**, and omits monocular speed unless homography calibration is supplied.
2. **University Road Corridor Simulator (`src/data/`)**  
   Because live Karachi Safe City / agency CCTV feeds require formal written authorization, reproducible experiments run on a physics-inspired 21-day, 5-minute University Road benchmark (`configs/corridor_config.json`) incorporating mixed vehicle shares, AM/PM peaks, rain events, documented incidents, and upstream queue spillback.
3. **Pure-NumPy AHGTN Engine (`src/models/ahgtn_numpy.py`) + PyTorch GPU Companion (`src/models/ahgtn_torch.py`)**  
   Combines a **physical road graph**, a **factorized adaptive graph** (`softmax(ReLU(E1 @ E2^T))`), **dilated causal TCN blocks**, a **GRU sequential encoder**, **learnable gated fusion**, and **multi-horizon heads** predicting `+5`, `+10`, and `+15` minute flow and congestion class (`Free Flow` / `Moderate` / `Severe`). Trained with exact analytical backpropagation and Adam.
4. **Explainable AI (`src/explainability/explainer.py`)**  
   Model-agnostic permutation & occlusion attribution (SHAP-aligned), top-`k` vs. random-`k` faithfulness curve, spatial neighbor weights, and concise natural-language summaries.
5. **Zero-Dependency Interactive Web Portal (`app/`)**  
   Run a live command-center dashboard with an interactive 6-node corridor SVG map, real-time scenario simulator, 24-hour replay timeline, benchmark/ablation tables, and explainability heatmaps.
6. **IEEE Conference Report (`paper/`)**  
   Compiled 6-page IEEEtran PDF (`paper/ahgtn_ieee_report.pdf`) with publication-grade vector figures generated directly from `outputs/results.json`.

---

## Project Structure

```text
ahgtn_karachi_traffic/
├── configs/
│   └── corridor_config.json       # 6-node University Road topology & training config
├── data/                          # Generated synthetic .npz (raw video gitignored!)
├── src/
│   ├── data/corridor_simulator.py # Karachi corridor simulator & leak-free splits
│   ├── vision/
│   │   ├── detector_tracker.py    # YOLOv8 + ByteTrack adapter & privacy blur filter
│   │   └── feature_extractor.py   # 5-min heterogeneous class, PCU, occ & queue bins
│   ├── models/
│   │   ├── ahgtn_numpy.py         # Pure-NumPy AHGTN (exact backprop + Adam)
│   │   ├── ahgtn_torch.py         # PyTorch GPU companion for Colab/Kaggle
│   │   └── baselines.py           # Historical Average & Ridge ML baselines
│   ├── explainability/explainer.py# Permutation/occlusion XAI + faithfulness checks
│   └── evaluation/
│       ├── metrics.py             # MAE, RMSE, WAPE, R², Accuracy, Macro-F1
│       ├── run_experiments.py     # Full benchmark, ablation & camera-held-out suite
│       └── generate_figures.py    # Generates 6 vector PDF figures for IEEE paper
├── app/
│   ├── server.py                  # Lightweight stdlib HTTP server + /api/predict
│   └── static/                    # Interactive SPA (index.html, style.css, app.js)
├── paper/
│   ├── ahgtn_ieee_report.tex      # IEEEtran conference source (max 6 pages)
│   ├── ahgtn_ieee_report.pdf      # Compiled report PDF
│   └── figures/                   # Generated vector figures
├── tests/test_pipeline.py         # Unit tests (shapes, gradients, splits, vision)
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Install minimal dependencies
```bash
pip install -r requirements.txt
```
*(Optional: uncomment `torch`, `ultralytics`, `opencv-python` only if running GPU training on Colab/Kaggle or processing authorized `.mp4` CCTV clips.)*

### 2. Run unit tests
```bash
python -m unittest discover -s tests -v
```

### 3. Reproduce full training, baselines, ablations & XAI
```bash
python -m src.evaluation.run_experiments
python -m src.evaluation.generate_figures
```
Outputs are saved to `outputs/results.json`, `outputs/sample_timeline.json`, `outputs/checkpoints/ahgtn_best.npz`, and `paper/figures/`.

### 4. Launch the Interactive MVP Web Portal
```bash
python app/server.py
```
Open **http://localhost:8000** in your browser.

---

## Ethical & Privacy Safeguards

- **Authorization Required:** No Karachi Safe City or private CCTV video is claimed or bundled. Formal written authorization is mandatory before processing real footage.
- **No Surveillance / Identity Inference:** Facial recognition and ANPR are disabled; raw video paths are `.gitignore`d.
- **Honest Calibration Policy:** Vehicle speed is omitted unless camera homography calibration is available.
- **Decision Support Only:** The prototype does not control signals or issue automated enforcement.

---

## Citation / Team

- **Kaneez Sukaina** — Project coordination, AHGTN architecture design & integration  
- **Sayera Liaquat** — CCTV pipeline design, heterogeneous detection/tracking & traffic features  
- **Ayla Imran** — Graph-temporal baselines, ablation suite, explainability & evaluation  

FAST-NUCES Karachi Campus · Fall 2026 · MIT License
