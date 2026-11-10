<div align="center">

# 🛡️ KLASSIFY Backend (FastAPI)

### Multimodal Deepfake, AI-Generated Media & Scam Message Detection Engine
**Team KLASSIFY** · UAE Hackathon 2026 · Youth Track · Challenge #40: *Building Trust in Digital Content*

![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS_%7C_CUDA_%7C_CPU-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Hugging_Face-Local_Models-FFD21E?logo=huggingface&logoColor=black)
![Languages](https://img.shields.io/badge/Languages-Arabic_%7C_English-2B2A7A)

</div>

---

## 🚀 Overview

**KLASSIFY Backend** is a privacy-first, multimodal verification API built with **FastAPI**, **Local Hugging Face Transformers (PyTorch MPS/CUDA/CPU)**, **C2PA Content Credentials**, and **Digital Signal Processing (DSP) Forensics**.

It powers the **KLASSIFY Expo Go mobile app** and inspects **4 modalities** in real time:
1. 🎬 **Video (`video`)**: Keyframe extraction (`ffmpeg`), Vision Transformer deepfake & AI-generator scoring per frame, inter-frame temporal flicker consistency, C2PA/container metadata, and embedded voice-clone analysis.
2. 🖼️ **Images (`image`)**: Local ViT Deepfake + Diffusion/GAN ensemble, Error Level Analysis (ELA) 16×16 macroblock splicing detection, 2D Fast Fourier Transform (FFT) periodic upsampling spectrum analysis, PRNU sensor noise residual consistency, and C2PA/EXIF inspection.
3. 🎙️ **Audio / Voice Notes (`audio`)**: Local Wav2Vec2 spoof classifier + acoustic DSP forensics (Wiener spectral flatness, high-frequency vocoder cutoff shelf, digital dead-air silence floor vs. room tone, and F0 micro-shimmer regularity).
4. 💬 **Messages / Text (`text` / `msg`)**: Local RoBERTa AI-authorship detector + sentence burstiness stylometry + bilingual **English & Arabic UAE Scam / Phishing / Impersonation** detector (relative emergency impersonation, UAE Pass / Emirates ID / bank OTP harvesting, and malicious shortlinks).

---

## 🧠 Multimodal Detection & Weighted Log-Odds Fusion

```mermaid
flowchart TD
  A["Incoming File or Message<br/>(Video, Image, Audio, or Text)"] --> B["Metadata & C2PA Check<br/>(c2pa-python, JUMBF, EXIF, ffprobe)"]
  B --> C["Visual Pipeline<br/>(HF ViT Deepfake + AI-Image + ELA + 2D-FFT + Temporal Flicker)"]
  B --> D["Voice Pipeline<br/>(HF Wav2Vec2 Spoof + Spectral Flatness + Silence Floor + Prosody)"]
  B --> E["Message Pipeline<br/>(HF RoBERTa AI-Text + Burstiness + UAE EN/AR Scam & Link Inspector)"]
  C --> F["Weighted Log-Odds Fusion & Rule Engine"]
  D --> F
  E --> F
  F --> G["Calibrated Verdict (fake | unsure | ok)<br/>+ Plain Arabic & English Action Plan"]
```

### Exact Mathematical Fusion Formula

Each active signal $i$ with manipulation probability $p_i \in [0.02, 0.98]$ is converted to log-odds and combined using renormalized modality weights $w_i$:

$$l_i = \ln\left(\frac{p_i}{1 - p_i}\right), \qquad S = \sum_i w_i \cdot l_i, \qquad P = \frac{1}{1 + e^{-S}}$$

- **`fake` (Likely fake)**: $P \ge 0.75$, or verified C2PA AI Content Credential, or high-confidence scam/impersonation lure.
- **`ok` (No signs found)**: $P \le 0.25$ and independent signals agree within normal thresholds.
- **`unsure` (Not sure)**: $0.25 < P < 0.75$, or primary signals disagree by more than $0.40$.
- **Missing Metadata Neutrality**: Files stripped by WhatsApp/Telegram re-compression receive `status: "unknown"` (`score: null`) and never penalize the user.
- **Zero-Retention Privacy**: Uploaded files are hashed (`SHA-256`) in memory, analyzed, and deleted inside a `finally` block (`privacy.file_deleted: true`).

---

## ⚡ Quick Start

### 1. Create Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Ensure `ffmpeg` is installed on your machine: `brew install ffmpeg` on macOS).*

### 2. (Optional) Pre-download Local Hugging Face Models

```bash
.venv/bin/python scripts/download_models.py
```

### 3. Run the FastAPI Server

```bash
.venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

When the server starts, it logs your **Expo Go LAN URL** (e.g. `http://192.168.1.x:8000`) and interactive Swagger docs at `http://localhost:8000/docs`.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/analyze` | Upload `file` (video, image, audio, text) or form `text` + optional `kind`. Returns `{ verdict, signals, confidence, fusion, c2pa, forensics, explanation, privacy }`. |
| `POST` | `/analyze/text` | JSON endpoint `{ "text": "...", "sender": "...", "lang": "auto" }` for WhatsApp/SMS AI & scam detection. |
| `GET` | `/samples` | Lists 8 built-in interactive demo scenarios across Video, Image, Audio, and Message (EN/AR). |
| `POST` | `/samples/{id}/analyze` | Runs the live detection pipeline on a built-in sample in 1 tap. |
| `POST` | `/report` | Generates a forensic incident report (`KLS-UAE-...`) with SHA-256 evidence hash & UAE authority contacts. |
| `POST` | `/deepfake_img` | **Deepfake image section** — direct **Deepfake vs Real** classification from the MLTest model (`dima806/deepfake_vs_real_image_detection`). Returns `{ prediction, confidence, fake_probability, verdict, privacy }`. |
| `POST` | `/deepfake_video` | **Deepfake video section** — splits an uploaded video into sampled frame chunks (1 frame/sec by default), classifies each chunk with the same model, aggregates into `{ prediction, mean_fake_probability, max_fake_probability, frames[], verdict }`. Accepts `sample_interval_seconds` and `max_frames` form fields. |
| `POST` | `/deep_fake_audio` | **Deepfake audio section** (AudioModeTest model, `Hemgg/Deepfake-audio-detection`) — decodes wav/mp3/m4a via ffmpeg to 16 kHz mono, splits into time chunks (10s default), classifies each, returns the simple yes/no rule: mean AI probability ≤ 50% → `{ is_real_voice: true }`; above that, fake. Accepts `segment_seconds` and `max_audio_seconds` form fields. |
| `GET` | `/models` | Shows Apple Silicon MPS / CUDA / CPU status and loaded Hugging Face models. |
| `GET` | `/health` | Health and readiness check. |

---

## 🧪 Run Tests

```bash
.venv/bin/pytest -v
```

