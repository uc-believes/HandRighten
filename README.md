# HandRighten

> **made it easy, drop a page, get a clean text**  
> A friendly, no-login OCR web app & extensible Python framework powered by **PaddleOCR** and **Microsoft TrOCR** to turn images, PDFs, and handwritten pages into clean, editable text.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-handrighten.vercel.app-ff7a1a.svg)](https://handrighten.vercel.app)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-ffc83d.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-190%20passed%20%7C%2011%20skipped-2ab673.svg)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-f04e37.svg)](LICENSE)

---

## 🌐 Live Web App

Try **HandRighten** right in your browser — no login, no sign-up required:

- **App**: [https://handrighten.vercel.app](https://handrighten.vercel.app)
- **API Docs (Swagger UI)**: [https://handrighten.vercel.app/docs](https://handrighten.vercel.app/docs)

### Web UI Highlights
- **Sunny, minimalistic UI**: warm cream, marigold yellow, tangerine orange, and coral-red design with zero clutter and zero authentication.
- **Built-in cozy music player**: 3 gentle offline **Web Audio API** melodies (*Sunny Morning*, *Citrus Breeze*, *Cozy Desk*) with animated equalizer bars and a volume slider — no external audio files needed.
- **Effortless uploads**: drag & drop, click to browse, or press `Ctrl`+`V` to paste an image directly from your clipboard (`PNG`, `JPG`, `WEBP`, `BMP`, `TIFF`, `PDF`).
- **Simple controls**: **General** (PaddleOCR) / **Handwriting** (TrOCR) mode toggle, 10-language selector, optional *Boost noisy photos* preprocessing toggle (off by default for crisp lined-paper photos), and live backend health dot.
- **Instant results**: editable output area, line/confidence/timing chips, one-click **Copy**, direct **`.txt`** download, and a playful confetti sparkle pop on completion.

---

## ✨ Features

- **Multilingual & Multi-Engine OCR**: PaddleOCR (printed & cursive text across 80+ languages) + Microsoft TrOCR (transformer-based handwriting recognition).
- **PaddleOCR v2 & v3 Compatibility**:
  - Uses detection-only `TextDetection` on PaddleOCR v3 inside `PaddleDetector` to avoid loading unnecessary orientation/unwarping/recognition models and prevent `UVDoc` coordinate drift.
  - Disables `use_doc_orientation_classify` and `use_doc_unwarping` in `PaddleOCR` v3 fallbacks.
  - Sets `PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0` and `enable_mkldnn=False` to prevent oneDNN/PIR `NotImplementedError` crashes on CPU.
  - Guards `dt_polys` / `rec_polys` against NumPy array truthiness errors.
- **Region-Aware TrOCR Recognition**: `TrOCRRecognizer` uses `VisionEncoderDecoderModel`, GPU auto-resolution (`resolve_use_gpu`), `torch.no_grad()`, `max_new_tokens=128`, proportional crop padding, and crops each detected line in reading order.
- **Reading-Order Sorting & Line Grouping**: `group_lines_by_reading_order()` in `src/postprocessing.py` (and matching sorting in `src/ocr_engine.py` and `PaddleRecognizer`) outputs lines cleanly top-to-bottom and merges same-row segments left-to-right.
- **Fixed OpenCV 4.5+ Deskewing**: `deskew()` and `DeskewStep` use `cv2.findNonZero` and normalize `minAreaRect` angles into `[-45, 45]`, preventing upright images from rotating `-90°` sideways.
- **Punctuation-Preserving Spell Correction**: safe spell-checking that keeps leading/trailing punctuation intact.
- **Intelligent Engine Routing & Quality Analysis**: blur/brightness/contrast/noise estimation, handwriting/language detection, and confidence-based fallback chains.
- **Batch Processing & Multi-Format Export**: multithreaded directory processing with TXT, JSON, DOCX, and Searchable PDF exporters.
- **FastAPI REST API + Containerized Vercel Deploy**: serves both the **HandRighten** UI and REST endpoints from a single app (`Dockerfile.vercel` + `vercel.json`).

---

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/uc-believes/HandRighten.git
cd HandRighten

# Install core framework + API dependencies
pip install -e .

# Optional: install PaddleOCR stack (if installing from extras)
pip install -e ".[paddle]"

# Install dev & test dependencies
pip install -e ".[dev]"
```

For local **Handwriting (TrOCR)** mode, also install PyTorch and Transformers:

```bash
pip install torch transformers
```

### 2. Run the HandRighten Web App Locally

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- **Web UI**: `http://127.0.0.1:8000`
- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc**: `http://127.0.0.1:8000/redoc`

### 3. Handwriting Script (`test_handwriting_trocr.py`)

PaddleOCR line detection (`TextDetection`) paired with Microsoft TrOCR (`microsoft/trocr-base-handwritten`):

```bash
python test_handwriting_trocr.py --image path/to/handwritten.jpg

# With CUDA GPU acceleration if available
python test_handwriting_trocr.py --image path/to/handwritten.jpg --gpu
```

### 4. Standalone Script (`main.py`)

```bash
# Basic English OCR
python main.py --image document.png

# Skip preprocessing (recommended for clean high-res or lined-paper images)
python main.py --image page.jpg --lang en --no-preprocess

# Specify language (en, hindi, chinese, french, german, spanish, japanese, korean, arabic, russian)
python main.py --image sample.jpg --lang hindi

# List all supported language shortcuts
python main.py --list-langs

# Save output to a file with custom confidence threshold
python main.py --image scan.jpg --min-confidence 0.65 --output result.txt
```

### 5. CLI Usage

```bash
# Single file OCR
ocr run document.png --lang en

# Export to JSON
ocr run scan.pdf --format json --output result.json

# Batch process a directory
ocr batch ./scans --output-dir ./results --workers 8

# Start the REST API server
ocr serve --port 8000
```

### 6. Python API Usage

```python
from ocr_framework import create_paddle_pipeline

# Create pipeline
pipeline = create_paddle_pipeline(language="en", use_gpu=False)

# Execute OCR
result = pipeline.run("document.png")

# Inspect lines & confidence scores
for page in result.pages:
    for line in page.lines:
        print(f"[{line.confidence:.2f}] {line.text}")
```

### 7. REST API Examples

```bash
# General OCR (PaddleOCR)
curl -X POST "http://127.0.0.1:8000/ocr/image" \
  -F "file=@document.png" \
  -F "language=en" \
  -F "mode=general" \
  -F "preprocess=false"

# Handwriting OCR (TrOCR, when torch & transformers are installed)
curl -X POST "http://127.0.0.1:8000/ocr/image" \
  -F "file=@handwritten.jpg" \
  -F "language=en" \
  -F "mode=handwriting"

# Multi-page PDF / TIFF OCR
curl -X POST "http://127.0.0.1:8000/ocr/pdf" \
  -F "file=@document.pdf" \
  -F "language=en"
```

---

## ☁️ Deployment (Vercel)

HandRighten deploys directly to Vercel from GitHub via:
- **`Dockerfile.vercel`**: installs Debian system libraries required by OpenCV/Paddle (`libxcb1`, `libgl1`, `libglib2.0-0`, `libsm6`, `libxext6`, `libxrender1`, `libgomp1`) and the Python OCR stack, serving `api.main:app` with `uvicorn` on `$PORT`.
- **`pyproject.toml` & `vercel.json`**: sets `[tool.vercel]` entrypoint (`api.main:app`) and enables `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` for bundles above the standard 500 MB Python limit.
- **Writable cache paths**: when `VERCEL` is set, model caches automatically use `/tmp/paddlex`, `/tmp/paddle`, and `/tmp/hf`, with file logging disabled.

**Hosting notes (Vercel Hobby plan)**:
- Maximum request payload size is **4.5 MB** per upload.
- Cold starts download PaddleOCR weights into `/tmp/paddlex` on first OCR request in a fresh instance (default function timeout is 300s).
- `torch` + `transformers` (for the TrOCR **Handwriting** toggle) are omitted from the Vercel image to stay lean inside Hobby's 2 GB RAM; **General** mode (PaddleOCR v3) handles both printed text and cursive handwriting on Vercel, while TrOCR is available locally.

---

## 🏗️ Project Layout

```text
HandRighten/
├── api/                        # FastAPI web service & frontend
│   ├── main.py                 # App entrypoint, static mount, /tmp cache setup
│   ├── dependencies.py         # Cached PaddleOCR & TrOCR pipeline helpers
│   ├── schemas.py              # Pydantic request/response models
│   ├── routes/                 # /health, /version, /ocr/image, /ocr/pdf, /batch
│   └── static/                 # HandRighten sunny web UI
│       ├── index.html          # Minimal no-login interface + music widget
│       ├── styles.css          # Warm yellow/orange/coral design system
│       └── app.js              # Upload/paste, API calls, Web Audio synthesizer
├── ocr_framework/              # Core modular OCR package
│   ├── config/                 # YAML profile loader & schemas
│   ├── detection/              # PaddleDetector (v3 TextDetection + v2 fallback)
│   ├── recognition/            # PaddleRecognizer & TrOCRRecognizer
│   ├── preprocessing/          # Upscale, denoise, fixed DeskewStep, contrast
│   ├── postprocessing/         # Confidence filter & spell correction
│   ├── quality/                # Image quality analyzers
│   ├── intelligence/           # Handwriting/language detection
│   ├── routing/                # Engine selector & fallback manager
│   ├── pipeline/               # Pipeline builder & runner
│   ├── batch/                  # Multithreaded batch processing
│   ├── loaders/                # Image & PDF document loaders
│   ├── exporters/              # TXT, JSON, DOCX, Searchable PDF exporters
│   ├── utils/                  # GPU resolution & model caching
│   └── models/                 # Domain models (OCRLine, PageResult, BoundingBox)
├── src/                        # Standalone script modules (ocr_engine, preprocessing, postprocessing)
├── cli/                        # Typer-based CLI
├── configs/                    # YAML profiles (default, document, receipt, handwriting, batch)
├── tests/                      # Unit & integration test suite
├── main.py                     # Standalone OCR CLI script
├── test_handwriting_trocr.py   # PaddleOCR detection + Microsoft TrOCR script
├── Dockerfile.vercel           # Vercel container image configuration
├── vercel.json                 # Vercel deployment configuration
├── pyproject.toml              # Project metadata, dependencies & Vercel entrypoint
└── requirements.txt            # Python dependency list
```

---

## ⚙️ Configuration Profiles

Pre-configured YAML profiles in `configs/`:

| Profile | Description |
|---|---|
| `default` | General printed text |
| `document` | High-resolution scanned documents |
| `receipt` | Low-contrast receipts and invoices |
| `handwriting` | Handwritten documents (TrOCR engine) |
| `batch` | Directory batch processing |

---

## 🧪 Testing

Run the unit and integration test suite with `pytest`:

```bash
python -m pytest -q
```

Latest verified run: **`190 passed, 11 skipped`**.

---

## 📜 License

Distributed under the [MIT License](LICENSE).
