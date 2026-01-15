# OCR JSON Pipeline ✅

Minimal OCR pipeline to convert images to a structured JSON output using EasyOCR (default, no Tesseract dependency required).

## Features
- Preprocessing (grayscale + Otsu threshold)
- OCR via EasyOCR (default) — returns JSON with words, confidence and bounding boxes
- Simple CLI and Python API

## Install
1. Create venv and install Python deps:

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -e .[test]
```

2. Notes on runtimes
- EasyOCR will download model weights the first time it runs and requires PyTorch. If you plan to use GPU acceleration, install a CUDA-enabled PyTorch before running.

## Usage
- CLI:

```bash
python -m ocr_json_pipeline.cli path/to/image.jpg -o out.json --lang en
```

- Python API:

```py
from ocr_json_pipeline import process_image
print(process_image("image.png", langs=["en"]))
```

## Tests
Run pytest:

```bash
pytest
```

## Notes
- This project uses EasyOCR by default. Improve preprocessing (deskew, denoise, adaptive thresh) for better results on noisy images.
