import json
from PIL import Image
import numpy as np
import pytest

from ocr_json_pipeline.pipeline import process_image


def _make_test_image(tmp_path):
    # create a small white image for sanity test
    p = tmp_path / "img.png"
    arr = (np.ones((100, 300), dtype=np.uint8) * 255)
    img = Image.fromarray(arr)
    img.save(p)
    return str(p)


def test_process_image_smoke(monkeypatch, tmp_path):
    # monkeypatch pytesseract to avoid external dependency
    def fake_image_to_data(img, lang, config, output_type):
        return {
            "text": ["Hello", "World", ""],
            "conf": ["95", "90", "-1"],
            "left": [10, 60, 0],
            "top": [10, 10, 0],
            "width": [40, 40, 0],
            "height": [10, 10, 0],
        }

    import easyocr
    monkeypatch.setattr(easyocr, "Reader", fake_reader_constructor)

    img = _make_test_image(tmp_path)
    res = process_image(img, langs=["en"])
    assert "words" in res
    assert any(w["text"] == "Hello" for w in res["words"])