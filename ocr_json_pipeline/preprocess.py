"""Preprocessing helpers for OCR pipeline"""
from PIL import Image
from pathlib import Path
import io


def load_image(image_path):
    """Load image from path."""
    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def resize_image(image, max_size=1024):
    """Resize image if too large (helps with speed)."""
    w, h = image.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        new_size = (int(w * ratio), int(h * ratio))
        image = image.resize(new_size, Image.LANCZOS)
    return image


def preprocess(image_path, max_size=1024):
    """Preprocess image for OCR."""
    image = load_image(image_path)
    image = resize_image(image, max_size)
    return image
