"""Postprocess OCR output into JSON-serializable structure."""
import json
import re
from pathlib import Path
from datetime import datetime


def clean_text(text):
    """Clean extracted text."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[|\\]', '', text)
    return text.strip()


def parse_regions(ocr_result):
    """Parse OCR with regions result into structured format."""
    blocks = []
    if not ocr_result:
        return blocks
    if "quad_boxes" in ocr_result and "labels" in ocr_result:
        for bbox, label in zip(ocr_result["quad_boxes"], ocr_result["labels"]):
            blocks.append({
                "text": clean_text(label),
                "bbox": bbox
            })
    return blocks


def extract_key_value_pairs(text, separators=None):
    """Extract key-value pairs from text."""
    separators = separators or [":", "="]
    pattern = f"[{''.join(re.escape(s) for s in separators)}]"
    pairs = {}
    lines = text.split('\n')
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = re.split(pattern, line, maxsplit=1)
        if len(parts) == 2:
            key = clean_text(parts[0])
            value = clean_text(parts[1])
            if key and len(key) < 50:
                pairs[key] = value
    return pairs


def extract_tables(text):
    """Extract table-like structures from text."""
    lines = text.strip().split('\n')
    tables = []
    for line in lines:
        cells = re.split(r'\s{2,}|\t', line.strip())
        cells = [c.strip() for c in cells if c.strip()]
        if len(cells) > 1:
            tables.append(cells)
    return tables


def format_raw_text(text):
    """Format raw text with line breaks for readability."""
    # Add line breaks before common row starters
    formatted = text
    # Add newlines before capitalized words that might be row starts
    formatted = re.sub(r'(No|Yes|Both)([A-Z])', r'\1\n\2', formatted)
    # Add newlines before known patterns
    formatted = re.sub(r'(extraction)([A-Z])', r'\1\n\2', formatted)
    return formatted


def to_json(data, indent=2):
    """Convert to JSON string."""
    return json.dumps(data, indent=indent, ensure_ascii=False)


def save_json(data, output_path):
    """Save data to JSON file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def create_output(image_path, raw_text, regions=None, key_values=None, tables=None, metadata=None):
    """Create structured output document."""
    output = {
        "source": str(image_path),
        "timestamp": datetime.now().isoformat(),
        "raw_text": raw_text,
        "formatted_text": format_raw_text(raw_text)
    }
    if regions:
        output["regions"] = regions
    if key_values:
        output["key_value_pairs"] = key_values
    if tables:
        output["tables"] = tables
    if metadata:
        output["metadata"] = metadata
    return output
