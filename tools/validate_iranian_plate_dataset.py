#!/usr/bin/env python3
"""Validate a JSONL annotation manifest for Iranian vehicle-plate training data.

Expected JSON object per line:
{"image":"images/example.jpg","split":"train","plate_type":"private","bbox":[0.1,0.2,0.7,0.25],"plate_text":"12 ب 345 67"}

Coordinates are normalized x, y, width, height in the original image.
The script validates metadata and file presence; it does not train a model.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

PLATE_TYPES = {
    "private", "taxi", "public", "diplomatic", "military",
    "motorcycle", "other_iranian",
}
SPLITS = {"train", "validation", "test"}


def validate_record(record: object, line_number: int, root: Path) -> list[str]:
    errors: list[str] = []
    prefix = f"line {line_number}"
    if not isinstance(record, dict):
        return [f"{prefix}: expected a JSON object"]

    required = {"image", "split", "plate_type", "bbox", "plate_text"}
    missing = required - record.keys()
    if missing:
        errors.append(f"{prefix}: missing fields: {', '.join(sorted(missing))}")
        return errors

    image_value = record["image"]
    if not isinstance(image_value, str) or not image_value:
        errors.append(f"{prefix}: image must be a non-empty relative path")
    else:
        image_path = Path(image_value)
        if image_path.is_absolute() or ".." in image_path.parts:
            errors.append(f"{prefix}: image path must stay inside the dataset directory")
        elif not (root / image_path).is_file():
            errors.append(f"{prefix}: image file not found: {image_value}")

    if not isinstance(record["split"], str) or record["split"] not in SPLITS:
        errors.append(f"{prefix}: split must be one of {sorted(SPLITS)}")
    if not isinstance(record["plate_type"], str) or record["plate_type"] not in PLATE_TYPES:
        errors.append(f"{prefix}: unsupported Iranian plate_type: {record['plate_type']!r}")

    bbox = record["bbox"]
    if (not isinstance(bbox, list) or len(bbox) != 4
            or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in bbox)):
        errors.append(f"{prefix}: bbox must be [x, y, width, height] numbers")
    else:
        x, y, width, height = bbox
        if (width <= 0 or height <= 0 or x < 0 or y < 0
                or x + width > 1 or y + height > 1):
            errors.append(f"{prefix}: bbox must be positive and within normalized image bounds")

    plate_text = record["plate_text"]
    if not isinstance(plate_text, str) or not plate_text.strip():
        errors.append(f"{prefix}: plate_text must contain the manually verified Iranian plate text")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL annotation manifest")
    parser.add_argument("--dataset-root", type=Path, default=None,
                        help="Directory containing image paths (default: manifest directory)")
    args = parser.parse_args()
    root = (args.dataset_root or args.manifest.parent).resolve()

    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}")

    errors: list[str] = []
    counts: Counter[str] = Counter()
    seen_images: set[str] = set()
    with args.manifest.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
                continue
            errors.extend(validate_record(record, line_number, root))
            if isinstance(record, dict):
                image = record.get("image")
                split = record.get("split")
                if isinstance(image, str) and isinstance(split, str):
                    if image in seen_images:
                        errors.append(f"line {line_number}: duplicate image annotation: {image}")
                    seen_images.add(image)
                    counts[split] += 1

    if errors:
        print("\n".join(errors))
        print(f"Dataset validation failed with {len(errors)} error(s).")
        return 1

    print(f"Validated {sum(counts.values())} annotation(s): " +
          ", ".join(f"{key}={counts[key]}" for key in sorted(SPLITS)))
    print("Metadata is valid. Character labels still require human review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
