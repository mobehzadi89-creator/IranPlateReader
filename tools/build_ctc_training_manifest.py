#!/usr/bin/env python3
"""Build indexed JSONL training manifests from reviewed CTC crop folders."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

SPLITS = {"train", "validation", "test"}
ALIASES = str.maketrans({
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "ك": "ک", "ي": "ی", "ى": "ی",
})


def normalize_label(value: str) -> str:
    return "".join(value.translate(ALIASES).split())


def load_vocabulary(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = payload.get("labels") if isinstance(payload, dict) else None
    if not isinstance(labels, list) or not labels or labels[0] != "<blank>":
        raise ValueError("vocabulary must contain an ordered labels list with <blank> at index 0")
    if any(not isinstance(label, str) or len(label) != 1 for label in labels[1:]):
        raise ValueError("every non-blank vocabulary entry must be one character")
    if len(set(labels)) != len(labels):
        raise ValueError("vocabulary entries must be unique")
    if payload.get("blank_index") != 0:
        raise ValueError("this training pipeline requires blank_index 0")
    return labels


def build_records(crop_root: Path, labels: list[str]) -> list[dict]:
    indices = {char: index for index, char in enumerate(labels)}
    records = []
    errors = []
    for split in sorted(SPLITS):
        folder = crop_root / split
        if not folder.is_dir():
            continue
        for label_path in sorted(folder.glob("*.txt")):
            image_path = label_path.with_suffix(".jpg")
            if not image_path.is_file():
                errors.append(f"{label_path}: matching JPG crop not found")
                continue
            raw = label_path.read_text(encoding="utf-8").strip()
            label = normalize_label(raw)
            if not label:
                errors.append(f"{label_path}: empty label")
                continue
            unsupported = sorted(set(label) - indices.keys())
            if unsupported:
                errors.append(f"{label_path}: characters missing from vocabulary: {''.join(unsupported)}")
                continue
            records.append({
                "image": image_path.relative_to(crop_root).as_posix(),
                "split": split,
                "label": label,
                "label_indices": [indices[char] for char in label],
            })
    if errors:
        raise ValueError("\n".join(errors))
    if not records:
        raise ValueError("no labeled JPG crops found")
    split_counts = Counter(record["split"] for record in records)
    missing_required = [split for split in ("train", "validation") if split_counts[split] == 0]
    if missing_required:
        raise ValueError(
            "training manifest requires non-empty train and validation splits; "
            f"missing: {', '.join(missing_required)}"
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop_root", type=Path)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.crop_root.is_dir():
        parser.error(f"crop directory not found: {args.crop_root}")
    if not args.vocabulary.is_file():
        parser.error(f"vocabulary file not found: {args.vocabulary}")
    try:
        labels = load_vocabulary(args.vocabulary)
        records = build_records(args.crop_root, labels)
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    counts = Counter(record["split"] for record in records)
    print(f"Wrote {len(records)} CTC training records: " +
          ", ".join(f"{split}={counts[split]}" for split in sorted(SPLITS)))
    print("Image paths are relative to the crop directory; labels use vocabulary indices.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
