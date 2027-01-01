#!/usr/bin/env python3
"""Report split/category/character balance for an Iranian plate JSONL manifest."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

DIGIT_MAP = str.maketrans({
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "ك": "ک", "ي": "ی", "ى": "ی",
})
VALID_SPLITS = {"train", "validation", "test"}
VALID_TYPES = {
    "private", "taxi", "public", "diplomatic", "military",
    "motorcycle", "other_iranian",
}


def normalize(text: str) -> str:
    return "".join(text.translate(DIGIT_MAP).split())


def build_report(records: list[dict]) -> dict:
    by_split = Counter()
    by_type = Counter()
    chars = defaultdict(Counter)
    for record in records:
        split = record["split"]
        plate_type = record["plate_type"]
        by_split[split] += 1
        by_type[plate_type] += 1
        chars[split].update(normalize(record["plate_text"]))
    all_chars = sorted(set().union(*(set(counter) for counter in chars.values())))
    total_character_counts = Counter()
    for split_counts in chars.values():
        total_character_counts.update(split_counts)
    rare_character_threshold = 20
    return {
        "total_samples": len(records),
        "total_character_counts": {
            char: total_character_counts[char] for char in all_chars
        },
        "rare_characters_below_threshold": {
            char: total_character_counts[char]
            for char in all_chars if total_character_counts[char] < rare_character_threshold
        },
        "rare_character_threshold": rare_character_threshold,
        "by_split": {key: by_split[key] for key in sorted(VALID_SPLITS)},
        "by_plate_type": dict(sorted(by_type.items())),
        "character_counts_by_split": {
            split: {char: chars[split][char] for char in all_chars}
            for split in sorted(VALID_SPLITS)
        },
        "characters_missing_from_train": [
            char for char in all_chars if chars["train"][char] == 0
        ],
        "characters_missing_from_validation": [
            char for char in all_chars if chars["validation"][char] == 0
        ],
        "characters_missing_from_test": [
            char for char in all_chars if chars["test"][char] == 0
        ],
    }


def load_manifest(path: Path) -> list[dict]:
    records = []
    errors = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError("expected JSON object")
            if item.get("split") not in VALID_SPLITS:
                raise ValueError("invalid or missing split")
            if item.get("plate_type") not in VALID_TYPES:
                raise ValueError("invalid or missing Iranian plate_type")
            label = item.get("plate_text")
            if not isinstance(label, str) or not normalize(label):
                raise ValueError("plate_text must be a non-empty string")
            records.append(item)
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"line {line_number}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    if not records:
        raise ValueError("manifest contains no records")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}")
    try:
        report = build_report(load_manifest(args.manifest))
    except ValueError as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
