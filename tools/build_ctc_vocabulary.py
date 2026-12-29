#!/usr/bin/env python3
"""Build a deterministic CTC vocabulary from reviewed Iranian plate label files.

This creates metadata only; it does not train a recognizer or infer plate text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BLANK = "<blank>"
DIGITS = "0123456789"
PERSIAN_LETTERS = "اآبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
ALIASES = str.maketrans({
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "ك": "ک", "ي": "ی", "ى": "ی",
})


def normalize_label(value: str) -> str:
    return "".join(value.translate(ALIASES).split())


def collect_labels(paths: list[Path]) -> tuple[int, set[str], list[str]]:
    count = 0
    observed: set[str] = set()
    errors: list[str] = []
    allowed = set(DIGITS + PERSIAN_LETTERS)
    for path in paths:
        try:
            raw = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            errors.append(f"{path}: {exc}")
            continue
        if not raw:
            errors.append(f"{path}: empty label")
            continue
        label = normalize_label(raw)
        unsupported = sorted(set(label) - allowed)
        if unsupported:
            errors.append(f"{path}: unsupported character(s): {''.join(unsupported)}")
            continue
        count += 1
        observed.update(label)
    return count, observed, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="Directory containing exported .txt labels")
    parser.add_argument("--output", type=Path, required=True, help="Vocabulary JSON output path")
    args = parser.parse_args()
    if not args.labels.is_dir():
        parser.error(f"label directory not found: {args.labels}")

    paths = sorted(args.labels.rglob("*.txt"))
    count, observed, errors = collect_labels(paths)
    if errors:
        print("\n".join(errors))
        return 1
    if count == 0:
        parser.error("no non-empty .txt labels found")

    # Stable full alphabet keeps train/export/runtime indices identical even
    # when a small dataset does not happen to contain every supported glyph.
    labels = [BLANK, *DIGITS, *PERSIAN_LETTERS]
    payload = {
        "format": "iran-plate-ctc-v1",
        "blank_token": BLANK,
        "blank_index": 0,
        "labels": labels,
        "label_count": len(labels),
        "normalized_samples": count,
        "observed_characters": "".join(ch for ch in labels[1:] if ch in observed),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Wrote {len(labels)} stable CTC labels from {count} reviewed sample(s): {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
