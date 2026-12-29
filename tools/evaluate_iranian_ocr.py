#!/usr/bin/env python3
"""Evaluate Iranian plate OCR predictions using CER and exact plate accuracy.

Input JSONL rows require: split, plate_type, plate_text, prediction.
This evaluates supplied predictions only; it does not run an OCR model.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def normalize(value: str) -> str:
    table = str.maketrans({
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
        "ك": "ک", "ي": "ی", "ى": "ی",
    })
    return "".join(value.translate(table).split())


def edit_distance(reference: str, hypothesis: str) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row_index, ref_char in enumerate(reference, 1):
        current = [row_index]
        for col_index, hyp_char in enumerate(hypothesis, 1):
            current.append(min(
                current[-1] + 1,
                previous[col_index] + 1,
                previous[col_index - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def summarize(rows: list[dict[str, str]]) -> dict[str, int | float]:
    errors = 0
    characters = 0
    exact = 0
    for row in rows:
        reference = normalize(row["plate_text"])
        prediction = normalize(row["prediction"])
        errors += edit_distance(reference, prediction)
        characters += len(reference)
        exact += reference == prediction
    return {
        "samples": len(rows),
        "character_errors": errors,
        "reference_characters": characters,
        "character_error_rate": errors / characters if characters else 0.0,
        "exact_matches": exact,
        "exact_plate_accuracy": exact / len(rows) if rows else 0.0,
    }


def load_rows(path: Path) -> list[dict[str, str]]:
    rows = []
    errors = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError("expected a JSON object")
            for key in ("split", "plate_type", "plate_text", "prediction"):
                if not isinstance(item.get(key), str) or not item[key].strip():
                    raise ValueError(f"{key} must be a non-empty string")
            if item["split"] not in {"train", "validation", "test"}:
                raise ValueError("invalid split")
            rows.append(item)
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"line {line_number}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    if not rows:
        raise ValueError("no evaluation rows found")
    return rows


def build_report(rows: list[dict[str, str]]) -> dict[str, object]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[f"split:{row['split']}"].append(row)
        groups[f"plate_type:{row['plate_type']}"].append(row)
    return {
        "overall": summarize(rows),
        "by_split": {
            name.removeprefix("split:"): summarize(group)
            for name, group in sorted(groups.items()) if name.startswith("split:")
        },
        "by_plate_type": {
            name.removeprefix("plate_type:"): summarize(group)
            for name, group in sorted(groups.items()) if name.startswith("plate_type:")
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL with reference and predicted text")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    if not args.predictions.is_file():
        parser.error(f"prediction file not found: {args.predictions}")
    try:
        report = build_report(load_rows(args.predictions))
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
