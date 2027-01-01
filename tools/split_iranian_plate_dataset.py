#!/usr/bin/env python3
"""Assign whole vehicle groups to train/validation/test without frame leakage.

Input JSONL records must include vehicle_group_id: a stable pseudonymous ID
shared by images of the same vehicle. Do not use a raw registration number
as this ID. Output preserves all fields except the helper ID, which is removed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath


def stable_bucket(group_id: str, seed: str) -> float:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def choose_split(bucket: float, train: float, validation: float) -> str:
    if bucket < train:
        return "train"
    if bucket < train + validation:
        return "validation"
    return "test"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--validation", type=float, default=0.1)
    parser.add_argument("--seed", default="iran-plate-v1")
    args = parser.parse_args()

    if (not math.isfinite(args.train) or not math.isfinite(args.validation)
            or args.train <= 0 or args.validation <= 0
            or args.train + args.validation >= 1):
        parser.error("--train and --validation must be positive and sum to less than 1")
    if not args.input.is_file():
        parser.error(f"input manifest not found: {args.input}")

    records = []
    groups: dict[str, str] = {}
    errors = []
    with args.input.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
                group_id = item.get("vehicle_group_id")
                if not isinstance(group_id, str) or not group_id.strip():
                    raise ValueError("vehicle_group_id is required")
                image = item.get("image")
                if not isinstance(image, str) or not image.strip():
                    raise ValueError("image path is required")
                image_path = PurePosixPath(image.replace("\\", "/"))
                if image_path.is_absolute() or ".." in image_path.parts:
                    raise ValueError("image path must be relative and stay inside the dataset")
                if image != image.strip():
                    raise ValueError("image path must not have surrounding whitespace")
                if image in groups:
                    raise ValueError(f"duplicate image path: {image}")
                groups[image] = group_id
                records.append(item)
            except (json.JSONDecodeError, AttributeError, ValueError) as exc:
                errors.append(f"line {line_number}: {exc}")

    if errors:
        print("\n".join(errors))
        return 1
    if not records:
        print("input manifest contains no image records")
        return 1

    assignment = {
        group_id: choose_split(stable_bucket(group_id, args.seed), args.train, args.validation)
        for group_id in set(groups.values())
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for item in records:
            clean = dict(item)
            group_id = clean.pop("vehicle_group_id")
            clean["split"] = assignment[group_id]
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")

    counts = {name: 0 for name in ("train", "validation", "test")}
    for split in assignment.values():
        counts[split] += 1
    print(f"Wrote {len(records)} images from {len(assignment)} vehicle groups.")
    print("Vehicle groups per split: " + ", ".join(f"{key}={counts[key]}" for key in counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
