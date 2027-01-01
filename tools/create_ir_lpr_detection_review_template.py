#!/usr/bin/env python3
"""Create a human-review CSV template from an IR-LPR candidate JSONL manifest.

The template deliberately omits plate transcriptions. Reviewers must inspect each
source image, approve/reject the proposed box, correct normalized coordinates,
and assign a pseudonymous vehicle_group_id (never use the registration number).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FIELDS = (
    "image", "approved", "bbox_x", "bbox_y", "bbox_width", "bbox_height",
    "plate_type", "vehicle_group_id",
)


def create_template(manifest: Path, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    rows = []
    with manifest.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"manifest line {line_no}: invalid JSON") from exc
            if not isinstance(item, dict):
                raise ValueError(f"manifest line {line_no}: expected object")
            image = item.get("image")
            bbox = item.get("bbox")
            if not isinstance(image, str) or not image or image in seen:
                raise ValueError(f"manifest line {line_no}: missing or duplicate image")
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise ValueError(f"manifest line {line_no}: invalid proposed bbox")
            seen.add(image)
            rows.append({
                "image": image,
                "approved": "",
                "bbox_x": f"{float(bbox[0]):.8f}",
                "bbox_y": f"{float(bbox[1]):.8f}",
                "bbox_width": f"{float(bbox[2]):.8f}",
                "bbox_height": f"{float(bbox[3]):.8f}",
                "plate_type": "other_iranian",
                "vehicle_group_id": "",
            })
    if not rows:
        raise ValueError("candidate manifest is empty")
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = create_template(args.manifest, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Created review template with {count} candidate rows: {args.output}")
    print("Fill approved yes/no, verify/correct bbox, and assign pseudonymous vehicle_group_id.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
