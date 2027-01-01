#!/usr/bin/env python3
"""Apply explicit human review to full-plate boxes before detector training.

CSV columns: image,approved,bbox_x,bbox_y,bbox_width,bbox_height,plate_type,vehicle_group_id
Coordinates are normalized to the source image. Every candidate needs a decision.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

PLATE_TYPES = {"private", "taxi", "public", "diplomatic", "military", "motorcycle", "other_iranian"}


def split_for_group(group_id: str, seed: str) -> str:
    digest = hashlib.sha256((seed + "\\0" + group_id).encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if value < 0.8 else "validation" if value < 0.9 else "test"


def load_manifest(path: Path) -> dict[str, dict]:
    items = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            image = item.get("image") if isinstance(item, dict) else None
            if not isinstance(image, str) or not image or image in items:
                raise ValueError(f"{path}:{line_no}: missing or duplicate image path")
            items[image] = item
    if not items:
        raise ValueError("candidate manifest is empty")
    return items


def apply_reviews(manifest: dict[str, dict], review_csv: Path, seed: str) -> tuple[list[dict], dict]:
    decisions = {}
    with review_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "approved", "bbox_x", "bbox_y", "bbox_width", "bbox_height", "plate_type", "vehicle_group_id"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("review CSV missing required columns: " + ", ".join(sorted(required)))
        for line_no, row in enumerate(reader, 2):
            image = (row.get("image") or "").strip()
            if not image or image in decisions or image not in manifest:
                raise ValueError(f"review CSV line {line_no}: empty, duplicate, or unknown image")
            raw = (row.get("approved") or "").strip().lower()
            if raw not in {"yes", "no", "true", "false", "1", "0"}:
                raise ValueError(f"review CSV line {line_no}: approved must be yes/no")
            approved = raw in {"yes", "true", "1"}
            if not approved:
                decisions[image] = None
                continue
            try:
                bbox = [float(row[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height")]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"review CSV line {line_no}: invalid bbox") from exc
            x, y, width, height = bbox
            if any(not math.isfinite(v) for v in bbox) or x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > 1 or y + height > 1:
                raise ValueError(f"review CSV line {line_no}: bbox must be normalized and inside image")
            plate_type = (row.get("plate_type") or "").strip()
            group = (row.get("vehicle_group_id") or "").strip()
            if plate_type not in PLATE_TYPES or not group:
                raise ValueError(f"review CSV line {line_no}: valid plate_type and vehicle_group_id required")
            decisions[image] = {"bbox": bbox, "plate_type": plate_type, "vehicle_group_id": group}
    missing = set(manifest) - set(decisions)
    if missing:
        raise ValueError(f"review incomplete: {len(missing)} candidate(s) have no decision")
    records = []
    for image, decision in sorted(decisions.items()):
        if decision is None:
            continue
        records.append({
            "image": image,
            "bbox": decision["bbox"],
            "plate_type": decision["plate_type"],
            "vehicle_group_id": decision["vehicle_group_id"],
            "split": split_for_group(decision["vehicle_group_id"], seed),
            "review_required": False,
            "review_status": "approved",
        })
    group_splits = {}
    for item in records:
        group = item["vehicle_group_id"]
        previous = group_splits.setdefault(group, item["split"])
        if previous != item["split"]:
            raise ValueError("vehicle group split inconsistency")
    counts = {name: sum(item["split"] == name for item in records) for name in ("train", "validation", "test")}
    report = {
        "candidate_count": len(manifest),
        "reviewed_count": len(decisions),
        "approved_count": len(records),
        "rejected_count": len(manifest) - len(records),
        "image_counts_by_split": counts,
        "vehicle_groups": len(group_splits),
        "vehicle_group_disjoint": True,
        "training_ready": all(counts[name] > 0 for name in ("train", "validation", "test")),
        "note": "Review completion and split presence do not guarantee sufficient class balance or detector quality.",
    }
    return records, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="ir-lpr-reviewed-detection-v1")
    args = parser.parse_args()
    try:
        records, report = apply_reviews(load_manifest(args.manifest), args.reviews, args.seed)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\\n")
    args.output.with_suffix(args.output.suffix + ".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
