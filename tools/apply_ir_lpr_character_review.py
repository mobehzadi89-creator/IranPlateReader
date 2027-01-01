#!/usr/bin/env python3
"""Apply human decisions to IR-LPR character crops and create a safe split manifest.

CSV columns: image,approved,corrected_label,vehicle_group_id
Every exported crop must have one explicit decision. Splits are grouped by
vehicle_group_id so images from the same vehicle cannot cross partitions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

VALID_CHARS = set("۰۱۲۳۴۵۶۷۸۹") | set("0123456789") | set(
    "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
)


def split_for_group(group_id: str, seed: str) -> str:
    digest = hashlib.sha256((seed + "\0" + group_id).encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    if value < 0.8:
        return "train"
    if value < 0.9:
        return "validation"
    return "test"


def load_manifest(path: Path) -> dict[str, dict]:
    items = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            image = item.get("image")
            if not isinstance(image, str) or not image:
                raise ValueError(f"{path}:{line_no}: missing image path")
            if image in items:
                raise ValueError(f"{path}:{line_no}: duplicate manifest image {image}")
            items[image] = item
    if not items:
        raise ValueError("character review manifest is empty")
    return items


def apply_reviews(manifest: dict[str, dict], review_csv: Path, seed: str) -> tuple[list[dict], dict]:
    decisions = {}
    with review_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "approved", "corrected_label", "vehicle_group_id"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("review CSV requires columns: image,approved,corrected_label,vehicle_group_id")
        for line_no, row in enumerate(reader, 2):
            image = (row.get("image") or "").strip()
            if not image:
                raise ValueError(f"review CSV line {line_no}: empty image")
            if image in decisions:
                raise ValueError(f"review CSV line {line_no}: duplicate decision for {image}")
            if image not in manifest:
                raise ValueError(f"review CSV line {line_no}: image not found in manifest: {image}")
            approved_raw = (row.get("approved") or "").strip().lower()
            if approved_raw not in {"yes", "no", "true", "false", "1", "0"}:
                raise ValueError(f"review CSV line {line_no}: approved must be yes/no")
            approved = approved_raw in {"yes", "true", "1"}
            label = (row.get("corrected_label") or "").strip()
            group = (row.get("vehicle_group_id") or "").strip()
            if approved:
                if len(label) != 1 or label not in VALID_CHARS:
                    raise ValueError(f"review CSV line {line_no}: approved rows need one valid Persian plate character/digit")
                if not group:
                    raise ValueError(f"review CSV line {line_no}: approved rows need vehicle_group_id")
            decisions[image] = {"approved": approved, "label": label, "vehicle_group_id": group}

    missing = sorted(set(manifest) - set(decisions))
    if missing:
        raise ValueError(f"review incomplete: {len(missing)} crop(s) have no decision; first missing: {missing[0]}")

    records = []
    rejected = 0
    for image, item in sorted(manifest.items()):
        decision = decisions[image]
        if not decision["approved"]:
            rejected += 1
            continue
        group = decision["vehicle_group_id"]
        records.append({
            "image": image,
            "label": decision["label"],
            "split": split_for_group(group, seed),
            "vehicle_group_id": group,
            "review_required": False,
            "source_image": item.get("source_image", ""),
        })
    counts = Counter(record["split"] for record in records)
    class_counts = Counter(record["label"] for record in records)
    report = {
        "manifest_crops": len(manifest),
        "reviewed_crops": len(decisions),
        "approved_crops": len(records),
        "rejected_crops": rejected,
        "split_counts": dict(sorted(counts.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "vehicle_group_disjoint": True,
        "training_ready": all(counts[s] > 0 for s in ("train", "validation", "test")),
        "note": "Training readiness only means review coverage and split presence passed; inspect class balance and image quality before training.",
    }
    return records, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="ir-lpr-reviewed-character-v1")
    args = parser.parse_args()
    try:
        manifest = load_manifest(args.manifest)
        records, report = apply_reviews(manifest, args.reviews, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report_path = args.output.with_suffix(args.output.suffix + ".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
