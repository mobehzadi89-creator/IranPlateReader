#!/usr/bin/env python3
"""Export human-reviewed Iranian plate boxes to a YOLO detection dataset.

This prepares detector data; it does not train a detector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

PLATE_TYPES = (
    "private", "taxi", "public", "diplomatic", "military",
    "motorcycle", "other_iranian",
)
SPLITS = {"train", "validation", "test"}


def yolo_box(bbox: list[float]) -> tuple[float, float, float, float]:
    if (not isinstance(bbox, list) or len(bbox) != 4
            or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                   or not math.isfinite(v) for v in bbox)):
        raise ValueError("bbox must contain four finite numbers")
    x, y, width, height = bbox
    if (width <= 0 or height <= 0 or x < 0 or y < 0
            or x + width > 1 or y + height > 1):
        raise ValueError("bbox must be positive and within normalized image bounds")
    return (x + width / 2, y + height / 2, width, height)


def safe_name(relative: str) -> str:
    stem = Path(relative).stem
    digest = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:12]
    return f"{stem}_{digest}"


def export_manifest(manifest: Path, dataset_root: Path, output: Path) -> int:
    class_ids = {name: index for index, name in enumerate(PLATE_TYPES)}
    count = 0
    errors = []
    seen_images = set()
    group_splits = {}
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for line_number, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError("expected JSON object")
            if item.get("review_required") is not False or item.get("review_status") != "approved":
                raise ValueError("record is not human-approved")
            group = item.get("vehicle_group_id")
            if not isinstance(group, str) or not group.strip():
                raise ValueError("missing vehicle_group_id")
            relative = item.get("image")
            split = item.get("split")
            plate_type = item.get("plate_type")
            if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError("unsafe or missing relative image path")
            if relative in seen_images:
                raise ValueError("duplicate image record")
            seen_images.add(relative)
            if split not in SPLITS:
                raise ValueError("invalid split")
            previous_split = group_splits.setdefault(group, split)
            if previous_split != split:
                raise ValueError("vehicle_group_id appears in multiple splits")
            if plate_type not in class_ids:
                raise ValueError("unsupported Iranian plate_type")
            source = (dataset_root / relative).resolve()
            if dataset_root.resolve() not in source.parents or not source.is_file():
                raise ValueError("image missing or outside dataset root")
            cx, cy, width, height = yolo_box(item.get("bbox"))
            records.append((relative, split, plate_type, source, cx, cy, width, height))
        except Exception as exc:
            errors.append(f"line {line_number}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))

    for relative, split, plate_type, source, cx, cy, width, height in records:
        name = safe_name(relative)
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, image_dir / f"{name}{source.suffix.lower()}")
        (label_dir / f"{name}.txt").write_text(
            f"{class_ids[plate_type]} {cx:.8f} {cy:.8f} {width:.8f} {height:.8f}\n",
            encoding="utf-8",
        )
        count += 1
    yaml = [
        f"path: {output.resolve()}",
        "train: images/train",
        "val: images/validation",
        "test: images/test",
        "names:",
        *[f"  {index}: {name}" for index, name in enumerate(PLATE_TYPES)],
        "",
    ]
    (output / "data.yaml").write_text("\n".join(yaml), encoding="utf-8")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}")
    root = (args.dataset_root or args.manifest.parent).resolve()
    try:
        count = export_manifest(args.manifest, root, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Exported {count} Iranian plate detection image(s) to {args.output}")
    print("This is detector-data preparation only; no detector was trained.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
