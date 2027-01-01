#!/usr/bin/env python3
"""Crop labeled Iranian plates from a JSONL manifest for character-model training.

Manifest format is documented in README.md. Output is a directory containing
one cropped plate image and one UTF-8 label file per source image.
Requires: Pillow (pip install Pillow)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image


def safe_stem(relative_path: str) -> str:
    stem = Path(relative_path).stem
    digest = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:10]
    return f"{stem}_{digest}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--padding", type=float, default=0.04,
                        help="Fractional padding around the annotated box (default: 0.04)")
    parser.add_argument("--include-partial-review", action="store_true",
                        help="Also export seven-character partial_review records; keep them out of full-plate training.")
    parser.add_argument("--allow-unreviewed-candidates", action="store_true",
                        help="Allow experimental export of records marked review_required; never use these as verified training labels.")
    args = parser.parse_args()

    if not 0 <= args.padding <= 0.5:
        parser.error("--padding must be between 0 and 0.5")
    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}")

    root = (args.dataset_root or args.manifest.parent).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    exported = 0
    skipped_partial = 0
    errors: list[str] = []

    with args.manifest.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
                image_rel = item["image"]
                x, y, width, height = item["bbox"]
                label = item["plate_text"]
                split = item["split"]
                if item.get("review_required") is True and not args.allow_unreviewed_candidates:
                    raise ValueError("record requires manual visual review before export")
                annotation_status = item.get("annotation_status")
                if annotation_status == "partial_review" and not args.include_partial_review:
                    skipped_partial += 1
                    continue
                if annotation_status is not None and annotation_status not in {"complete", "partial_review"}:
                    raise ValueError("invalid annotation_status")
                if annotation_status == "complete" and len(label) != 8:
                    raise ValueError("complete plate label must contain exactly 8 characters")
                if annotation_status == "partial_review" and len(label) != 7:
                    raise ValueError("partial_review label must contain exactly 7 characters")
                if not isinstance(image_rel, str) or Path(image_rel).is_absolute() or ".." in Path(image_rel).parts:
                    raise ValueError("unsafe image path")
                if not isinstance(label, str) or not label.strip():
                    raise ValueError("empty plate_text label")
                if split not in {"train", "validation", "test"}:
                    raise ValueError("invalid split")
                image_path = (root / image_rel).resolve()
                if root not in image_path.parents or not image_path.is_file():
                    raise ValueError("image missing or outside dataset root")
                if any(not isinstance(v, (int, float)) for v in (x, y, width, height)):
                    raise ValueError("bbox values must be numeric")
                if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > 1 or y + height > 1:
                    raise ValueError("bbox outside normalized image bounds")

                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                    image_width, image_height = image.size
                    pad_x = width * args.padding
                    pad_y = height * args.padding
                    left = max(0, int((x - pad_x) * image_width))
                    top = max(0, int((y - pad_y) * image_height))
                    right = min(image_width, int((x + width + pad_x) * image_width))
                    bottom = min(image_height, int((y + height + pad_y) * image_height))
                    if right <= left or bottom <= top:
                        raise ValueError("empty crop")
                    crop = image.crop((left, top, right, bottom))

                destination = args.output / split
                destination.mkdir(parents=True, exist_ok=True)
                name = safe_stem(image_rel)
                crop.save(destination / f"{name}.jpg", quality=95)
                (destination / f"{name}.txt").write_text(label.strip() + "\n", encoding="utf-8")
                exported += 1
            except Exception as exc:
                errors.append(f"line {line_number}: {exc}")

    if errors:
        print("\n".join(errors))
        print(f"Exported {exported} crop(s), with {len(errors)} error(s).")
        return 1
    print(f"Exported {exported} Iranian plate crop(s) into {args.output}.")
    print(f"Skipped {skipped_partial} partial_review record(s).")
    if args.allow_unreviewed_candidates:
        print("WARNING: unreviewed candidate annotations were explicitly allowed; do not treat them as verified labels.")
    print("Review every crop and transcription before using them for model training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
