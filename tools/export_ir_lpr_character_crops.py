#!/usr/bin/env python3
"""Export individual character crops from IR-LPR XML annotations for visual review.

Every crop is marked review_required. This tool does not declare annotations
verified and its output must not be used for training until manually reviewed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from tools.convert_ir_lpr_xml_to_manifest import parse_annotation


def safe_name(relative_path: str, index: int) -> str:
    digest = hashlib.sha256(f"{relative_path}:{index}".encode("utf-8")).hexdigest()[:16]
    return f"{Path(relative_path).stem}_{index:02d}_{digest}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--padding", type=float, default=0.12)
    parser.add_argument("--seed", default="ir-lpr-character-review-v1")
    args = parser.parse_args()
    if not 0 <= args.padding <= 0.5:
        parser.error("--padding must be between 0 and 0.5")
    root = args.dataset_root.resolve()
    if not root.is_dir():
        parser.error("dataset_root must be an extracted directory")

    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    errors = []
    for xml_path in sorted(root.rglob("*.xml")):
        try:
            image_path, chars = parse_annotation(xml_path)
            relative = image_path.relative_to(root).as_posix()
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                width, height = image.size
                for index, (x1, y1, x2, y2, label) in enumerate(chars):
                    pad_x = (x2 - x1) * args.padding
                    pad_y = (y2 - y1) * args.padding
                    left = max(0, int(x1 - pad_x))
                    top = max(0, int(y1 - pad_y))
                    right = min(width, int(x2 + pad_x + 0.999))
                    bottom = min(height, int(y2 + pad_y + 0.999))
                    if right <= left or bottom <= top:
                        raise ValueError(f"empty character crop at index {index}")
                    crop = image.crop((left, top, right, bottom))
                    # Review-only crops stay unassigned until a vehicle-disjoint split is verified.
                    split = "unassigned"
                    name = safe_name(relative, index)
                    folder = args.output / "review"
                    folder.mkdir(parents=True, exist_ok=True)
                    crop.save(folder / f"{name}.jpg", quality=95)
                    records.append({
                        "image": f"{split}/{name}.jpg",
                        "source_image": relative,
                        "character_index": index,
                        "label": label,
                        "split": split,
                        "review_required": True,
                    })
        except Exception as exc:
            errors.append(f"{xml_path.relative_to(root)}: {exc}")

    manifest = args.output / "character-review-manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "source_xml_files": len(list(root.rglob("*.xml"))),
        "exported_character_crops": len(records),
        "errors": errors,
        "review_required": True,
        "training_ready": False,
        "note": "Every crop and label requires manual visual review. Crops are deliberately unassigned: vehicle-disjoint grouping is not available in these XML annotations, so they must not be used as train/validation/test data yet.",
    }
    (args.output / "character-review-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if errors or not records else 0


if __name__ == "__main__":
    raise SystemExit(main())
