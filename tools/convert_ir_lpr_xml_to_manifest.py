#!/usr/bin/env python3
"""Convert IR-LPR XML character boxes into a review-required plate manifest.

The converter never changes image pixels. It joins XML annotations to images,
orders character boxes by horizontal center, and emits normalized union boxes.
Generated transcriptions are candidates and MUST be visually reviewed before
training. Raw images and generated manifests should remain private.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

# Explicit dataset-specific aliases observed in the complete IR-LPR annotation
# inventory. Keep these narrow; unknown labels are rejected, not guessed.
ALIASES = {
    "الف": "ا",
    "ه\u200d": "ه",
}
VALID_CHARS = set("۰۱۲۳۴۵۶۷۸۹") | set("0123456789") | set(
    "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
)
SPLITS = ("train", "validation", "test")


def normalize_label(value: str) -> str:
    value = unicodedata.normalize("NFC", value.strip())
    value = ALIASES.get(value, value.replace("\u200d", ""))
    if len(value) != 1 or value not in VALID_CHARS:
        raise ValueError("unsupported or multi-character annotation label")
    return value


def choose_split(plate_text: str, seed: str) -> str:
    """Keep repeated identical plate strings in one deterministic split."""
    digest = hashlib.sha256((seed + "\0" + plate_text).encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    if value < 0.8:
        return "train"
    if value < 0.9:
        return "validation"
    return "test"


def image_member(xml_path: Path, root: ET.Element) -> Path:
    filename = (root.findtext("filename") or "").strip()
    if filename:
        candidate = PurePosixPath(filename)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("unsafe filename in XML")
        # IR-LPR XML filename is normally the image basename.
        direct = xml_path.parent / Path(*candidate.parts)
        if direct.is_file():
            return direct
    fallback = xml_path.with_suffix(".jpg")
    if fallback.is_file():
        return fallback
    raise ValueError("matching image not found")


def parse_annotation(xml_path: Path) -> tuple[Path, list[tuple[float, float, float, float, str]]]:
    root = ET.parse(xml_path).getroot()
    image_path = image_member(xml_path, root)
    chars = []
    for obj in root.findall(".//object"):
        label = normalize_label(obj.findtext("name") or "")
        box = obj.find("bndbox")
        if box is None:
            raise ValueError("missing bndbox")
        x1, y1, x2, y2 = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if not (x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1):
            raise ValueError("invalid character box")
        chars.append(((x1 + x2) / 2, x1, y1, x2, y2, label))
    if len(chars) not in (7, 8):
        raise ValueError("expected 7 or 8 annotated plate characters")
    chars.sort(key=lambda item: item[0])
    return image_path, [(x1, y1, x2, y2, label) for _, x1, y1, x2, y2, label in chars]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="ir-lpr-v1")
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    if not root.is_dir():
        parser.error("dataset_root must be an extracted directory")

    records = []
    rejected = Counter()
    class_counts = Counter()
    split_class_counts = defaultdict(Counter)
    split_counts = Counter()
    annotation_status_counts = Counter()
    seen = set()
    xml_files = sorted(root.rglob("*.xml"))
    for xml_path in xml_files:
        try:
            image_path, chars = parse_annotation(xml_path)
            with Image.open(image_path) as image:
                width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("invalid image dimensions")
            x1 = max(0.0, min(c[0] for c in chars))
            y1 = max(0.0, min(c[1] for c in chars))
            x2 = min(float(width), max(c[2] for c in chars))
            y2 = min(float(height), max(c[3] for c in chars))
            if x2 <= x1 or y2 <= y1 or x2 > width or y2 > height:
                raise ValueError("union box outside image bounds")
            label = "".join(c[4] for c in chars)
            relative = image_path.relative_to(root).as_posix()
            if relative in seen:
                raise ValueError("duplicate image annotation")
            seen.add(relative)
            split = choose_split(label, args.seed)
            annotation_status = "complete" if len(chars) == 8 else "partial_review"
            annotation_status_counts[annotation_status] += 1
            records.append({
                "image": relative,
                "split": split,
                "plate_type": "other_iranian",
                "annotation_status": annotation_status,
                "annotated_character_count": len(chars),
                "bbox": [x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height],
                "plate_text": label,
                "review_required": True,
            })
            class_counts.update(label)
            split_class_counts[split].update(label)
            split_counts[split] += 1
        except Exception as exc:
            rejected[str(exc)] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "xml_files_found": len(xml_files),
        "candidate_records": len(records),
        "rejected_xml_files": sum(rejected.values()),
        "rejection_reasons": dict(sorted(rejected.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "annotation_status_counts": dict(sorted(annotation_status_counts.items())),
        "character_class_count": len(class_counts),
        "character_frequencies": dict(sorted(class_counts.items())),
        "character_frequencies_by_split": {
            split: dict(sorted(split_class_counts[split].items()))
            for split in ("train", "validation", "test")
        },
        "rare_character_threshold": 20,
        "rare_characters": dict(sorted(
            (char, count) for char, count in class_counts.items() if count < 20
        )),
        "singleton_characters": sorted(
            char for char, count in class_counts.items() if count == 1
        ),
        "training_readiness": {
            "candidate_review_complete": False,
            "vehicle_disjoint_split_verified": False,
            "rare_character_coverage_sufficient": not any(
                count < 20 for count in class_counts.values()
            ),
            "ready_for_training": False,
        },
        "review_required": True,
        "split_note": "Repeated identical transcriptions are kept in one split; vehicle identity leakage cannot be ruled out without vehicle IDs. Seven-character records are partial_review and must not be treated as complete plates. Special multi-word symbols are rejected pending visual verification.",
    }
    report_path = args.output.with_suffix(args.output.suffix + ".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
