#!/usr/bin/env python3
"""Convert the official IR-LPR Pascal-VOC full-car archive to one-class YOLO data.

Only objects explicitly labelled as the complete plate region are exported.
Character boxes are deliberately ignored. Raw images stay outside Git.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import zipfile
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET
from PIL import Image

PLATE_LABELS = {"کل ناحیه پلاک"}
SPLITS = {"train", "validation", "test"}


def _safe_member(name: str) -> str:
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe archive path")
    return path.as_posix()


def _build_image_index(zf: zipfile.ZipFile) -> dict[str, dict[str, list[str]]]:
    """Index archive image paths once; rebuilding this for every XML is prohibitively slow."""
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    index: dict[str, dict[str, list[str]]] = {
        "exact": {}, "casefold": {}, "basename": {}, "stem": {},
    }
    for info in zf.infolist():
        if info.is_dir():
            continue
        member = info.filename
        suffix = PurePosixPath(member).suffix.casefold()
        if suffix not in image_suffixes:
            continue
        index["exact"].setdefault(member, []).append(member)
        index["casefold"].setdefault(member.casefold(), []).append(member)
        index["basename"].setdefault(PurePosixPath(member).name.casefold(), []).append(member)
        index["stem"].setdefault(PurePosixPath(member).stem.casefold(), []).append(member)
    return index


def _unique_match(matches: list[str], ambiguity: str) -> str | None:
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(ambiguity)
    return None


def _find_image(
    zf: zipfile.ZipFile, xml_member: str, filename: str,
    image_index: dict[str, dict[str, list[str]]] | None = None,
) -> str:
    filename = _safe_member(filename)
    index = image_index if image_index is not None else _build_image_index(zf)
    same_dir = str(PurePosixPath(xml_member).parent / filename)
    exact = _unique_match(index["exact"].get(same_dir, []), "image path is ambiguous")
    if exact:
        return exact
    same_dir_match = _unique_match(
        index["casefold"].get(same_dir.casefold(), []),
        "image path is ambiguous by case-insensitive match",
    )
    if same_dir_match:
        return same_dir_match

    wanted_name = PurePosixPath(filename).name.casefold()
    basename_match = _unique_match(
        index["basename"].get(wanted_name, []), "image basename is ambiguous in archive"
    )
    if basename_match:
        return basename_match

    # Some VOC exports store a path or extension in <filename> that differs
    # from the actual archive member. Fall back to the annotation's basename
    # without extension, but accept only a unique image file.
    wanted_stem = PurePosixPath(filename).stem.casefold()
    stem_matches = index["stem"].get(wanted_stem, [])
    if not stem_matches:
        stem_matches = index["stem"].get(PurePosixPath(xml_member).stem.casefold(), [])
    stem_match = _unique_match(stem_matches, "image stem is ambiguous in archive")
    if stem_match:
        return stem_match
    raise ValueError("image referenced by XML is missing from archive")


def _plate_boxes(root: ET.Element, image_data: bytes) -> tuple[int, int, list[tuple[float, float, float, float]]]:
    # The official XML files omit <size>; obtain authoritative dimensions from the image.
    try:
        with Image.open(io.BytesIO(image_data)) as image:
            width, height = image.size
    except Exception as exc:
        raise ValueError("cannot read image dimensions") from exc
    if width <= 0 or height <= 0:
        raise ValueError("invalid image dimensions")
    boxes = []
    for obj in root.findall("object"):
        if (obj.findtext("name") or "").strip() not in PLATE_LABELS:
            continue
        box = obj.find("bndbox")
        if box is None:
            raise ValueError("plate object missing bndbox")
        try:
            x1, y1, x2, y2 = [float(box.findtext(k, "nan")) for k in ("xmin", "ymin", "xmax", "ymax")]
        except ValueError as exc:
            raise ValueError("invalid plate coordinates") from exc
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError("non-finite plate coordinates")
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("plate box outside image bounds")
        boxes.append(((x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
                      (x2 - x1) / width, (y2 - y1) / height))
    return width, height, boxes


def convert_archive(archive_path: Path, output: Path, split: str) -> dict:
    if split not in SPLITS:
        raise ValueError("split must be train, validation, or test")
    output_images = output / "images" / split
    output_labels = output / "labels" / split
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    xml_count = image_count = plate_count = skipped = 0
    used_names = set()
    with zipfile.ZipFile(archive_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        xmls = [i for i in infos if PurePosixPath(i.filename).suffix.lower() == ".xml"]
        if not xmls:
            raise ValueError("archive contains no XML annotations")
        image_index = _build_image_index(zf)
        for info in xmls:
            xml_count += 1
            try:
                root = ET.fromstring(zf.read(info))
                filename = root.findtext("filename")
                if not filename:
                    raise ValueError("missing filename")
                image_member = _find_image(zf, info.filename, filename, image_index)
                image_data = zf.read(image_member)
                _, _, boxes = _plate_boxes(root, image_data)
                if not boxes:
                    skipped += 1
                    continue
                source_suffix = PurePosixPath(image_member).suffix.lower()
                if source_suffix not in {".jpg", ".jpeg", ".png"}:
                    raise ValueError("unsupported image extension")
                digest = hashlib.sha256(info.filename.encode("utf-8")).hexdigest()[:12]
                stem = f"ir_lpr_{digest}"
                if stem in used_names:
                    raise ValueError("duplicate annotation identity")
                used_names.add(stem)
                image_target = output_images / f"{stem}{source_suffix}"
                label_target = output_labels / f"{stem}.txt"
                if image_target.exists() or label_target.exists():
                    raise ValueError("output file already exists; use an empty output directory")
                image_target.write_bytes(image_data)
                label_target.write_text(
                    "".join("0 " + " ".join(f"{v:.8f}" for v in box) + "\n" for box in boxes),
                    encoding="utf-8",
                )
                image_count += 1
                plate_count += len(boxes)
            except Exception as exc:
                raise ValueError(f"annotation entry {xml_count} could not be converted: {exc}") from exc
    return {"split": split, "xml_files": xml_count, "images_exported": image_count,
            "plate_boxes_exported": plate_count, "xml_without_plate_box": skipped}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error("archive not found")
    try:
        report = convert_archive(args.archive, args.output, args.split)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    (args.output / f"ir_lpr_{args.split}_conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
