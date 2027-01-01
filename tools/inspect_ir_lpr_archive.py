#!/usr/bin/env python3
"""Safely inspect an extracted IR-LPR dataset or ZIP without exposing plate data.

The report contains archive structure and annotation schemas only. It never
prints image names, plate strings, or annotation values.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

MAX_FILES = 500_000
MAX_UNCOMPRESSED_BYTES = 20 * 1024**3
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".xml", ".txt", ".yaml", ".yml"}


def _describe_json_shape(value: Any, depth: int = 0) -> Any:
    """Describe nested JSON field names and types without exposing field values."""
    if depth >= 4:
        return type(value).__name__
    if isinstance(value, dict):
        return {
            str(key): _describe_json_shape(child, depth + 1)
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))[:80]
        }
    if isinstance(value, list):
        return {
            "type": "list",
            "item_shapes": [
                _describe_json_shape(child, depth + 1) for child in value[:3]
            ],
            "item_count_sampled": min(len(value), 3),
        }
    return type(value).__name__


def _schema_for_text(name: str, data: bytes) -> dict[str, Any]:
    suffix = Path(name).suffix.lower()
    result: dict[str, Any] = {"format": suffix.lstrip(".") or "unknown"}
    sample = data[:256_000].decode("utf-8-sig", errors="replace")
    if suffix == ".json":
        try:
            obj = json.loads(sample)
            result["root_type"] = type(obj).__name__
            if isinstance(obj, dict):
                result["keys"] = sorted(str(k) for k in obj.keys())[:80]
                result["value_types"] = {
                    str(k): type(v).__name__ for k, v in list(obj.items())[:80]
                }
                result["nested_shape"] = _describe_json_shape(obj)
            elif isinstance(obj, list) and obj:
                result["first_item_type"] = type(obj[0]).__name__
                if isinstance(obj[0], dict):
                    result["item_keys"] = sorted(str(k) for k in obj[0].keys())[:80]
                result["nested_shape"] = _describe_json_shape(obj[0])
        except (json.JSONDecodeError, UnicodeDecodeError):
            result["parseable"] = False
    elif suffix == ".jsonl":
        first = next((line for line in sample.splitlines() if line.strip()), "")
        try:
            obj = json.loads(first)
            result["record_type"] = type(obj).__name__
            if isinstance(obj, dict):
                result["record_keys"] = sorted(str(k) for k in obj.keys())[:80]
            result["nested_shape"] = _describe_json_shape(obj)
        except json.JSONDecodeError:
            result["parseable"] = False
    elif suffix == ".csv":
        try:
            rows = csv.reader(sample.splitlines())
            result["header"] = next(rows, [])[:80]
            result["column_count"] = len(result["header"])
        except csv.Error:
            result["parseable"] = False
    elif suffix == ".xml":
        try:
            root = ET.fromstring(sample)
            result["root_tag"] = root.tag
            result["child_tags"] = sorted({child.tag for child in list(root)})[:80]
            result["nested_schema"] = {
                child.tag: sorted({grandchild.tag for grandchild in list(child)})[:80]
                for child in list(root) if list(child)
            }
            objects = root.findall(".//object")
            result["object_count"] = len(objects)
            if objects:
                result["object_child_tags"] = sorted({
                    child.tag for obj in objects for child in list(obj)
                })[:80]
                result["object_grandchild_tags"] = sorted({
                    grandchild.tag for obj in objects for child in list(obj)
                    for grandchild in list(child)
                })[:80]
                # Report only label-field lengths and Unicode code points, never values.
                text_stats = {}
                for tag in ("name", "label", "plate", "plate_text", "text"):
                    values = [(node.text or "").strip() for node in root.findall(f".//{tag}")]
                    values = [value for value in values if value]
                    if values:
                        chars = sorted({f"U+{ord(ch):04X}" for value in values for ch in value})
                        text_stats[tag] = {
                            "nonempty_count": len(values),
                            "min_length": min(map(len, values)),
                            "max_length": max(map(len, values)),
                            "unicode_codepoints": chars[:100],
                        }
                result["text_field_stats"] = text_stats
        except ET.ParseError:
            result["parseable"] = False
    elif suffix == ".txt":
        lines = [line for line in sample.splitlines() if line.strip()]
        result["nonempty_sample_lines"] = len(lines[:20])
        result["sample_line_lengths"] = sorted({len(line) for line in lines[:20]})
    return result


def inspect_paths(paths: list[tuple[str, bytes | None]]) -> dict[str, Any]:
    if len(paths) > MAX_FILES:
        raise ValueError(f"Too many files to inspect (limit {MAX_FILES})")
    extensions = Counter(Path(name).suffix.lower() or "[no extension]" for name, _ in paths)
    annotation_files = [
        (name, data) for name, data in paths
        if data is not None and Path(name).suffix.lower() in TEXT_SUFFIXES
    ]
    schemas = []
    aggregate = {
        "xml_files_parsed": 0,
        "xml_files_with_objects": 0,
        "object_count_total": 0,
        "object_name_lengths": Counter(),
        "object_name_codepoints": set(),
        "object_name_counts_by_class": Counter(),
        "bbox_valid_count": 0,
        "bbox_invalid_count": 0,
    }
    for ordinal, (name, data) in enumerate(annotation_files, start=1):
        schema = _schema_for_text(name, data)
        if Path(name).suffix.lower() == ".xml" and data is not None:
            try:
                root = ET.fromstring(data)
                objects = root.findall(".//object")
                aggregate["xml_files_parsed"] += 1
                aggregate["xml_files_with_objects"] += bool(objects)
                aggregate["object_count_total"] += len(objects)
                for obj in objects:
                    label = (obj.findtext("name") or "").strip()
                    if label:
                        aggregate["object_name_lengths"][len(label)] += 1
                        aggregate["object_name_codepoints"].update(f"U+{ord(ch):04X}" for ch in label)
                        aggregate["object_name_counts_by_class"][label] += 1
                    box = obj.find("bndbox")
                    try:
                        coords = [float(box.findtext(k)) for k in ("xmin","ymin","xmax","ymax")]
                        valid = coords[0] < coords[2] and coords[1] < coords[3]
                    except (AttributeError, TypeError, ValueError):
                        valid = False
                    aggregate["bbox_valid_count" if valid else "bbox_invalid_count"] += 1
            except ET.ParseError:
                pass
        if len(schemas) < 30 and data is not None:
            schema["annotation_file_ordinal"] = ordinal
            schemas.append(schema)
    aggregate_report = {
        "xml_files_parsed": aggregate["xml_files_parsed"],
        "xml_files_with_objects": aggregate["xml_files_with_objects"],
        "object_count_total": aggregate["object_count_total"],
        "object_name_lengths": dict(sorted(aggregate["object_name_lengths"].items())),
        "object_name_unicode_codepoints": sorted(aggregate["object_name_codepoints"]),
        "object_class_count": len(aggregate["object_name_counts_by_class"]),
        "object_class_frequencies": dict(sorted(aggregate["object_name_counts_by_class"].items())),
        "bbox_valid_count": aggregate["bbox_valid_count"],
        "bbox_invalid_count": aggregate["bbox_invalid_count"],
    }
    return {
        "file_count": len(paths),
        "annotation_aggregate": aggregate_report,
        "extension_counts": dict(sorted(extensions.items())),
        "annotation_file_count": sum(
            1 for name, _ in paths if Path(name).suffix.lower() in TEXT_SUFFIXES
        ),
        "annotation_schema_samples": schemas,
        "schema_sample_limit": 30,
        "privacy_note": "File names, plate strings, and annotation values are intentionally omitted.",
    }


def inspect_source(source: Path) -> dict[str, Any]:
    if source.is_file() and zipfile.is_zipfile(source):
        items: list[tuple[str, bytes | None]] = []
        total_size = 0
        with zipfile.ZipFile(source) as archive:
            infos = [i for i in archive.infolist() if not i.is_dir()]
            if len(infos) > MAX_FILES:
                raise ValueError(f"Too many files in archive (limit {MAX_FILES})")
            for info in infos:
                total_size += info.file_size
                if total_size > MAX_UNCOMPRESSED_BYTES:
                    raise ValueError("Archive exceeds 20 GiB uncompressed inspection limit")
                data = None
                if Path(info.filename).suffix.lower() in TEXT_SUFFIXES and info.file_size <= 2_000_000:
                    with archive.open(info) as handle:
                        data = handle.read(2_000_001)
                items.append((info.filename, data))
        return inspect_paths(items)
    if source.is_dir():
        items = []
        for root, dirs, files in os.walk(source, followlinks=False):
            dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
            for filename in files:
                path = Path(root) / filename
                if path.is_symlink():
                    continue
                rel = path.relative_to(source).as_posix()
                data = None
                if path.suffix.lower() in TEXT_SUFFIXES and path.stat().st_size <= 2_000_000:
                    data = path.read_bytes()
                items.append((rel, data))
                if len(items) > MAX_FILES:
                    raise ValueError(f"Too many files to inspect (limit {MAX_FILES})")
        return inspect_paths(items)
    raise ValueError("Source must be a ZIP archive or an extracted directory")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="IR-LPR ZIP archive or extracted directory")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    try:
        report = inspect_source(args.source)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
