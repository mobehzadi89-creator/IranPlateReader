#!/usr/bin/env python3
"""Audit image quality and exact duplicates without reading plate text."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat


def audit_images(root: Path, manifest_path: Path) -> dict:
    seen_hashes: dict[str, str] = {}
    rows = []
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        rel = item.get("image") if isinstance(item, dict) else None
        if not isinstance(rel, str) or not rel:
            raise ValueError(f"manifest line {line_no}: missing image path")
        path = (root / rel).resolve()
        if root.resolve() not in path.parents:
            raise ValueError(f"manifest line {line_no}: image path escapes dataset root")
        if not path.is_file():
            rows.append({"image": rel, "status": "missing"})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        duplicate_of = seen_hashes.get(digest)
        seen_hashes.setdefault(digest, rel)
        try:
            with Image.open(path) as source:
                image = source.convert("L")
                width, height = image.size
                stat = ImageStat.Stat(image)
                brightness = float(stat.mean[0])
                contrast = float(stat.stddev[0])
                lap = image.filter(ImageFilter.Kernel(
                    (3, 3), [-1, -1, -1, -1, 8, -1, -1, -1, -1], scale=1
                ))
                blur_score = float(ImageStat.Stat(lap).var[0])
        except Exception as exc:
            rows.append({"image": rel, "status": "unreadable", "error": type(exc).__name__})
            continue
        flags = []
        # Plate crops are intentionally wide and short; do not use min(width, height).
        if width < 80 or height < 20 or width * height < 2000:
            flags.append("very_small")
        if brightness < 35:
            flags.append("too_dark")
        if brightness > 225:
            flags.append("too_bright")
        if contrast < 18:
            flags.append("low_contrast")
        if blur_score < 90:
            flags.append("possibly_blurry")
        if duplicate_of and duplicate_of != rel:
            flags.append("exact_duplicate")
        rows.append({
            "image": rel, "status": "ok", "width": width, "height": height,
            "brightness": round(brightness, 2), "contrast": round(contrast, 2),
            "blur_score": round(blur_score, 2), "flags": flags,
            "duplicate_of": duplicate_of if duplicate_of != rel else None,
        })
    valid = [r for r in rows if r["status"] == "ok"]
    flag_counts = {}
    for row in valid:
        for flag in row["flags"]:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
    return {
        "image_count": len(rows), "readable_count": len(valid),
        "missing_count": sum(r["status"] == "missing" for r in rows),
        "unreadable_count": sum(r["status"] == "unreadable" for r in rows),
        "flag_counts": dict(sorted(flag_counts.items())),
        "thresholds_are_heuristics": True,
        "note": "Flags prioritize manual review; they do not automatically reject images or verify plate labels.",
        "images": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_images(args.image_root, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "images"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
