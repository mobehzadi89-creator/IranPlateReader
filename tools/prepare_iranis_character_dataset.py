#!/usr/bin/env python3
"""Safely extract the official Iranis character archive into mapped class folders."""
from __future__ import annotations
import argparse, hashlib, json, zipfile, io
from pathlib import Path, PurePosixPath
from PIL import Image
try:
    from tools.iranis_character_classes import IRANIS_CLASS_TO_LABEL, validate_iranis_class_dirs
except ModuleNotFoundError:  # direct execution: python tools/prepare_iranis_character_dataset.py
    from iranis_character_classes import IRANIS_CLASS_TO_LABEL, validate_iranis_class_dirs

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def prepare(archive_path: Path, output: Path):
    with zipfile.ZipFile(archive_path) as zf:
        bad = zf.testzip()
        if bad:
            raise ValueError(f"Corrupt ZIP member: {bad}")
        files = [i for i in zf.infolist() if not i.is_dir()]
        by_class = {}
        for info in files:
            parts = PurePosixPath(info.filename).parts
            if len(parts) < 2 or PurePosixPath(info.filename).suffix.lower() not in IMAGE_EXTS:
                continue
            class_name = parts[-2]
            if class_name in IRANIS_CLASS_TO_LABEL:
                by_class.setdefault(class_name, []).append(info)
        validate_iranis_class_dirs(by_class)
        output.mkdir(parents=True, exist_ok=True)
        summary = {}
        for class_name, members in sorted(by_class.items()):
            target_dir = output / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for info in members:
                # Stable opaque filenames avoid carrying source filenames into downstream artifacts.
                digest = hashlib.sha256(info.filename.encode("utf-8")).hexdigest()[:20]
                target = target_dir / f"{digest}.jpg"
                if target.exists():
                    raise ValueError(f"Filename collision in class {class_name}")
                raw = zf.read(info)
                try:
                    with Image.open(io.BytesIO(raw)) as source:
                        source.load()
                        normalized = source.convert("RGB")
                except Exception as exc:
                    raise ValueError(
                        f"Invalid image in class {class_name}: {info.filename}: {exc}"
                    ) from exc
                normalized.save(target, format="JPEG", quality=95, optimize=True)
            summary[class_name] = {"label": IRANIS_CLASS_TO_LABEL[class_name], "images": len(members)}
        (output / "labels.json").write_text(
            json.dumps({"class_to_label": IRANIS_CLASS_TO_LABEL, "classes": summary},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = prepare(args.archive, args.output)
    print(json.dumps({"classes": len(summary), "images": sum(v["images"] for v in summary.values())},
                     ensure_ascii=False))
if __name__ == "__main__":
    main()
