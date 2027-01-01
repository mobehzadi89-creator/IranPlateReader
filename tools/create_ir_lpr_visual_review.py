#!/usr/bin/env python3
"""Create a small visual QA sheet showing IR-LPR character boxes and source labels."""
from __future__ import annotations
import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def image_for(xml_path: Path) -> Path:
    root = ET.parse(xml_path).getroot()
    name = (root.findtext("filename") or "").strip()
    candidate = xml_path.parent / name if name else xml_path.with_suffix(".jpg")
    if candidate.is_file():
        return candidate
    candidate = xml_path.with_suffix(".jpg")
    if candidate.is_file():
        return candidate
    raise ValueError("image missing")

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=626)
    parser.add_argument("--per-group", type=int, default=6)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    rare_labels = {"ث", "ز", "ش", "پ"}
    groups = {"8 objects": [], "7 objects": [], "other counts": [], "special labels": []}
    rare_groups = {label: [] for label in sorted(rare_labels)}
    for path in sorted(args.dataset_root.rglob("*.xml")):
        try:
            root = ET.parse(path).getroot()
            objects = root.findall(".//object")
            labels = [(obj.findtext("name") or "").strip() for obj in objects]
            for label in rare_labels.intersection(labels):
                rare_groups[label].append(path)
            if any(len(label) > 1 for label in labels):
                groups["special labels"].append(path)
            elif len(objects) == 8:
                groups["8 objects"].append(path)
            elif len(objects) == 7:
                groups["7 objects"].append(path)
            else:
                groups["other counts"].append(path)
        except Exception:
            continue
    groups.update({f"rare character {label}": paths for label, paths in rare_groups.items()})
    selected = []
    for name, paths in groups.items():
        rng.shuffle(paths)
        selected.extend((name, path) for path in paths[:args.per_group])
    cell_w, cell_h, cols = 440, 210, 3
    rows = (len(selected) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, max(1, rows) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
        small_font = ImageFont.truetype("DejaVuSans.ttf", 11)
    except OSError:
        font = small_font = ImageFont.load_default()
    for idx, (group, xml_path) in enumerate(selected):
        x0, y0 = (idx % cols) * cell_w, (idx // cols) * cell_h
        draw.text((x0 + 8, y0 + 5), f"{group} | sample {idx + 1}", fill="black", font=font)
        try:
            root = ET.parse(xml_path).getroot()
            with Image.open(image_for(xml_path)) as source:
                image = source.convert("RGB")
            boxes = []
            for obj in root.findall(".//object"):
                box = obj.find("bndbox")
                if box is None:
                    continue
                x1, y1, x2, y2 = [int(float(box.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")]
                label = (obj.findtext("name") or "").strip()
                boxes.append(((x1 + x2) / 2, x1, y1, x2, y2, label))
            boxes.sort(key=lambda item: item[0])
            if boxes:
                left = max(0, min(b[1] for b in boxes) - 8)
                top = max(0, min(b[2] for b in boxes) - 8)
                right = min(image.width, max(b[3] for b in boxes) + 8)
                bottom = min(image.height, max(b[4] for b in boxes) + 8)
                image = image.crop((left, top, right, bottom))
                qa = ImageDraw.Draw(image)
                for n, (_, bx1, by1, bx2, by2, label) in enumerate(boxes, 1):
                    qa.rectangle((bx1-left, by1-top, bx2-left, by2-top), outline="red", width=2)
                    qa.text((bx1-left, max(0, by1-top-13)), f"{n}:{label}", fill="yellow",
                            stroke_width=1, stroke_fill="black", font=small_font)
            image.thumbnail((cell_w - 16, cell_h - 40))
            sheet.paste(image, (x0 + 8, y0 + 30))
        except Exception as exc:
            draw.text((x0 + 8, y0 + 30), f"Could not render sample: {type(exc).__name__}", fill="red", font=font)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=90)
    print(f"Rendered {len(selected)} visual QA samples across {len(groups)} groups with source labels.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
