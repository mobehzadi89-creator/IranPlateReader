"""Conservative photometric augmentation for Iranian plate OCR crops.

Only appearance changes are applied: geometry and character ordering stay fixed.
"""
from __future__ import annotations

from io import BytesIO
import random

from PIL import Image, ImageEnhance, ImageFilter


def augment_plate_crop(image: Image.Image, rng=None) -> Image.Image:
    """Return an augmented RGB copy using reproducible randomness when supplied."""
    rng = rng or random
    result = image.convert("RGB").copy()

    if rng.random() < 0.85:
        result = ImageEnhance.Brightness(result).enhance(rng.uniform(0.78, 1.22))
    if rng.random() < 0.85:
        result = ImageEnhance.Contrast(result).enhance(rng.uniform(0.80, 1.25))
    if rng.random() < 0.35:
        result = ImageEnhance.Color(result).enhance(rng.uniform(0.0, 0.25))

    # Mild defocus/motion softness; avoid geometric warps that can alter labels.
    if rng.random() < 0.30:
        result = result.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.9)))

    # Simulate recompression commonly seen in phone video frames.
    if rng.random() < 0.25:
        buffer = BytesIO()
        result.save(buffer, format="JPEG", quality=rng.randint(48, 88))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            result = compressed.convert("RGB").copy()

    return result
