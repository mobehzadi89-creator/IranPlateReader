#!/usr/bin/env python3
"""Download and smoke-test a public Iranian plate ONNX detector/reader candidate.

The candidate is evaluated separately from the project's in-progress character
classifier. No downloaded weights are committed to this repository.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

BASE = "https://huggingface.co/Dibachain/Platrix/resolve/main"
FILES = ("plate_yolo.onnx", "ocr_crnn.onnx", "ocr_crnn.labels.json")


def download(name: str, target: Path) -> str:
    url = f"{BASE}/{name}"
    request = urllib.request.Request(url, headers={"User-Agent": "IranPlateReader-model-validation"})
    with urllib.request.urlopen(request, timeout=180) as response, target.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    minimum_size = 1024 if name.endswith(".onnx") else 16
    if target.stat().st_size < minimum_size:
        raise RuntimeError(f"{name}: downloaded file is unexpectedly small")
    return digest


def concrete_shape(shape: list[object], fallback: tuple[int, ...]) -> tuple[int, ...]:
    result = []
    for index, dim in enumerate(shape):
        if isinstance(dim, int) and dim > 0:
            result.append(dim)
        else:
            result.append(fallback[index] if index < len(fallback) else 1)
    return tuple(result)


def smoke_test(path: Path, expected_rank: int, fallback: tuple[int, ...]) -> dict:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1:
        raise RuntimeError(f"{path.name}: expected one input, found {len(inputs)}")
    input_meta = inputs[0]
    shape = concrete_shape(input_meta.shape, fallback)
    if len(shape) != expected_rank:
        raise RuntimeError(f"{path.name}: unexpected input rank {len(shape)}: {shape}")
    sample = np.zeros(shape, dtype=np.float32)
    result = session.run(None, {input_meta.name: sample})
    output_shapes = []
    for tensor in result:
        array = np.asarray(tensor)
        if array.ndim < 2 or not np.isfinite(array).all():
            raise RuntimeError(f"{path.name}: invalid/non-finite output")
        output_shapes.append(list(array.shape))
    return {
        "file": path.name,
        "input_name": input_meta.name,
        "input_shape": list(shape),
        "outputs": [{"name": meta.name, "shape": list(value.shape)}
                    for meta, value in zip(outputs, result)],
    }


def main() -> None:
    root = Path("external-model-candidate")
    root.mkdir(exist_ok=True)
    hashes = {name: download(name, root / name) for name in FILES}
    labels_raw = json.loads((root / "ocr_crnn.labels.json").read_text(encoding="utf-8"))
    if isinstance(labels_raw, list):
        labels = labels_raw
    elif isinstance(labels_raw, dict) and isinstance(labels_raw.get("class_names"), list):
        labels = labels_raw["class_names"]
    elif isinstance(labels_raw, dict) and isinstance(labels_raw.get("labels"), list):
        labels = labels_raw["labels"]
    elif isinstance(labels_raw, dict) and all(str(key).isdigit() for key in labels_raw):
        labels = [labels_raw[key] for key in sorted(labels_raw, key=lambda item: int(item))]
    else:
        raise RuntimeError("Unrecognized OCR labels JSON format")
    if len(labels) < 20:
        raise RuntimeError(f"Unexpectedly small OCR vocabulary: {len(labels)} labels")

    detector = smoke_test(root / "plate_yolo.onnx", 4, (1, 3, 640, 640))
    reader = smoke_test(root / "ocr_crnn.onnx", 4, (1, 1, 32, 128))
    reader_dims = reader["outputs"][0]["shape"]
    if len(reader_dims) != 3 or reader_dims[-1] != len(labels) + 1:
        raise RuntimeError(
            f"CTC output/vocabulary mismatch: output={reader_dims}, labels={len(labels)}"
        )
    report = {
        "source": "Dibachain/Platrix",
        "model_card_license": "MIT (verify upstream terms before redistribution)",
        "dataset_attribution": "Model card attributes training datasets under CC BY 4.0",
        "sha256": hashes,
        "detector": detector,
        "reader": reader,
        "note": "Smoke test only; does not establish accuracy or Galaxy A31 performance.",
    }
    (root / "validation-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
