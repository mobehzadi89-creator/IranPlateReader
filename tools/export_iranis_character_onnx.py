#!/usr/bin/env python3
"""Export the trained Iranis character CNN to ONNX for Android inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

SIZE = (32, 48)


class SmallCNN(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(96, classes)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    labels = checkpoint["class_names"]
    if len(labels) != 28 or tuple(checkpoint["input_size"]) != SIZE:
        raise ValueError("Unexpected classifier metadata; refusing to export")

    model = SmallCNN(len(labels)).eval()
    model.load_state_dict(checkpoint["state_dict"])
    sample = torch.zeros(1, 1, SIZE[1], SIZE[0], dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        sample,
        str(args.output),
        input_names=["character_image"],
        output_names=["class_logits"],
        dynamic_axes={"character_image": {0: "batch"}, "class_logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnx
    import onnxruntime as ort
    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1234)
    test_input = rng.random((3, 1, SIZE[1], SIZE[0]), dtype=np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(test_input)).numpy()
    actual = session.run(["class_logits"], {"character_image": test_input})[0]
    max_error = float(np.max(np.abs(expected - actual)))
    if not np.allclose(expected, actual, rtol=1e-4, atol=1e-5):
        raise RuntimeError(f"ONNX parity check failed (max_abs_error={max_error})")

    metadata = {
        "task": "single_character_classification",
        "format": "ONNX",
        "opset": 17,
        "input_name": "character_image",
        "input_shape": [1, 1, SIZE[1], SIZE[0]],
        "input_layout": "NCHW",
        "input_dtype": "float32",
        "grayscale": True,
        "resize_width": SIZE[0],
        "resize_height": SIZE[1],
        "output_name": "class_logits",
        "class_names": labels,
        "class_to_label": checkpoint["class_to_label"],
        "max_abs_error_vs_pytorch": max_error,
        "note": "Character crop classifier only. It does not detect plates or segment characters.",
    }
    args.output.with_suffix(".labels.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"onnx": str(args.output), "classes": len(labels), "max_abs_error": max_error}))


if __name__ == "__main__":
    main()
