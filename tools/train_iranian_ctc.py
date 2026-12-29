#!/usr/bin/env python3
"""Train a small CNN-BiLSTM-CTC recognizer from reviewed Iranian plate crops.

Expected layout: crops/{train,validation,test}/*.jpg with matching *.txt labels.
Requires: torch, Pillow. This trains OCR on plate crops; it does not detect plates
inside full camera frames and is not an Android/TFLite exporter.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image

from tools.ctc_training_utils import validate_ctc_alignment, validate_ctc_vocabulary
from tools.ctc_image_augmentation import augment_plate_crop

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover - depends on optional training environment
    raise SystemExit("Install training dependencies first: pip install torch Pillow") from exc


HEIGHT = 48
MAX_WIDTH = 256


def normalize_text(value: str) -> str:
    aliases = str.maketrans({
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
        "ك": "ک", "ي": "ی", "ى": "ی",
    })
    return "".join(value.translate(aliases).split())


class PlateCropDataset(Dataset):
    def __init__(self, directory: Path, label_to_index: dict[str, int], augment: bool = False):
        self.items = []
        self.label_to_index = label_to_index
        self.augment = augment
        for image_path in sorted(directory.glob("*.jpg")):
            label_path = image_path.with_suffix(".txt")
            if not label_path.is_file():
                raise ValueError(f"Missing label file: {label_path}")
            label = normalize_text(label_path.read_text(encoding="utf-8"))
            if not label:
                raise ValueError(f"Empty label: {label_path}")
            unknown = sorted(set(label) - set(label_to_index))
            if unknown:
                raise ValueError(f"Unknown character(s) in {label_path}: {''.join(unknown)}")
            self.items.append((image_path, label))
        if not self.items:
            raise ValueError(f"No JPG crops found in {directory}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
            if self.augment:
                image = augment_plate_crop(image)
            scale = HEIGHT / image.height
            width = max(8, min(MAX_WIDTH, int(round(image.width * scale))))
            image = image.resize((width, HEIGHT), Image.Resampling.BILINEAR)
            validate_ctc_alignment(label, width)
            pixels = torch.from_numpy(__import__("numpy").array(image)).permute(2, 0, 1)
            pixels = pixels.float().div_(255.0)
        target = torch.tensor([self.label_to_index[ch] for ch in label], dtype=torch.long)
        return pixels, target, label


def collate_batch(batch):
    images, targets, labels = zip(*batch)
    max_width = max(image.shape[-1] for image in images)
    max_width = int(math.ceil(max_width / 4) * 4)
    padded = torch.zeros((len(images), 3, HEIGHT, max_width), dtype=torch.float32)
    widths = []
    for index, image in enumerate(images):
        padded[index, :, :, :image.shape[-1]] = image
        widths.append(image.shape[-1])
    target_lengths = torch.tensor([target.numel() for target in targets], dtype=torch.long)
    flat_targets = torch.cat(targets)
    input_lengths = torch.tensor([(width + 3) // 4 for width in widths], dtype=torch.long)
    return padded, flat_targets, input_lengths, target_lengths, labels


class IranianPlateCtcNet(nn.Module):
    def __init__(self, class_count: int, hidden_size: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=(2, 1), padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.sequence = nn.LSTM(128, hidden_size, num_layers=2, bidirectional=True,
                                batch_first=True, dropout=0.1)
        self.classifier = nn.Linear(hidden_size * 2, class_count)

    def forward(self, images):
        features = self.features(images)
        features = F.adaptive_avg_pool2d(features, (1, features.shape[-1])).squeeze(2)
        sequence, _ = self.sequence(features.transpose(1, 2))
        return self.classifier(sequence).log_softmax(dim=-1)


def greedy_decode(log_probs, lengths, labels):
    results = []
    for row, length in zip(log_probs, lengths.tolist()):
        best = row[:length].argmax(dim=-1).tolist()
        decoded = []
        previous = None
        for index in best:
            if index != 0 and index != previous:
                decoded.append(labels[index])
            previous = index
        results.append("".join(decoded))
    return results


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def run_epoch(model, loader, optimizer, criterion, device, labels):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_chars = 0
    total_errors = 0
    exact = 0
    samples = 0
    for images, targets, input_lengths, target_lengths, truths in loader:
        images = images.to(device)
        targets = targets.to(device)
        input_lengths = input_lengths.to(device)
        target_lengths = target_lengths.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            log_probs = model(images).transpose(0, 1)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        decoded = greedy_decode(log_probs.detach().transpose(0, 1), input_lengths.cpu(), labels)
        total_loss += float(loss.item()) * len(truths)
        for truth, prediction in zip(truths, decoded):
            total_chars += len(truth)
            total_errors += edit_distance(truth, prediction)
            exact += truth == prediction
            samples += 1
    return {"loss": total_loss / samples, "cer": total_errors / max(1, total_chars),
            "exact_accuracy": exact / samples, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops", type=Path, help="Directory produced by export_iranian_plate_crops.py")
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive; learning-rate must be finite and positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    try:
        vocabulary = json.loads(args.vocabulary.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"cannot read vocabulary JSON: {exc}")
    if not isinstance(vocabulary, dict):
        parser.error("vocabulary JSON must contain an object with a labels array")
    labels = vocabulary.get("labels")
    try:
        validate_ctc_vocabulary(labels)
    except ValueError as exc:
        parser.error(str(exc))
    label_to_index = {label: index for index, label in enumerate(labels) if index > 0}
    train_data = PlateCropDataset(args.crops / "train", label_to_index, augment=True)
    validation_data = PlateCropDataset(args.crops / "validation", label_to_index)
    test_dir = args.crops / "test"
    test_data = PlateCropDataset(test_dir, label_to_index) if test_dir.is_dir() and any(test_dir.glob("*.jpg")) else None

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_batch, generator=generator)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False,
                                   collate_fn=collate_batch)
    test_loader = (DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_batch) if test_data else None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IranianPlateCtcNet(len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    best_cer = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, criterion, device, labels)
        validation_metrics = run_epoch(model, validation_loader, None, criterion, device, labels)
        print(json.dumps({"epoch": epoch, "train": train_metrics,
                          "validation": validation_metrics}, ensure_ascii=False))
        if validation_metrics["cer"] < best_cer:
            best_cer = validation_metrics["cer"]
            torch.save({
                "format": "iran-plate-cnn-bilstm-ctc-v1",
                "model_state_dict": model.state_dict(),
                "labels": labels,
                "blank_index": 0,
                "input_height": HEIGHT,
                "max_width": MAX_WIDTH,
                "width_downsample_factor": 4,
                "hidden_size": 128,
                "validation": validation_metrics,
                "seed": args.seed,
            }, args.output)

    if test_loader:
        checkpoint = torch.load(args.output, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(json.dumps({"held_out_test": run_epoch(
            model, test_loader, None, criterion, device, labels)}, ensure_ascii=False))
    print(f"Best checkpoint saved to {args.output}")
    print("This is a crop OCR checkpoint only; no detector, TFLite export, or Android integration is produced.")


if __name__ == "__main__":
    main()
