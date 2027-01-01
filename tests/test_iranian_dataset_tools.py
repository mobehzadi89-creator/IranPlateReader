import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "tools" / "validate_iranian_plate_dataset.py"
EXPORTER = ROOT / "tools" / "export_iranian_plate_crops.py"
SPLITTER = ROOT / "tools" / "split_iranian_plate_dataset.py"


class IranianDatasetToolsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        Image.new("RGB", (200, 100), "white").save(self.root / "images" / "plate.jpg")
        self.manifest = self.root / "annotations.jsonl"
        self.record = {
            "image": "images/plate.jpg",
            "split": "train",
            "plate_type": "private",
            "bbox": [0.2, 0.2, 0.6, 0.4],
            "plate_text": "12 ب 345 67",
        }

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self, record):
        self.manifest.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    def run_script(self, script, *args):
        return subprocess.run(
            [sys.executable, str(script), *map(str, args)],
            capture_output=True, text=True, check=False,
        )

    def test_valid_manifest_passes(self):
        self.write_manifest(self.record)
        result = self.run_script(VALIDATOR, self.manifest, "--dataset-root", self.root)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_out_of_bounds_box_fails(self):
        record = dict(self.record, bbox=[0.8, 0.2, 0.6, 0.4])
        self.write_manifest(record)
        result = self.run_script(VALIDATOR, self.manifest, "--dataset-root", self.root)
        self.assertNotEqual(result.returncode, 0)

    def test_export_writes_crop_and_exact_label(self):
        self.write_manifest(self.record)
        output = self.root / "crops"
        result = self.run_script(
            EXPORTER, self.manifest, "--dataset-root", self.root, "--output", output
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        images = list((output / "train").glob("*.jpg"))
        labels = list((output / "train").glob("*.txt"))
        self.assertEqual(len(images), 1)
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0].read_text(encoding="utf-8").strip(), "12 ب 345 67")
        with Image.open(images[0]) as crop:
            self.assertGreater(crop.width, 0)
            self.assertGreater(crop.height, 0)


    def test_group_split_keeps_same_vehicle_together(self):
        source = self.root / "grouped.jsonl"
        output = self.root / "split.jsonl"
        records = [
            {"image": "a.jpg", "vehicle_group_id": "vehicle-A", "plate_text": "12 ب 345 67"},
            {"image": "b.jpg", "vehicle_group_id": "vehicle-A", "plate_text": "12 ب 345 67"},
            {"image": "c.jpg", "vehicle_group_id": "vehicle-B", "plate_text": "34 ج 567 89"},
        ]
        source.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )
        result = self.run_script(SPLITTER, source, output, "--seed", "unit-test")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        split_records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(split_records[0]["split"], split_records[1]["split"])
        self.assertNotIn("vehicle_group_id", split_records[0])


    def test_group_split_rejects_unsafe_image_paths(self):
        source = self.root / "unsafe.jsonl"
        output = self.root / "split.jsonl"
        records = [
            {"image": "../outside.jpg", "vehicle_group_id": "vehicle-A"},
            {"image": "/absolute/image.jpg", "vehicle_group_id": "vehicle-B"},
        ]
        source.write_text(
            "".join(json.dumps(item) + "\n" for item in records),
            encoding="utf-8",
        )
        result = self.run_script(SPLITTER, source, output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("image path must be relative", result.stdout)
        self.assertFalse(output.exists())

    def test_group_split_rejects_empty_manifest(self):
        source = self.root / "empty.jsonl"
        output = self.root / "split.jsonl"
        source.write_text("", encoding="utf-8")
        result = self.run_script(SPLITTER, source, output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("contains no image records", result.stdout)
        self.assertFalse(output.exists())

    def test_group_split_rejects_non_finite_ratios(self):
        source = self.root / "grouped.jsonl"
        output = self.root / "split.jsonl"
        source.write_text(
            json.dumps({"image": "a.jpg", "vehicle_group_id": "vehicle-A"}) + "\\n",
            encoding="utf-8",
        )
        for option, value in (("--train", "nan"), ("--validation", "inf")):
            result = self.run_script(SPLITTER, source, output, option, value)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must be positive", result.stderr)

    def test_group_split_is_deterministic(self):
        source = self.root / "grouped.jsonl"
        output_a = self.root / "a.jsonl"
        output_b = self.root / "b.jsonl"
        records = [
            {"image": f"{i}.jpg", "vehicle_group_id": f"vehicle-{i}", "plate_text": "12 ب 345 67"}
            for i in range(20)
        ]
        source.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )
        first = self.run_script(SPLITTER, source, output_a, "--seed", "fixed-seed")
        second = self.run_script(SPLITTER, source, output_b, "--seed", "fixed-seed")
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual(output_a.read_text(encoding="utf-8"), output_b.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
