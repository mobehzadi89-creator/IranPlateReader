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


if __name__ == "__main__":
    unittest.main()
