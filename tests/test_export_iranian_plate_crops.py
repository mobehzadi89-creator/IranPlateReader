import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "tools" / "export_iranian_plate_crops.py"


class IranianPlateCropExportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        Image.new("RGB", (300, 80), "white").save(self.root / "plate.jpg")
        self.manifest = self.root / "manifest.jsonl"
        self.output = self.root / "crops"
        records = [
            {"image": "plate.jpg", "split": "train", "plate_text": "۱۲ب۳۴۵۶۷",
             "annotation_status": "complete", "bbox": [0.05, 0.1, 0.9, 0.8]},
            {"image": "plate.jpg", "split": "validation", "plate_text": "۱۲ب۳۴۵۶",
             "annotation_status": "partial_review", "bbox": [0.05, 0.1, 0.9, 0.8]},
        ]
        self.manifest.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def run_exporter(self, *extra):
        return subprocess.run(
            [sys.executable, str(EXPORTER), str(self.manifest),
             "--dataset-root", str(self.root), "--output", str(self.output), *extra],
            capture_output=True, text=True, check=False,
        )

    def test_partial_review_is_skipped_by_default(self):
        result = self.run_exporter()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(list((self.output / "train").glob("*.jpg"))), 1)
        self.assertFalse((self.output / "validation").exists())
        self.assertIn("Skipped 1 partial_review record(s)", result.stdout)


    def test_unreviewed_candidates_are_blocked_without_explicit_opt_in(self):
        records = [
            {"image": "plate.jpg", "split": "train", "plate_text": "12B34567",
             "annotation_status": "complete", "review_required": True,
             "bbox": [0.05, 0.1, 0.9, 0.8]},
        ]
        self.manifest.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\\n" for item in records),
            encoding="utf-8",
        )
        result = self.run_exporter()
        self.assertEqual(result.returncode, 1)
        self.assertIn("requires manual visual review", result.stdout)

        allowed = self.run_exporter("--allow-unreviewed-candidates")
        self.assertEqual(allowed.returncode, 0, allowed.stdout + allowed.stderr)
        self.assertIn("WARNING:", allowed.stdout)

    def test_partial_review_requires_explicit_opt_in(self):
        result = self.run_exporter("--include-partial-review")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(list((self.output / "train").glob("*.jpg"))), 1)
        self.assertEqual(len(list((self.output / "validation").glob("*.jpg"))), 1)


if __name__ == "__main__":
    unittest.main()
