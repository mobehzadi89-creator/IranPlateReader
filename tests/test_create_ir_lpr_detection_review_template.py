import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.create_ir_lpr_detection_review_template import FIELDS, create_template


class DetectionReviewTemplateTests(unittest.TestCase):
    def test_creates_template_without_plate_transcription(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "candidates.jsonl"
            manifest.write_text(
                json.dumps({
                    "image": "folder/sample.jpg",
                    "bbox": [0.1, 0.2, 0.5, 0.3],
                    "plate_text": "12ب34567",
                }, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            output = root / "review.csv"
            self.assertEqual(create_template(manifest, output), 1)
            with output.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames), FIELDS)
                row = next(reader)
            self.assertEqual(row["image"], "folder/sample.jpg")
            self.assertEqual(row["approved"], "")
            self.assertEqual(row["bbox_x"], "0.10000000")
            self.assertEqual(row["plate_type"], "other_iranian")
            self.assertEqual(row["vehicle_group_id"], "")
            self.assertNotIn("plate_text", row)

    def test_rejects_duplicate_image(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            item = {"image": "same.jpg", "bbox": [0.1, 0.1, 0.2, 0.2]}
            manifest = root / "candidates.jsonl"
            manifest.write_text(
                json.dumps(item) + "\n" + json.dumps(item) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate image"):
                create_template(manifest, root / "review.csv")

    def test_rejects_empty_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "empty.jsonl"
            manifest.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                create_template(manifest, root / "review.csv")


if __name__ == "__main__":
    unittest.main()
