import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.apply_ir_lpr_character_review import apply_reviews, load_manifest, split_for_group


class ApplyCharacterReviewTests(unittest.TestCase):
    def test_same_vehicle_group_stays_in_same_split(self):
        self.assertEqual(
            split_for_group("vehicle-17", "test-seed"),
            split_for_group("vehicle-17", "test-seed"),
        )

    def test_applies_corrected_labels_and_requires_full_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.jsonl"
            manifest_path.write_text(
                json.dumps({"image": "train/a.jpg", "label": "۱", "source_image": "a.jpg"}) + "\n"
                + json.dumps({"image": "train/b.jpg", "label": "۲", "source_image": "b.jpg"}) + "\n",
                encoding="utf-8",
            )
            reviews_path = root / "reviews.csv"
            with reviews_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "image", "approved", "corrected_label", "vehicle_group_id"
                ])
                writer.writeheader()
                writer.writerow({
                    "image": "train/a.jpg", "approved": "yes",
                    "corrected_label": "۳", "vehicle_group_id": "vehicle-1"
                })
                writer.writerow({
                    "image": "train/b.jpg", "approved": "no",
                    "corrected_label": "", "vehicle_group_id": ""
                })

            records, report = apply_reviews(load_manifest(manifest_path), reviews_path, "seed")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["label"], "۳")
            self.assertFalse(records[0]["review_required"])
            self.assertEqual(report["approved_crops"], 1)
            self.assertEqual(report["rejected_crops"], 1)

    def test_missing_decision_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.jsonl"
            manifest_path.write_text(
                json.dumps({"image": "train/a.jpg"}) + "\n"
                + json.dumps({"image": "train/b.jpg"}) + "\n",
                encoding="utf-8",
            )
            reviews_path = root / "reviews.csv"
            reviews_path.write_text(
                "image,approved,corrected_label,vehicle_group_id\n"
                "train/a.jpg,yes,۱,vehicle-1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "review incomplete"):
                apply_reviews(load_manifest(manifest_path), reviews_path, "seed")


if __name__ == "__main__":
    unittest.main()
