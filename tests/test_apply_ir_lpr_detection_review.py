import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.apply_ir_lpr_detection_review import apply_reviews


class DetectionReviewTests(unittest.TestCase):
    def write_csv(self, path, rows):
        fields = ["image", "approved", "bbox_x", "bbox_y", "bbox_width",
                  "bbox_height", "plate_type", "vehicle_group_id"]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def row(self, image, group, approved="yes", x="0.1"):
        return {"image": image, "approved": approved, "bbox_x": x,
                "bbox_y": "0.2", "bbox_width": "0.3", "bbox_height": "0.1",
                "plate_type": "private", "vehicle_group_id": group}

    def test_approved_records_are_group_split_and_review_cleared(self):
        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            self.write_csv(review, [self.row("a.jpg", "vehicle-a"),
                                    self.row("b.jpg", "vehicle-a"),
                                    self.row("c.jpg", "vehicle-b", "no")])
            records, report = apply_reviews(
                {"a.jpg": {}, "b.jpg": {}, "c.jpg": {}}, review, "fixed"
            )
            self.assertEqual([r["image"] for r in records], ["a.jpg", "b.jpg"])
            self.assertEqual(records[0]["split"], records[1]["split"])
            self.assertFalse(records[0]["review_required"])
            self.assertEqual(records[0]["review_status"], "approved")
            self.assertEqual(report["approved_count"], 2)
            self.assertEqual(report["rejected_count"], 1)
            self.assertTrue(report["vehicle_group_disjoint"])

    def test_every_candidate_requires_a_decision(self):
        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            self.write_csv(review, [self.row("a.jpg", "vehicle-a")])
            with self.assertRaisesRegex(ValueError, "review incomplete"):
                apply_reviews({"a.jpg": {}, "b.jpg": {}}, review, "fixed")

    def test_out_of_bounds_bbox_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            self.write_csv(review, [self.row("a.jpg", "vehicle-a", x="0.8")])
            with self.assertRaisesRegex(ValueError, "inside image"):
                apply_reviews({"a.jpg": {}}, review, "fixed")


if __name__ == "__main__":
    unittest.main()
