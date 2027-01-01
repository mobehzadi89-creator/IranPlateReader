import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.export_iranian_plate_detection import PLATE_TYPES, export_manifest, yolo_box


class IranianDetectionExportTests(unittest.TestCase):
    def test_converts_xywh_to_yolo_center(self):
        self.assertEqual(yolo_box([0.2, 0.1, 0.4, 0.6]), (0.4, 0.4, 0.4, 0.6))

    def test_rejects_non_finite_or_out_of_bounds_boxes(self):
        for bbox in ([0, 0, float("nan"), 0.2], [0.8, 0, 0.3, 0.2]):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                yolo_box(bbox)

    def test_rejects_unreviewed_candidate(self):\n        with tempfile.TemporaryDirectory() as temp:\n            root = Path(temp)\n            (root / "sample.jpg").write_bytes(b"image")\n            manifest = root / "annotations.jsonl"\n            manifest.write_text(json.dumps({\n                "image": "sample.jpg", "split": "train", "plate_type": "private",\n                "bbox": [0.1, 0.1, 0.5, 0.2],\n            }) + "\\n", encoding="utf-8")\n            with self.assertRaisesRegex(ValueError, "human-approved"):\n                export_manifest(manifest, root, root / "out")\n\n    def test_exports_image_label_and_class_map(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images").mkdir()
            Image.new("RGB", (120, 80), "white").save(root / "images" / "sample.jpg")
            manifest = root / "annotations.jsonl"
            record = {
                "image": "images/sample.jpg", "split": "train",
                "plate_type": "private", "bbox": [0.2, 0.1, 0.4, 0.6],
                "plate_text": "12 ب 345 67",\n                "review_required": False, "review_status": "approved",\n                "vehicle_group_id": "vehicle-1",
            }
            manifest.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            output = root / "yolo"
            self.assertEqual(export_manifest(manifest, root, output), 1)
            label = next((output / "labels" / "train").glob("*.txt"))
            self.assertEqual(label.read_text(encoding="utf-8").strip(), "0 0.40000000 0.40000000 0.40000000 0.60000000")
            self.assertEqual(len(list((output / "images" / "train").glob("*.jpg"))), 1)
            yaml = (output / "data.yaml").read_text(encoding="utf-8")
            for name in PLATE_TYPES:
                self.assertIn(name, yaml)


if __name__ == "__main__":
    unittest.main()
