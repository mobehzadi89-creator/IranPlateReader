import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.audit_ir_lpr_image_quality import audit_images


class ImageQualityAuditTests(unittest.TestCase):
    def test_flags_dark_small_and_exact_duplicate_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (32, 32), (0, 0, 0)).save(root / "a.jpg")
            (root / "b.jpg").write_bytes((root / "a.jpg").read_bytes())
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"image": "a.jpg"}) + "\n" +
                json.dumps({"image": "b.jpg"}) + "\n", encoding="utf-8"
            )
            report = audit_images(root, manifest)
            self.assertEqual(report["image_count"], 2)
            self.assertEqual(report["flag_counts"]["very_small"], 2)
            self.assertEqual(report["flag_counts"]["too_dark"], 2)
            self.assertEqual(report["flag_counts"]["exact_duplicate"], 1)

    def test_normal_wide_plate_crop_is_not_flagged_as_small(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (107, 28), (120, 120, 120)).save(root / "plate.jpg")
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({"image": "plate.jpg"}), encoding="utf-8")
            report = audit_images(root, manifest)
            self.assertNotIn("very_small", report["images"][0]["flags"])

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            root.mkdir()
            manifest = Path(temp) / "manifest.jsonl"
            manifest.write_text(json.dumps({"image": "../escape.jpg"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                audit_images(root, manifest)


if __name__ == "__main__":
    unittest.main()
