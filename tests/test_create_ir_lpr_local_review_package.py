import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.create_ir_lpr_local_review_package import build_package


class LocalReviewPackageTests(unittest.TestCase):
    def test_copies_images_and_writes_offline_viewer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "dataset"
            (source / "sub").mkdir(parents=True)
            Image.new("RGB", (40, 20), "white").save(source / "sub" / "plate.jpg")
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "image": "sub/plate.jpg", "bbox": [0.1, 0.2, 0.5, 0.3]
            }) + "\n", encoding="utf-8")
            output = root / "package"
            self.assertEqual(build_package(source, manifest, output), 1)
            self.assertTrue((output / "images/sub/plate.jpg").is_file())
            html = (output / "index.html").read_text(encoding="utf-8")
            self.assertIn("بازبینی کادر پلاک", html)
            self.assertIn('id="overlay"', html)
            self.assertIn("updateBox()", html)
            self.assertIn("ir-lpr-detection-review.csv", html)
            self.assertNotIn("plate_text", html)


    def test_priority_manifest_controls_review_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "dataset"
            source.mkdir()
            for name in ("first.jpg", "second.jpg"):
                Image.new("RGB", (40, 20), "white").save(source / name)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps({"image": "first.jpg", "bbox": [0.1, 0.2, 0.5, 0.3]}) + "\n" +
                json.dumps({"image": "second.jpg", "bbox": [0.1, 0.2, 0.5, 0.3]}) + "\n",
                encoding="utf-8")
            priority = root / "priority.jsonl"
            priority.write_text(
                json.dumps({"image": "second.jpg", "review_priority": "high"}) + "\n" +
                json.dumps({"image": "first.jpg", "review_priority": "normal"}) + "\n",
                encoding="utf-8")
            output = root / "package"
            self.assertEqual(build_package(source, manifest, output, priority), 2)
            html = (output / "index.html").read_text(encoding="utf-8")
            self.assertLess(html.index("images/second.jpg"), html.index("images/first.jpg"))
            self.assertIn('"source_image": "second.jpg"', html)
            self.assertIn("[r.source_image,d.approved", html)
            self.assertIn("decisions.set(r.source_image", html)
            self.assertIn("decisions.get(r.source_image)", html)

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "dataset"
            source.mkdir()
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "image": "../outside.jpg", "bbox": [0.1, 0.2, 0.5, 0.3]
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsafe image path"):
                build_package(source, manifest, root / "package")


if __name__ == "__main__":
    unittest.main()
