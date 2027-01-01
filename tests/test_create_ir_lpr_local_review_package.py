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
