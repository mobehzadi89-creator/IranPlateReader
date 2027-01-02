import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.export_ir_lpr_character_crops import safe_name, main


class CharacterCropExportTests(unittest.TestCase):
    def test_safe_name_is_deterministic_and_index_specific(self):
        self.assertEqual(safe_name("folder/plate.jpg", 2), safe_name("folder/plate.jpg", 2))
        self.assertNotEqual(safe_name("folder/plate.jpg", 2), safe_name("folder/plate.jpg", 3))
        self.assertNotEqual(safe_name("folder/plate.jpg", 2), safe_name("other/plate.jpg", 2))

    def test_end_to_end_exports_review_required_character_crops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset"
            root.mkdir()
            image_path = root / "sample.jpg"
            Image.new("RGB", (240, 80), "white").save(image_path)
            labels = ["۱", "۲", "۳", "۴", "۵", "۶", "۷", "۸"]
            objects = []
            for index, label in enumerate(labels):
                left = 5 + index * 28
                objects.append(
                    f"<object><name>{label}</name><bndbox>"
                    f"<xmin>{left}</xmin><ymin>20</ymin>"
                    f"<xmax>{left + 18}</xmax><ymax>60</ymax>"
                    "</bndbox></object>"
                )
            xml = (
                "<annotation><filename>sample.jpg</filename>"
                + "".join(objects)
                + "</annotation>"
            )
            (root / "sample.xml").write_text(xml, encoding="utf-8")
            output = Path(temporary) / "out"

            import sys
            old_argv = sys.argv
            try:
                sys.argv = ["export_ir_lpr_character_crops.py", str(root),
                            "--output", str(output)]
                result = main()
            finally:
                sys.argv = old_argv

            self.assertEqual(result, 0)
            rows = [json.loads(line) for line in
                    (output / "character-review-manifest.jsonl").read_text(encoding="utf-8").splitlines()]
            report = json.loads((output / "character-review-report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(row["review_required"] for row in rows))
            self.assertTrue(all(row["split"] == "unassigned" for row in rows))
            self.assertEqual({row["label"] for row in rows}, set(labels))
            self.assertTrue(all((output / row["image"]).is_file() for row in rows))
            self.assertFalse(report["training_ready"])
            self.assertTrue(report["review_required"])
            self.assertEqual(report["exported_character_crops"], 8)


if __name__ == "__main__":
    unittest.main()
