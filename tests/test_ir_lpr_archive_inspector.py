import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.inspect_ir_lpr_archive import inspect_source


class IRLPRArchiveInspectionTests(unittest.TestCase):
    def test_zip_report_exposes_schema_not_plate_values_or_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "dataset.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("train/123ABC.jpg", b"not-an-image")
                zf.writestr("annotations/labels.json", json.dumps({
                    "images": [{"file_name": "123ABC.jpg", "plate_text": "12ب34567",
                            "bbox": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}}]
                }))
            report = inspect_source(archive)
        self.assertEqual(report["file_count"], 2)
        self.assertIn(".jpg", report["extension_counts"])
        schema = report["annotation_schema_samples"][0]
        self.assertEqual(schema["keys"], ["images"])
        self.assertEqual(
            schema["nested_shape"]["images"]["item_shapes"][0]["bbox"],
            {"height": "float", "width": "float", "x": "float", "y": "float"},
        )
        self.assertEqual(schema["annotation_file_ordinal"], 1)
        self.assertEqual(report["annotation_file_count"], 1)
        self.assertEqual(report["schema_sample_limit"], 30)
        self.assertNotIn("123ABC", json.dumps(report))
        self.assertNotIn("12ب34567", json.dumps(report))

    def test_directory_inspection_skips_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "labels.csv").write_text("image,x,y\na.jpg,1,2\n", encoding="utf-8")
            report = inspect_source(root)
        self.assertEqual(report["file_count"], 1)
        self.assertEqual(report["annotation_schema_samples"][0]["header"], ["image", "x", "y"])


if __name__ == "__main__":
    unittest.main()
