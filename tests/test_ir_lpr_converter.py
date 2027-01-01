import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "tools" / "convert_ir_lpr_xml_to_manifest.py"


class IRLPRConverterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        Image.new("RGB", (400, 100), "white").save(self.root / "plate.jpg")
        objects = []
        # XML order is intentionally reversed; output must follow x position.
        labels = ["7", "6", "5", "4", "3", "2", "ب", "1"]
        for i, label in enumerate(labels):
            x = (7 - i) * 40 + 5
            objects.append(
                f"<object><name>{label}</name><bndbox>"
                f"<xmin>{x}</xmin><ymin>20</ymin><xmax>{x + 20}</xmax><ymax>70</ymax>"
                f"</bndbox></object>"
            )
        xml = (
            "<annotation><filename>plate.jpg</filename>"
            + "".join(objects)
            + "</annotation>"
        )
        (self.root / "plate.xml").write_text(xml, encoding="utf-8")
        self.output = self.root / "manifest.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    def run_converter(self):
        return subprocess.run(
            [sys.executable, str(CONVERTER), str(self.root), "--output", str(self.output)],
            capture_output=True, text=True, check=False,
        )

    def test_builds_left_to_right_candidate_and_union_box(self):
        result = self.run_converter()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        record = json.loads(self.output.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(record["plate_text"], "1ب234567")
        self.assertEqual(record["image"], "plate.jpg")
        self.assertEqual(record["plate_type"], "other_iranian")
        self.assertTrue(record["review_required"])
        self.assertAlmostEqual(record["bbox"][0], 0.0125)
        self.assertAlmostEqual(record["bbox"][2], 0.75)

    def test_dataset_aliases_are_normalized_narrowly(self):
        sys.path.insert(0, str(ROOT / "tools"))
        from convert_ir_lpr_xml_to_manifest import normalize_label
        self.assertEqual(normalize_label("الف"), "ا")
        self.assertEqual(normalize_label("ه\u200d"), "ه")
        with self.assertRaises(ValueError):
            normalize_label("ژ (معلولین و جانبازان)")


    def test_seven_character_annotation_is_kept_as_partial_review(self):
        xml_path = self.root / "plate.xml"
        xml = xml_path.read_text(encoding="utf-8")
        # Remove one complete object while keeping the remaining seven boxes.
        start = xml.find("<object>")
        end = xml.find("</object>", start) + len("</object>")
        xml_path.write_text(xml[:start] + xml[end:], encoding="utf-8")
        result = self.run_converter()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        record = json.loads(self.output.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(record["annotated_character_count"], 7)
        self.assertEqual(record["annotation_status"], "partial_review")
        report = json.loads(self.output.with_suffix(".jsonl.report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["annotation_status_counts"]["partial_review"], 1)
        self.assertFalse(report["training_readiness"]["ready_for_training"])
        self.assertFalse(report["training_readiness"]["candidate_review_complete"])

    def test_report_flags_singleton_character_classes(self):
        result = self.run_converter()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(
            self.output.with_suffix(".jsonl.report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["rare_character_threshold"], 20)
        self.assertFalse(report["training_readiness"]["ready_for_training"])
        self.assertIn("ب", report["rare_characters"])
        self.assertEqual(set(report["character_frequencies_by_split"]), {"train", "validation", "test"})
        self.assertEqual(
            sum(split.get("ب", 0) for split in report["character_frequencies_by_split"].values()),
            report["character_frequencies"]["ب"],
        )

    def test_unknown_or_multi_character_label_is_rejected(self):
        sys.path.insert(0, str(ROOT / "tools"))
        from convert_ir_lpr_xml_to_manifest import normalize_label
        with self.assertRaises(ValueError):
            normalize_label("نامشخص")


if __name__ == "__main__":
    unittest.main()
