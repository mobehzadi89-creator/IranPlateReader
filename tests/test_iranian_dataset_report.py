import unittest

from tools.report_iranian_dataset import build_report, load_manifest, normalize


class IranianDatasetReportTests(unittest.TestCase):
    def test_normalizes_persian_digits_and_arabic_letters(self):
        self.assertEqual(normalize("۱۲ ك ۳۴۵ ۶۷"), "12ک34567")

    def test_reports_split_and_character_coverage(self):
        records = [
            {"split": "train", "plate_type": "private", "plate_text": "12ب34567"},
            {"split": "validation", "plate_type": "private", "plate_text": "12ب34567"},
            {"split": "test", "plate_type": "taxi", "plate_text": "12ج34567"},
        ]
        report = build_report(records)
        self.assertEqual(report["total_samples"], 3)
        self.assertEqual(report["by_split"]["train"], 1)
        self.assertEqual(report["by_plate_type"]["taxi"], 1)
        self.assertIn("ج", report["characters_missing_from_train"])
        self.assertIn("ب", report["characters_missing_from_test"])
        self.assertEqual(report["total_character_counts"]["ج"], 1)
        self.assertEqual(report["rare_characters_below_threshold"]["ج"], 1)
        self.assertEqual(report["rare_character_threshold"], 20)

    def test_rejects_unknown_plate_type(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.jsonl"
            path.write_text(json.dumps({
                "split": "train", "plate_type": "foreign",
                "plate_text": "123"
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()
