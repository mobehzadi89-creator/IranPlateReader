import unittest

from tools.evaluate_iranian_ocr import edit_distance, normalize, summarize, build_report


class IranianOcrEvaluationTests(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)

    def test_normalizes_digit_and_arabic_letter_variants(self):
        self.assertEqual(normalize("۱۲ ك ۳۴۵ ۶۷"), "12ک34567")

    def test_exact_accuracy_and_character_error_rate(self):
        rows = [
            {"split": "test", "plate_type": "private",
             "plate_text": "12 ب 345 67", "prediction": "۱۲ ب ۳۴۵ ۶۷"},
            {"split": "test", "plate_type": "private",
             "plate_text": "12 ج 345 67", "prediction": "12 ب 345 67"},
        ]
        metrics = summarize(rows)
        self.assertEqual(metrics["samples"], 2)
        self.assertEqual(metrics["exact_matches"], 1)
        self.assertEqual(metrics["exact_plate_accuracy"], 0.5)
        self.assertGreater(metrics["character_error_rate"], 0.0)

    def test_report_separates_split_and_plate_type(self):
        rows = [
            {"split": "validation", "plate_type": "private",
             "plate_text": "12ب34567", "prediction": "12ب34567"},
            {"split": "test", "plate_type": "taxi",
             "plate_text": "12ب34567", "prediction": "12ب34567"},
        ]
        report = build_report(rows)
        self.assertIn("validation", report["by_split"])
        self.assertIn("taxi", report["by_plate_type"])
        self.assertEqual(report["overall"]["exact_plate_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
