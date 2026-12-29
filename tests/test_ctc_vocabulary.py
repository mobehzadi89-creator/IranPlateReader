import json
import tempfile
import unittest
from pathlib import Path

from tools.build_ctc_vocabulary import BLANK, collect_labels, normalize_label, DIGITS, PERSIAN_LETTERS


class CtcVocabularyTests(unittest.TestCase):
    def test_normalizes_arabic_digits_and_letter_aliases(self):
        self.assertEqual(normalize_label("۱۲ ك ۳۴۵ ۶۷"), "12ک34567")

    def test_collects_only_supported_characters(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "plate.txt"
            path.write_text("12 ب 345 67\n", encoding="utf-8")
            count, observed, errors = collect_labels([path])
        self.assertEqual(count, 1)
        self.assertEqual(observed, set("12ب34567"))
        self.assertEqual(errors, [])

    def test_rejects_unsupported_symbols(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.txt"
            path.write_text("12 @ 345 67\n", encoding="utf-8")
            count, observed, errors = collect_labels([path])
        self.assertEqual(count, 0)
        self.assertEqual(observed, set())
        self.assertIn("unsupported character", errors[0])

    def test_vocabulary_order_is_stable(self):
        labels = [BLANK, *DIGITS, *PERSIAN_LETTERS]
        self.assertEqual(labels[0], "<blank>")
        self.assertEqual(len(labels), len(set(labels)))


if __name__ == "__main__":
    unittest.main()
