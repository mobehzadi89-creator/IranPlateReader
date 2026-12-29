import json
import tempfile
import unittest
from pathlib import Path

from tools.build_ctc_training_manifest import build_records, load_vocabulary


class CtcTrainingManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for split in ("train", "validation", "test"):
            folder = self.root / split
            folder.mkdir()
            (folder / "sample.jpg").write_bytes(b"fake-image")
            (folder / "sample.txt").write_text("۱۲ ب ۳۴۵ ۶۷\n", encoding="utf-8")
        self.labels = ["<blank>", *"0123456789", "ب", "ج"]

    def tearDown(self):
        self.temp.cleanup()

    def test_builds_stable_indices_and_normalizes_label(self):
        records = build_records(self.root, self.labels)
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["label"], "12ب34567")
        self.assertEqual(records[0]["label_indices"], [2, 3, 11, 4, 5, 6, 7, 8])

    def test_requires_non_empty_train_and_validation_splits(self):
        (self.root / "validation" / "sample.txt").unlink()
        with self.assertRaisesRegex(ValueError, "missing: validation"):
            build_records(self.root, self.labels)

    def test_rejects_character_missing_from_vocabulary(self):
        (self.root / "train" / "sample.txt").write_text("12پ34567", encoding="utf-8")
        with self.assertRaises(ValueError):
            build_records(self.root, self.labels)

    def test_vocabulary_requires_blank_at_zero_and_unique_labels(self):
        path = self.root / "vocab.json"
        path.write_text(json.dumps({"labels": ["0", "<blank>"], "blank_index": 0}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_vocabulary(path)


if __name__ == "__main__":
    unittest.main()
