import json
import tempfile
import unittest
from pathlib import Path
from tools.prioritize_ir_lpr_review import prioritize

class PrioritizeReviewTests(unittest.TestCase):
    def test_keeps_all_rows_and_orders_flagged_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); manifest=root/"m.jsonl"; quality=root/"q.json"
            manifest.write_text('{"image":"clean.jpg","label":"x"}\\n{"image":"blur.jpg","label":"y"}\\n',encoding="utf-8")
            quality.write_text(json.dumps({"images":[{"image":"clean.jpg","status":"ok","flags":[]},{"image":"blur.jpg","status":"ok","flags":["possibly_blurry","low_contrast"]}]}),encoding="utf-8")
            rows, report=prioritize(manifest,quality)
            self.assertEqual([r["image"] for r in rows],["blur.jpg","clean.jpg"])
            self.assertEqual(len(rows),2)
            self.assertEqual(report["auto_rejected"],0)
            self.assertEqual(report["high_priority_count"],1)

    def test_missing_quality_entry_is_flagged_not_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); manifest=root/"m.jsonl"; quality=root/"q.json"
            manifest.write_text('{"image":"unknown.jpg"}\\n',encoding="utf-8")
            quality.write_text('{"images":[]}',encoding="utf-8")
            rows, report=prioritize(manifest,quality)
            self.assertEqual(rows[0]["review_priority"],"high")
            self.assertEqual(report["candidate_count"],1)

if __name__ == "__main__": unittest.main()
