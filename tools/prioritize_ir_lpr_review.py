#!/usr/bin/env python3
"""Order candidate plate images for manual review without auto-rejecting any."""
from __future__ import annotations
import argparse, json
from pathlib import Path

FLAG_ORDER = ("missing", "unreadable", "missing_from_quality_report", "exact_duplicate", "very_small", "too_dark", "too_bright", "low_contrast", "possibly_blurry")

def prioritize(manifest_path: Path, quality_report_path: Path) -> tuple[list[dict], dict]:
    quality = json.loads(quality_report_path.read_text(encoding="utf-8"))
    by_image = {row["image"]: row for row in quality.get("images", [])}
    rows, seen = [], set()
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip(): continue
        item = json.loads(line)
        rel = item.get("image") if isinstance(item, dict) else None
        if not isinstance(rel, str) or not rel: raise ValueError(f"manifest line {line_no}: missing image path")
        if rel in seen: raise ValueError(f"manifest line {line_no}: duplicate image path")
        seen.add(rel)
        q = by_image.get(rel, {"status": "missing_from_quality_report", "flags": ["missing_from_quality_report"]})
        flags = list(q.get("flags", []))
        if q.get("status") != "ok": flags.append(q.get("status", "unreadable"))
        ordered_flags = [f for f in FLAG_ORDER if f in flags]
        row = dict(item)
        row["review_quality_status"] = q.get("status", "missing_from_quality_report")
        row["review_quality_flags"] = ordered_flags
        row["review_priority"] = "high" if ordered_flags else "normal"
        rows.append(row)
    rank = {flag: i for i, flag in enumerate(FLAG_ORDER)}
    rows.sort(key=lambda r: (-len(r["review_quality_flags"]), min((rank.get(f, 99) for f in r["review_quality_flags"]), default=99), r["image"]))
    counts = {}
    for row in rows:
        for flag in row["review_quality_flags"]: counts[flag] = counts.get(flag, 0) + 1
    report = {"candidate_count": len(rows), "high_priority_count": sum(r["review_priority"] == "high" for r in rows), "normal_priority_count": sum(r["review_priority"] == "normal" for r in rows), "flag_counts": dict(sorted(counts.items())), "auto_rejected": 0, "manual_review_required": True}
    return rows, report

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path); p.add_argument("quality_report", type=Path)
    p.add_argument("--output", type=Path, required=True); p.add_argument("--report", type=Path, required=True)
    a=p.parse_args(); rows, report=prioritize(a.manifest,a.quality_report)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
