#!/usr/bin/env python3
"""Build an offline visual review package with source images and a browser UI.

The resulting folder is intended for a private, short-lived review artifact.
It contains original dataset images and must not be committed to the repository
or published on a public website.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path, PurePosixPath
from html import escape


def build_package(dataset_root: Path, manifest: Path, output_dir: Path, priority_manifest: Path | None = None, start_index: int = 0, limit: int | None = None) -> int:
    if start_index < 0:
        raise ValueError("start_index must be zero or greater")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least one")
    root = dataset_root.resolve()
    if not root.is_dir():
        raise ValueError("dataset root is not a directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir(exist_ok=True)
    records = []
    seen = set()
    with manifest.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            rel = item.get("image") if isinstance(item, dict) else None
            bbox = item.get("bbox") if isinstance(item, dict) else None
            if not isinstance(rel, str) or not rel or rel in seen:
                raise ValueError(f"manifest line {line_no}: invalid or duplicate image")
            safe = PurePosixPath(rel)
            if safe.is_absolute() or ".." in safe.parts:
                raise ValueError(f"manifest line {line_no}: unsafe image path")
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise ValueError(f"manifest line {line_no}: invalid bbox")
            source = root.joinpath(*safe.parts).resolve()
            if root not in source.parents or not source.is_file():
                raise ValueError(f"manifest line {line_no}: source image missing or outside dataset")
            target = image_dir.joinpath(*safe.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            records.append({"image": rel, "image_data": "data:image/jpeg;base64," + base64.b64encode(source.read_bytes()).decode("ascii"), "source_image": rel, "bbox": bbox})
            seen.add(rel)
    if not records:
        raise ValueError("manifest is empty")

    if priority_manifest is not None:
        priority_order = {}
        with priority_manifest.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                rel = item.get("image") if isinstance(item, dict) else None
                if not isinstance(rel, str) or not rel:
                    raise ValueError(f"priority manifest line {line_no}: invalid image")
                priority_order[rel] = line_no
        records.sort(key=lambda record: priority_order.get(
            record["source_image"], float("inf")
        ))

    selected = records[start_index:] if limit is None else records[start_index:start_index + limit]
    if not selected:
        raise ValueError("requested review batch is empty")
    selected_paths = {record["image"] for record in selected}
    for record in records:
        if record["image"] not in selected_paths:
            (output_dir / record["image"]).unlink(missing_ok=True)
    for directory in sorted((p for p in image_dir.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        try:
            directory.rmdir()
        except OSError:
            pass
    records = selected
    payload = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")
    page = """<!doctype html>
<html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>بازبینی آفلاین کادر پلاک</title>
<style>
body{font:16px sans-serif;max-width:900px;margin:20px auto;padding:0 12px;background:#f6f6f6;color:#222}
main{background:white;padding:16px;border-radius:12px}#stage{position:relative;width:fit-content;max-width:100%;margin:auto}img{display:block;max-width:100%;max-height:58vh;margin:12px auto;object-fit:contain}#overlay{position:absolute;left:0;top:12px;width:100%;height:calc(100% - 24px);pointer-events:none}
.row{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}label{display:flex;flex-direction:column;gap:4px}
input,select,button{font:inherit;padding:8px;max-width:100%}button{cursor:pointer}
#status{font-weight:bold}small{color:#555}
</style><main>
<h2>بازبینی کادر پلاک</h2><p>هر تصویر را بررسی کنید؛ تأیید یا رد، کادر را اصلاح و شناسه گروه خودرو را وارد کنید. برای یک خودرو در چند تصویر، شناسه یکسان بگذارید. از شماره پلاک به‌عنوان شناسه استفاده نکنید.</p>
<div class="row"><button id="prev">قبلی</button><button id="next">بعدی</button><span id="status"></span></div>
<div id="stage"><img id="photo" alt="تصویر خودرو و پلاک"><svg id="overlay" viewBox="0 0 1 1" preserveAspectRatio="none"><rect id="box" x="0" y="0" width="0" height="0" fill="rgba(0,180,0,.12)" stroke="#00a000" stroke-width=".006"/></svg></div>
<div class="row"><label>تصمیم<select id="approved"><option value="">انتخاب کنید</option><option value="yes">تأیید</option><option value="no">رد</option></select></label>
<label>نوع پلاک<select id="type"><option value="other_iranian">ایرانی - سایر</option><option value="private">شخصی</option><option value="taxi">تاکسی</option><option value="public">عمومی</option><option value="diplomatic">دیپلماتیک</option><option value="military">نظامی</option><option value="motorcycle">موتورسیکلت</option></select></label>
<label>شناسه گروه خودرو<input id="group" placeholder="مثلاً car-001"></label></div>
<div class="row"><label>x<input id="x" type="number" step="0.0001" min="0" max="1"></label><label>y<input id="y" type="number" step="0.0001" min="0" max="1"></label><label>عرض<input id="w" type="number" step="0.0001" min="0" max="1"></label><label>ارتفاع<input id="h" type="number" step="0.0001" min="0" max="1"></label></div>
<button id="save">ثبت این تصویر</button> <button id="export">دانلود CSV بازبینی</button>
<p><small>کادرها نسبت به عرض و ارتفاع کل تصویر و در بازه صفر تا یک هستند. فایل CSV فقط روی همین دستگاه ساخته می‌شود.</small></p>
</main><script>
const records = __DATA__;
const decisions = new Map(); let index=0;
const el=id=>document.getElementById(id);
function updateBox(){const b=['x','y','w','h'].map(k=>Number(el(k).value));['x','y','width','height'].forEach((k,i)=>el('box').setAttribute(k,b[i]));}\nfunction show(){const r=records[index];el('photo').src=r.image_data;el('status').textContent=(index+1)+' از '+records.length;const d=decisions.get(r.source_image);el('approved').value=d?.approved??'';el('type').value=d?.plate_type??'other_iranian';el('group').value=d?.vehicle_group_id??'';['x','y','w','h'].forEach((k,i)=>el(k).value=d?.bbox?.[i]??r.bbox[i]);updateBox();}
['x','y','w','h'].forEach(k=>el(k).addEventListener('input',updateBox));\nfunction save(){const r=records[index];decisions.set(r.source_image,{approved:el('approved').value,plate_type:el('type').value,vehicle_group_id:el('group').value.trim(),bbox:['x','y','w','h'].map(k=>Number(el(k).value))});}
el('save').onclick=()=>{save();if(index<records.length-1){index++;show()}else alert('بازبینی به انتها رسید؛ CSV را دانلود کنید.')};
el('prev').onclick=()=>{save();index=Math.max(0,index-1);show()};
el('next').onclick=()=>{save();index=Math.min(records.length-1,index+1);show()};
el('export').onclick=()=>{save();const cols=['image','approved','bbox_x','bbox_y','bbox_width','bbox_height','plate_type','vehicle_group_id'];const q=v=>'"'+String(v??'').replaceAll('"','""')+'"';const lines=[cols.join(',')];for(const r of records){const d=decisions.get(r.source_image)||{};const b=d.bbox||r.bbox;lines.push([r.source_image,d.approved||'',...b,d.plate_type||'other_iranian',d.vehicle_group_id||''].map(q).join(','))}const blob=new Blob(['\\ufeff'+lines.join('\\r\\n')],{type:'text/csv;charset=utf-8'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='ir-lpr-detection-review.csv';a.click();URL.revokeObjectURL(a.href)};
show();
</script></html>""".replace("__DATA__", payload)
    (output_dir / "index.html").write_text(page, encoding="utf-8")
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--priority-manifest", type=Path)
    parser.add_argument("--start-index", type=int, default=0, help="zero-based starting candidate in priority order")
    parser.add_argument("--limit", type=int, help="maximum number of images in this review batch")
    args = parser.parse_args()
    try:
        count = build_package(args.dataset_root, args.manifest, args.output_dir, args.priority_manifest, args.start_index, args.limit)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(f"Built offline visual review package for {count} images at {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
