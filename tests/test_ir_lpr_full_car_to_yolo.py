import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from unittest.mock import patch

from tools import convert_ir_lpr_full_car_to_yolo as converter
from tools.convert_ir_lpr_full_car_to_yolo import _find_image, convert_archive


def jpeg_bytes(width=100, height=50):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="JPEG")
    return buffer.getvalue()


class FullCarConverterTests(unittest.TestCase):
    def test_rejects_archive_without_xml_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "no-annotations.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("car.jpg", jpeg_bytes())
            with self.assertRaisesRegex(ValueError, "no XML annotations"):
                convert_archive(archive, root / "out", "train")

    def test_exports_only_complete_plate_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "sample.zip"
            xml = """<annotation><filename>car.jpg</filename>
            <object><name>کل ناحیه پلاک</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>30</ymax></bndbox></object>
            <object><name>الف</name><bndbox><xmin>12</xmin><ymin>12</ymin><xmax>20</xmax><ymax>25</ymax></bndbox></object>
            </annotation>"""
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("images/car.jpg", jpeg_bytes())
                zf.writestr("annotations/car.xml", xml)
            output = root / "out"
            report = convert_archive(archive, output, "train")
            self.assertEqual(report["images_exported"], 1)
            self.assertEqual(report["plate_boxes_exported"], 1)
            label = next((output / "labels/train").glob("*.txt")).read_text()
            self.assertEqual(label.strip(), "0 0.30000000 0.40000000 0.40000000 0.40000000")


    def test_resolves_unique_image_by_case_insensitive_basename(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "names.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("Photos/Vehicle_01.JPG", jpeg_bytes())
            with zipfile.ZipFile(archive) as zf:
                self.assertEqual(
                    "Photos/Vehicle_01.JPG",
                    _find_image(zf, "Annotations/vehicle.xml", "missing/path/vehicle_01.jpg"),
                )

    def test_rejects_ambiguous_case_insensitive_same_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "case-ambiguous.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("Photos/Car.jpg", jpeg_bytes())
                zf.writestr("photos/car.JPG", jpeg_bytes())
            with zipfile.ZipFile(archive) as zf:
                with self.assertRaisesRegex(ValueError, "path is ambiguous"):
                    _find_image(zf, "Photos/car.xml", "car.jpg")

    def test_rejects_ambiguous_image_basename(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "ambiguous.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("front/car.jpg", jpeg_bytes())
                zf.writestr("rear/car.jpg", jpeg_bytes())
            with zipfile.ZipFile(archive) as zf:
                with self.assertRaisesRegex(ValueError, "basename is ambiguous"):
                    _find_image(zf, "annotations/car.xml", "car.jpg")

    def test_rejects_out_of_bounds_plate_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "bad.zip"
            xml = """<annotation><filename>car.jpg</filename><size><width>100</width><height>50</height></size>
            <object><name>کل ناحیه پلاک</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>120</xmax><ymax>30</ymax></bndbox></object>
            </annotation>"""
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("car.jpg", jpeg_bytes())
                zf.writestr("car.xml", xml)
            with self.assertRaisesRegex(ValueError, "outside image bounds"):
                convert_archive(archive, root / "out", "train")

    def test_builds_image_index_only_once_for_multiple_xml_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "multiple.zip"
            xml = """<annotation><filename>car.jpg</filename>
            <object><name>کل ناحیه پلاک</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>30</ymax></bndbox></object>
            </annotation>"""
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("images/car.jpg", jpeg_bytes())
                zf.writestr("images/van.jpg", jpeg_bytes())
                zf.writestr("annotations/car.xml", xml)
                zf.writestr("annotations/van.xml", xml.replace("car.jpg", "van.jpg"))
            original = converter._build_image_index
            with patch.object(converter, "_build_image_index", wraps=original) as build_index:
                report = convert_archive(archive, root / "out", "train")
            self.assertEqual(build_index.call_count, 1)
            self.assertEqual(report["xml_files"], 2)
            self.assertEqual(report["images_exported"], 2)

    def test_refuses_to_overwrite_existing_conversion_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "sample.zip"
            xml_member = "annotations/car.xml"
            xml = """<annotation><filename>car.jpg</filename>
            <object><name>کل ناحیه پلاک</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>30</ymax></bndbox></object>
            </annotation>"""
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("images/car.jpg", jpeg_bytes())
                zf.writestr(xml_member, xml)
            output = root / "out"
            stem = "ir_lpr_" + hashlib.sha256(xml_member.encode("utf-8")).hexdigest()[:12]
            image_dir = output / "images" / "train"
            label_dir = output / "labels" / "train"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            existing_label = label_dir / f"{stem}.txt"
            existing_label.write_text("keep-me", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "output file already exists"):
                convert_archive(archive, output, "train")
            self.assertEqual(existing_label.read_text(encoding="utf-8"), "keep-me")


if __name__ == "__main__":
    unittest.main()
