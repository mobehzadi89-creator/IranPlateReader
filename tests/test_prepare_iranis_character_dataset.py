import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from tools.iranis_character_classes import IRANIS_CLASS_TO_LABEL
from tools.prepare_iranis_character_dataset import prepare


def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGBA", (12, 12), (255, 0, 0, 128)).save(buffer, format="PNG")
    return buffer.getvalue()


class PrepareIranisCharacterDatasetTests(unittest.TestCase):
    def make_archive(self, path, invalid_class=None):
        with zipfile.ZipFile(path, "w") as archive:
            for class_name in IRANIS_CLASS_TO_LABEL:
                data = b"not an image" if class_name == invalid_class else png_bytes()
                archive.writestr(f"dataset/{class_name}/sample.png", data)

    def test_normalizes_source_images_to_real_jpeg(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "characters.zip"
            output = root / "prepared"
            self.make_archive(archive)

            summary = prepare(archive, output)

            self.assertEqual(len(summary), 28)
            for class_name in IRANIS_CLASS_TO_LABEL:
                image_path = next((output / class_name).glob("*.jpg"))
                with Image.open(image_path) as image:
                    self.assertEqual(image.format, "JPEG")
                    self.assertEqual(image.mode, "RGB")

    def test_rejects_corrupt_image_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "characters.zip"
            self.make_archive(archive, invalid_class="0")

            with self.assertRaisesRegex(ValueError, "Invalid image in class 0"):
                prepare(archive, root / "prepared")


if __name__ == "__main__":
    unittest.main()
