import random
import unittest

from PIL import Image

from tools.ctc_image_augmentation import augment_plate_crop


class CtcImageAugmentationTests(unittest.TestCase):
    def test_preserves_crop_dimensions_and_rgb_mode(self):
        source = Image.new("RGB", (160, 48), "white")
        result = augment_plate_crop(source, random.Random(7))
        self.assertEqual(result.size, source.size)
        self.assertEqual(result.mode, "RGB")

    def test_is_reproducible_with_seeded_random_generator(self):
        source = Image.new("RGB", (160, 48), (120, 130, 140))
        first = augment_plate_crop(source, random.Random(123))
        second = augment_plate_crop(source, random.Random(123))
        self.assertEqual(list(first.getdata()), list(second.getdata()))

    def test_does_not_mutate_source_image(self):
        source = Image.new("RGB", (80, 40), (10, 20, 30))
        before = list(source.getdata())
        augment_plate_crop(source, random.Random(9))
        self.assertEqual(list(source.getdata()), before)


    def test_seeded_augmentation_changes_nonuniform_image(self):
        source = Image.new("RGB", (160, 48))
        pixels = source.load()
        for y in range(source.height):
            for x in range(source.width):
                pixels[x, y] = ((x * 7) % 256, (y * 11) % 256, ((x + y) * 5) % 256)
        result = augment_plate_crop(source, random.Random(123))
        self.assertNotEqual(list(result.getdata()), list(source.getdata()))


if __name__ == "__main__":
    unittest.main()
