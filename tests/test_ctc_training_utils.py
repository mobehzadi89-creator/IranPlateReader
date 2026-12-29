import unittest

from tools.ctc_training_utils import minimum_ctc_timesteps, validate_ctc_alignment


class CtcTrainingUtilsTests(unittest.TestCase):
    def test_repeated_adjacent_characters_need_extra_frame(self):
        self.assertEqual(minimum_ctc_timesteps("122233"), 8)

    def test_accepts_sufficient_width(self):
        self.assertEqual(validate_ctc_alignment("12ب34567", 48), 12)

    def test_rejects_impossible_alignment(self):
        with self.assertRaisesRegex(ValueError, "too narrow"):
            validate_ctc_alignment("112233", 24)

    def test_rejects_invalid_dimensions(self):
        for width in (0, -1, True, 2.5):
            with self.subTest(width=width), self.assertRaises(ValueError):
                validate_ctc_alignment("123", width)


if __name__ == "__main__":
    unittest.main()
