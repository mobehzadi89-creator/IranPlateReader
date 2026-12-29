import unittest

from tools.ctc_training_utils import minimum_ctc_timesteps, validate_ctc_alignment, validate_ctc_vocabulary


class CtcTrainingUtilsTests(unittest.TestCase):
    def test_repeated_adjacent_characters_need_extra_frame(self):
        self.assertEqual(minimum_ctc_timesteps("122233"), 9)

    def test_accepts_sufficient_width(self):
        self.assertEqual(validate_ctc_alignment("12ب34567", 48), 12)

    def test_rejects_impossible_alignment(self):
        with self.assertRaisesRegex(ValueError, "too narrow"):
            validate_ctc_alignment("112233", 24)

    def test_rejects_invalid_dimensions(self):
        for width in (0, -1, True, 2.5):
            with self.subTest(width=width), self.assertRaises(ValueError):
                validate_ctc_alignment("123", width)


    def test_accepts_single_codepoint_vocabulary(self):
        validate_ctc_vocabulary(["<blank>", "0", "1", "ب"])

    def test_rejects_duplicate_vocabulary_entries(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_ctc_vocabulary(["<blank>", "0", "0"])

    def test_rejects_multi_character_nonblank_label(self):
        with self.assertRaisesRegex(ValueError, "one Unicode code point"):
            validate_ctc_vocabulary(["<blank>", "12", "ب"])

    def test_rejects_blank_token_outside_first_position(self):
        with self.assertRaisesRegex(ValueError, "index 0"):
            validate_ctc_vocabulary(["0", "<blank>", "ب"])


if __name__ == "__main__":
    unittest.main()
