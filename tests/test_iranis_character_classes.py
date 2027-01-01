import unittest
from tools.iranis_character_classes import IRANIS_CLASS_TO_LABEL, validate_iranis_class_dirs

class IranisClassMappingTests(unittest.TestCase):
    def test_mapping_has_28_source_classes(self):
        self.assertEqual(len(IRANIS_CLASS_TO_LABEL), 28)
        self.assertEqual(IRANIS_CLASS_TO_LABEL["A"], "ا")
        self.assertEqual(IRANIS_CLASS_TO_LABEL["PuV"], "ع")
        self.assertEqual(IRANIS_CLASS_TO_LABEL["Taxi"], "ت")
        self.assertEqual(IRANIS_CLASS_TO_LABEL["PwD"], "<PWD>")

    def test_all_expected_folders_required(self):
        self.assertTrue(validate_iranis_class_dirs(IRANIS_CLASS_TO_LABEL))

    def test_missing_folder_rejected(self):
        with self.assertRaises(ValueError):
            validate_iranis_class_dirs(set(IRANIS_CLASS_TO_LABEL) - {"PwD"})

    def test_unknown_folder_rejected(self):
        with self.assertRaises(ValueError):
            validate_iranis_class_dirs(set(IRANIS_CLASS_TO_LABEL) | {"Unknown"})
