"""Authoritative class mapping for the public Iranis character dataset.

Source folder names are taken from the dataset author's README. PwD is a
special plate symbol, not a Persian letter; it is kept as a distinct token.
"""
IRANIS_CLASS_TO_LABEL = {
    "0": "0", "1": "1", "2": "2", "3": "3", "4": "4",
    "5": "5", "6": "6", "7": "7", "8": "8", "9": "9",
    "A": "ا", "B": "ب", "P": "پ", "J": "ج", "H": "ه",
    "D": "د", "Sin": "س", "Sad": "ص", "T": "ط", "Gh": "ق",
    "L": "ل", "M": "م", "N": "ن", "V": "و", "Y": "ی",
    "PuV": "ع", "Taxi": "ت", "PwD": "<PWD>",
}

def validate_iranis_class_dirs(class_dirs):
    actual = set(class_dirs)
    expected = set(IRANIS_CLASS_TO_LABEL)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"Unexpected Iranis class folders; missing={missing}, extra={extra}")
    return True
