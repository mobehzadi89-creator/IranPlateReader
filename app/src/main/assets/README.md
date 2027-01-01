# Android model assets

The Android application does **not** currently bundle a trained ONNX model.
Do not add a placeholder or randomly initialized model under this directory.

## Character classifier contract

The optional single-character classifier in
`IranisCharacterClassifier.kt` expects the file:

`iranis-character-cnn.onnx`

The model contract is:

- Input tensor name: `character_image`
- Input shape: `[1, 1, 48, 32]` (NCHW)
- Input values: grayscale pixels normalized to `[0, 1]`
- Output tensor name: `class_logits`
- Output shape: `[1, 28]`
- Output class order: exactly the `CLASS_NAMES` list in
  `IranisCharacterClassifier.kt`

This is a **single-character classifier**, not a plate detector and not a
full-plate OCR model. It cannot be connected directly to camera frames until
a plate detector and a reliable character-cropping/segmentation pipeline are
available.

## Full-plate OCR

A future CTC model needs its own documented input dimensions, preprocessing,
output tensor shape, blank index, and exact label vocabulary. The current
`IranianPlateCtcAdapter` only decodes supplied CTC scores; it does not load
or run a model.

Only add model weights after verifying their provenance, license, preprocessing,
class/token order, and evaluation on held-out Iranian plate images.
