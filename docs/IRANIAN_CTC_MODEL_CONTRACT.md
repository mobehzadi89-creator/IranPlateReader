# Iranian plate CTC model contract

This document defines the boundary between a future trained OCR model and
`IranianPlateCtcAdapter`. It is a contract only: this repository does not yet
contain trained weights, a detector, or an image-to-tensor inference pipeline.

## Supported scope

The first model target is the common Iranian private-vehicle plate layout:

`two digits + one Persian letter + three digits + two digits`

Other Iranian plate categories require their own labeled examples and parser
rules. Non-Iranian plates are out of scope.

## Output tensor

The OCR model must receive a tightly cropped plate image and return CTC class
scores with logical shape:

`[time_steps, vocabulary_size]`

The Android adapter currently accepts that output as `Array<FloatArray>`.
Every time step must contain exactly one finite score per vocabulary entry.
Scores may be logits or probabilities; argmax decoding is used, so each row
must preserve the class ordering and must not be independently quantized in a
way that changes its maximum.

## Vocabulary

The model exporter must publish an ordered vocabulary alongside the model.
The Android runtime must use exactly that order. The vocabulary must include:

- One dedicated CTC blank token, with its exact index supplied as
  `blankIndex`.
- ASCII digits `0` through `9`, or a documented equivalent mapping.
- Persian letters used on Iranian plates, including category-specific letters
  only when supported by the training labels.

Each non-blank OCR class should represent one output character. Do not silently
reorder labels between training, export, and Android.

## Image preprocessing

The model package must document:

- Input width and height.
- RGB or grayscale channel order.
- Pixel range and normalization mean/scale.
- Whether the crop includes the full plate border or a margin.
- Expected orientation and any rotation handling.

Training and Android inference must use identical preprocessing.

## Dataset and evaluation

Use manually verified Iranian plate transcriptions. Keep images of the same
vehicle in a single split using the dataset's `vehicle_group_id` mechanism.
Do not use the plate number itself as a grouping identifier.

Report character error rate and exact full-plate accuracy separately for
validation and held-out test sets. Include results for blur, glare, low light,
oblique angles, and motion. Do not claim real-time or field accuracy from
synthetic decoder tests.

## Android integration gate

Before enabling this backend in the camera flow, all of the following are
required:

1. A versioned model file and matching ordered vocabulary.
2. A documented and tested image preprocessing implementation.
3. An on-device inference implementation with bounded memory and latency.
4. Tests using real, consented Iranian plate crops that verify decoding and
   normalization end to end.
5. A safe fallback to the current Latin OCR baseline when model loading or
   inference fails.

Until those requirements are met, the app must continue to state that the
Persian plate model is not bundled.
