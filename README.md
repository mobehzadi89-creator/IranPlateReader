# IranPlateReader

Android prototype for live Iranian vehicle-plate reading.

## Implemented foundation
- CameraX live camera preview and continuous frame analysis.
- On-device ML Kit Latin text-recognition baseline, now isolated behind a replaceable `IranianPlateRecognizer` interface.
- Recognition results explicitly report the engine name and whether Persian letters are supported; the app labels the current baseline as experimental instead of implying full plate recognition.
- Unit tests cover the recognizer adapter and verify that Latin-only OCR does not invent Persian plate candidates.
- Persian/Arabic digit normalization plus Arabic-to-Persian kaf/yeh normalization and common OCR separator handling before parsing.
- Parser unit tests for Arabic letter variants, separators, and prevention of accidental digit-group merging.
- Initial common Iranian private-vehicle plate-format parser.
- Multi-frame result stabilization (candidate must recur in 3 of the latest 5 analyzed frames; multiple candidates per frame are retained).
- Tap-to-focus camera control for focusing on a plate area.
- Optional torch/flashlight toggle when the device camera supports flash.
- Latest-frame-only analysis to avoid a growing frame queue on mid-range phones.
- GitHub Actions workflow for unit tests and debug APK builds.

## Important recognition limitation
ML Kit's configured Latin recognizer does not provide Persian/Arabic plate-letter recognition. The current parser can filter a candidate only if OCR has already produced the Persian letter correctly. It is not a dedicated Iranian plate recognizer, and the current camera pipeline is not expected to read every Iranian plate reliably. A trained plate-region detector and character recognizer are still required.

## Next milestones
1. Obtain a legally usable, labeled dataset of Iranian plates covering private, taxi, public, diplomatic, motorcycle, and other relevant layouts.
2. Train/integrate an on-device plate-region detector and a dedicated Persian/Iranian character recognizer behind the new recognizer boundary.
3. Run recognition on detected plate crops, then improve tracking and temporal voting for moving vehicles and camera shake.
4. Validate with representative real-world images/videos and on a Samsung Galaxy A31.


## Public Iranian plate dataset sources

Candidate datasets and the safe import workflow are documented in [docs/IRANIAN_DATASET_SOURCES.md](docs/IRANIAN_DATASET_SOURCES.md). IR-LPR is the primary candidate for complete plate crops and full-frame detection annotations; Iranis contains individual character images and needs a separate compatible use path. Dataset archives have not yet been downloaded or imported, and their exact usage terms must be verified before commercial use.

## Dataset requirements (Iranian plates only)
The project scope is Iranian-issued vehicle plates only; foreign plate formats are out of scope.

A Persian/Iranian character model cannot be trained from the current Latin OCR output. Before claiming Persian-letter recognition, collect a legally usable, consented dataset of Iranian plate images with exact character-level labels. Include varied lighting, distance, blur, camera angles, day/night, and the Iranian plate categories intended for release. Keep training, validation, and test vehicles separated so frames of the same vehicle do not leak across splits. Do not publish identifiable plate images in this repository; keep raw images private and add only anonymized metadata or synthetic examples.

Each annotation should identify the image, plate bounding box, plate category, and the exact normalized plate string. Verify labels manually with two-pass review. The model milestone remains blocked until this dataset exists and a trained on-device model is integrated and measured on a Samsung Galaxy A31.

## Dataset annotation validation
Keep raw Iranian plate photos private and place the labeled images in a local dataset directory. Create a UTF-8 JSONL manifest with one object per image:

```json
{"image":"images/sample.jpg","split":"train","plate_type":"private","bbox":[0.1,0.2,0.7,0.25],"plate_text":"12 ب 345 67"}
```

- `split`: `train`, `validation`, or `test`.
- `plate_type`: `private`, `taxi`, `public`, `diplomatic`, `military`, `motorcycle`, or `other_iranian`.
- `bbox`: normalized `[x, y, width, height]` within the original image.
- `plate_text`: manually verified transcription, preserving the Persian letter.

Run `python3 tools/validate_iranian_plate_dataset.py /path/to/annotations.jsonl --dataset-root /path/to/dataset`. This checks annotation structure and image paths only; it does not recognize plates or train a model.

## Export plate crops for training
After validating the manifest, install Pillow and export the annotated Iranian plate regions:

```bash
python3 -m pip install Pillow
python3 tools/validate_iranian_plate_dataset.py /path/to/annotations.jsonl --dataset-root /path/to/dataset
python3 tools/export_iranian_plate_crops.py /path/to/annotations.jsonl --dataset-root /path/to/dataset --output /path/to/plate-crops
```

The exporter preserves train/validation/test splits and writes a matching UTF-8 text label for each cropped plate. Inspect crops and labels manually before training. This is data preparation, not a trained OCR model.

## Split by vehicle before training
To prevent near-identical frames of the same car leaking into both training and evaluation, prepare a source JSONL in which every image has a stable pseudonymous `vehicle_group_id`. Never use the actual plate number as the group ID. Generate the split manifest with:

```bash
python3 tools/split_iranian_plate_dataset.py source.jsonl annotations.jsonl --train 0.8 --validation 0.1 --seed iran-plate-v1
python3 tools/validate_iranian_plate_dataset.py annotations.jsonl --dataset-root /path/to/dataset
python3 tools/export_iranian_plate_crops.py annotations.jsonl --dataset-root /path/to/dataset --output plate-crops
```

All images assigned to one vehicle group receive the same split. The split is deterministic for a fixed seed. Small datasets may not populate every split; add more distinct vehicles rather than splitting frames from one vehicle across sets.

## Build
Open in Android Studio with JDK 17 and Android Gradle Plugin 8.6.1, sync Gradle, then run on a physical Android phone. GitHub Actions also runs unit tests and builds a debug APK on pushes and pull requests to `main`.

## Accuracy note
This is an early prototype, not a complete or validated Iranian ANPR solution. No accuracy or real-time performance claim is made until it has been tested on representative Iranian plate footage and the target device.

## Build a stable CTC vocabulary

After exporting and manually reviewing the plate crop labels, create the
ordered vocabulary metadata used by training and Android inference:

```bash
python3 tools/build_ctc_vocabulary.py /path/to/plate-crops --output /path/to/ctc-vocabulary.json
```

The builder normalizes Persian/Arabic digit variants and Arabic kaf/yeh,
rejects unsupported characters, and writes a deterministic vocabulary with
the CTC blank token at index 0. Keep this exact JSON with the trained model;
the runtime must not independently rebuild or reorder its labels. This step
creates vocabulary metadata only and does not train a model.

## Evaluate OCR predictions

When a model produces predictions for held-out annotated crops, save one JSON
object per line with `split`, `plate_type`, `plate_text`, and `prediction`.
Then calculate character error rate (CER) and exact full-plate accuracy:

```bash
python3 tools/evaluate_iranian_ocr.py predictions.jsonl --output evaluation-report.json
```

The report separates validation and test metrics, and also groups results by
Iranian plate category. Normalize-only differences such as Persian versus
Arabic digits do not count as OCR errors. Use the held-out test split only for
final reporting; do not tune the model against test results. This tool evaluates
provided text predictions and does not run OCR.

## Inspect dataset balance before training

Review sample counts by split and Iranian plate category, plus character
coverage in each split:

```bash
python3 tools/report_iranian_dataset.py annotations.jsonl --output dataset-report.json
```

Use the report to spot missing character classes or categories before training.
A character absent from a split cannot be meaningfully evaluated there. The
tool reports manifest statistics only; it does not infer labels or balance
the dataset automatically.

## Prepare indexed CTC training records

After building the vocabulary, create a JSONL manifest that maps each
reviewed crop and transcription to the exact vocabulary indices:

```bash
python3 tools/build_ctc_training_manifest.py /path/to/plate-crops \
  --vocabulary /path/to/ctc-vocabulary.json \
  --output /path/to/ctc-training.jsonl
```

The output contains image paths relative to the crop directory, the split,
normalized text, and character indices. It fails if a crop is missing its
matching JPG or if a label contains a character absent from the vocabulary.
This prepares inputs for a future trainer; it does not train or export model
weights.


## Train the first Iranian plate crop OCR baseline

The repository now includes a PyTorch CNN-BiLSTM-CTC training script for the
reviewed plate crops. It trains a recognizer on already-cropped plate images;
it does **not** locate plates in full camera frames, export TFLite, or enable
the model in Android.

Install the optional training dependencies in a Python environment with a
supported PyTorch build:

```bash
python3 -m pip install torch Pillow
python3 tools/train_iranian_ctc.py plate-crops \
  --vocabulary ctc-vocabulary.json \
  --output checkpoints/iranian-plate-ctc.pt \
  --epochs 30 --batch-size 16
```

The crop directory must contain `train/` and `validation/` subdirectories
with matching JPG/TXT pairs. A `test/` directory is evaluated once after
training and is never used for selecting checkpoints. The best checkpoint is
selected by validation CER and stores the exact vocabulary ordering and
preprocessing dimensions. Review the crop labels and dataset split before
training. Small or unrepresentative datasets can produce a model that does not
generalize; no accuracy claim is made by this script.


## Prepare full-frame plate detector data (YOLO format)

The crop OCR trainer above needs plate crops. For locating plates in complete
camera frames, export the annotated bounding boxes separately:

```bash
python3 tools/export_iranian_plate_detection.py annotations.jsonl \
  --dataset-root /path/to/dataset \
  --output /path/to/iranian-plate-detector
```

This creates `images/{train,validation,test}`, matching YOLO label files under
`labels/{split}`, and a `data.yaml` with stable class IDs for the seven
Iranian plate categories. Bounding boxes are converted from normalized
`[x,y,width,height]` to YOLO `class center_x center_y width height` format.
This step only prepares detector data; it does not train a detector or add
plate detection to the Android camera pipeline.

The CTC trainer also checks that every resized crop provides enough output time steps for its label (including extra frames required by adjacent repeated characters). Crops that cannot satisfy the CTC alignment constraint are rejected with a clear error instead of silently contributing a zeroed loss.
\n\n### OCR training augmentation\n\nTraining crops now receive conservative, label-preserving appearance augmentation: brightness/contrast changes, occasional desaturation, mild blur, and JPEG recompression. Validation and held-out test crops are never augmented. No geometric warp is applied, so the transcription and character order remain unchanged. The augmentation is reproducible when the training seed is fixed.\n