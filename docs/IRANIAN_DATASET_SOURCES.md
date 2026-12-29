# Iranian plate dataset sources

This document records candidate public datasets for the Iranian-only plate reader. It is a source inventory and import plan; it does not mean the data has been downloaded, reviewed, or approved for commercial use.

## 1. IR-LPR — primary candidate

Source: https://github.com/mut-deep/IR-LPR

The project authors describe:
- 20,967 full vehicle images with plate and character detection annotations.
- 27,745 plate images intended for character recognition.
- Separate train, validation, and test downloads.
- The repository README links the archives through Google Drive.

Recommended use:
- Start with the plate-image archives for OCR crop preparation.
- Use the full-car images and their annotations for the plate detector.
- Preserve the dataset's original train/validation/test assignment. Do not merge the official test split into training.
- Inspect archive contents and annotation format before writing an importer; do not assume file names, label encodings, or directory structure. The repository now includes a privacy-safe structural inspector: `python3 tools/inspect_ir_lpr_archive.py /path/to/archive.zip --output archive-report.json` (or pass an extracted directory). It reports extension counts and annotation schema keys/types without printing filenames or plate values.

License and privacy:
- The IR-LPR GitHub repository currently displays GPL-3.0 among its detected licenses. Confirm the exact license file and dataset-specific terms with the maintainers before commercial use or redistribution; do not assume the code license automatically settles every dataset/image permission.
- Keep raw plate images private in this project. Do not commit identifiable plate photos or downloaded archives to this public repository.

## 2. Iranis — character-image supplement

Project page: https://alitourani.github.io/Iranis-dataset/
Source repository: https://github.com/alitourani/Iranis-dataset
Paper: https://arxiv.org/abs/2101.00295

The project reports 83,844 individual character/symbol images, including Persian plate letters, digits, and special symbols, collected from real-world plate imagery.

Recommended use:
- Use it as a supplementary character-classification/pretraining source after verifying its label mapping and archive layout.
- It is not a direct replacement for full plate crops with complete transcription strings. The current CTC trainer expects an image of a whole plate crop paired with its complete text label.
- Verify class names, Persian Unicode mapping, and special-symbol policy before mapping labels into this app's CTC vocabulary.

License:
- The dataset landing page and paper establish the dataset description, but the license/permission for the exact downloadable image archive must be checked with the maintainers before commercial use or redistribution.

## 3. Import workflow for this repository

1. Download archives manually from the dataset owners' official pages to a private local workspace.
2. Record source URL, download date, archive name, checksum, license/permission evidence, and any restrictions in a private dataset inventory.
3. Inspect the archive and annotation schema before adapting it. Never guess label-file formats.
4. Map only Iranian plate categories supported by this project. Exclude foreign plates and unrelated images.
5. Keep original official splits where supplied. If a new split is required, group by vehicle/source identity to prevent near-duplicate leakage.
6. Normalize Persian/Arabic digits and Arabic kaf/yeh using the repository's existing normalization tools, while preserving the original transcription for audit.
7. Manually inspect a sample of images and labels, then run the repository validators and dataset report.
8. Keep raw images and any real plate numbers out of Git history. Commit only importer code, documentation, tests, and non-identifying aggregate reports.

## 4. Compatibility with current training code

- `tools/train_iranian_ctc.py` trains on complete plate crops paired with complete plate-text labels.
- `tools/export_iranian_plate_crops.py` currently consumes this project's JSONL manifest with normalized plate bounding boxes.
- `tools/export_iranian_plate_detection.py` prepares full-frame detection data from that same manifest.
- Iranis individual-character crops need a separate classifier/pretraining path or conversion only if the original full-plate images and complete strings are also available. Do not feed isolated characters into the current CTC plate-sequence trainer as if they were complete plates.


## Verified IR-LPR archive sizes and download order

The sizes below were checked against the dataset owner's current README on 2026-12-29. They are the publisher's listed sizes, not independently verified downloaded-file sizes.

### Plate crops (best first download for OCR)
- Train: 187.3 MB — https://drive.google.com/file/d/1ubkg7E2vGEOqS4K_quwf9Vl-i8IVpklM/view?usp=sharing
- Validation: 25.9 MB — https://drive.google.com/file/d/1AL5Zsg2hDqcwF8ZmR0MJTbjgXIoE5W-I/view?usp=sharing
- Test: 53.8 MB — https://drive.google.com/file/d/1lLh_kxrHy1teUB2NguHVuOZwA5rjL5kx/view?usp=sharing
- Listed total: 267.0 MB.

### Full-car images (for detector, larger download)
- Train: 8.28 GB — https://drive.google.com/file/d/1XtZ-XQ8ImNFf40D-bFqTm0UVFqNKhbLi/view?usp=sharing
- Validation: 1.19 GB — https://drive.google.com/file/d/1hwz6X-Zp7JpJL35K6P3z7k6O_PTXhUcT/view?usp=sharing
- Test: 2.33 GB — https://drive.google.com/file/d/1pe4_HgXb9dctFGJXVNlyNcKSXZeht0lX/view?usp=sharing

### Plate + dummy plate (do not mix until labels are understood)
- Train: 677.5 MB — https://drive.google.com/file/d/1PBbW1I7Itdf83bH_p60vo3_jrGTS0yLM/view?usp=sharing
- Validation: 74.7 MB — https://drive.google.com/file/d/1yZYdSNYBPXOoT_QySlH2RVTQS0AySA1z/view?usp=sharing
- Test: 54.3 MB — https://drive.google.com/file/d/1HzZ5vgP5XsmbFCE-n8F70qlRRUtABIq6/view?usp=sharing

Recommended next action: obtain the 187.3 MB plate-crop training archive first, plus its 25.9 MB validation archive. Keep the official test archive untouched for final evaluation. Do not start training until the archive has been inspected, label format and character encoding are confirmed, and dataset permissions have been reviewed.


## Upstream repository and license check (2026-12-29)

The public IR-LPR GitHub repository root was inspected. It contains the README, a GPL-3.0 `LICENSE` file, and three illustrative JPEGs (car image, plate image, and plate-plus-dummy-plate image), but no annotation examples, archive manifests, or importer code were present in that root listing. The README points to the actual dataset archives on Google Drive.

Important distinction: the upstream `LICENSE` file is the GNU GPL version 3 text. Its presence does not, by itself, establish that every separately hosted image/archive is licensed for redistribution or commercial training. No separate dataset-specific license or permission statement was verified during this check. Treat dataset usage rights as unresolved until the authors confirm them.

The current training pipeline in this repository is not directly compatible with an unknown upstream archive layout: `train_iranian_ctc.py` expects already-cropped JPG files paired with same-stem UTF-8 TXT transcriptions in `train/` and `validation/` folders. The existing crop exporter instead expects a JSONL manifest with normalized full-frame bounding boxes and complete `plate_text` values. Since the archive contents and label encoding have not been inspected, no importer should be written by guessing these fields.


## Confirmed importer contract (checked 2026-12-29)

The repository's current crop exporter does not read the upstream IR-LPR archive directly. It accepts a UTF-8 JSONL manifest with one object per image and these required fields:

- `image`: relative image path under the dataset root (must not be absolute or contain `..`).
- `bbox`: four normalized numeric values in `[x, y, width, height]` order; the box must stay inside the image bounds.
- `plate_text`: non-empty complete plate transcription.
- `split`: exactly `train`, `validation`, or `test`.

The crop exporter writes JPG crops and matching UTF-8 TXT labels into split-specific folders. The CTC trainer then reads those JPG/TXT pairs and requires every label character to exist in its configured vocabulary. This confirms the target format only; it does not establish that the upstream IR-LPR archive uses these field names or encodings.

**Import blocker:** the official Google Drive archive has not yet been downloaded or inspected in this environment. Therefore no upstream-to-manifest field mapping has been implemented. Do not generate a manifest by guessing, and do not train on unverified labels.

## Current status

No external dataset archive has been downloaded or imported by this commit. No model has been trained from these sources. The next implementation step is to obtain one official IR-LPR archive privately, run the structural inspector, and then build a tested importer against the actual files and annotations. The inspector and its tests are committed; no archive has been downloaded by this workflow.
