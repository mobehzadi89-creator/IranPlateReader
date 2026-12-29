# IranPlateReader

Android prototype for live Iranian vehicle-plate reading.

## Implemented foundation
- CameraX live camera preview and continuous frame analysis.
- On-device ML Kit text recognition baseline.
- Persian/Arabic digit normalization.
- Latest-frame-only analysis to avoid a growing frame queue on mid-range phones.

## Next milestones
1. Add Iranian plate-region detection.
2. Train/integrate a plate-specific recognizer for all Iranian plate layouts and letters.
3. Add temporal voting across frames to stabilize readings while the phone or vehicle moves.
4. Validate on real videos and devices, including Samsung Galaxy A31.

## Build
Open in Android Studio with JDK 17 and Android Gradle Plugin 8.6.1, sync Gradle, then run on a physical Android phone.

## Accuracy note
This is not yet a complete or validated Iranian ANPR solution. The current ML Kit OCR is only a baseline and may miss or misread plates. A dedicated Iranian plate detector and recognizer are required for dependable results.
