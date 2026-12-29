# IranPlateReader

Android prototype for live Iranian vehicle-plate reading.

## Implemented foundation
- CameraX live camera preview and continuous frame analysis.
- On-device ML Kit Latin text-recognition baseline.
- Persian/Arabic digit normalization.
- Initial common Iranian private-vehicle plate-format parser.
- Multi-frame result stabilization (candidate must recur in 3 of the latest 5 analyzed frames; multiple candidates per frame are retained).
- Tap-to-focus camera control for focusing on a plate area.
- Optional torch/flashlight toggle when the device camera supports flash.
- Latest-frame-only analysis to avoid a growing frame queue on mid-range phones.
- GitHub Actions workflow for unit tests and debug APK builds.

## Important recognition limitation
ML Kit's configured Latin recognizer does not provide Persian/Arabic plate-letter recognition. The current parser can filter a candidate only if OCR has already produced the Persian letter correctly. It is not a dedicated Iranian plate recognizer, and the current camera pipeline is not expected to read every Iranian plate reliably. A trained plate-region detector and character recognizer are still required.

## Next milestones
1. Add Iranian plate-region detection so OCR runs on the plate crop, not the full camera frame.
2. Train/integrate a plate-specific recognizer for Iranian digits, letters, and plate layouts.
3. Improve tracking and temporal voting for moving vehicles and camera shake.
4. Validate with representative real-world images/videos and on a Samsung Galaxy A31.

## Build
Open in Android Studio with JDK 17 and Android Gradle Plugin 8.6.1, sync Gradle, then run on a physical Android phone. GitHub Actions also runs unit tests and builds a debug APK on pushes and pull requests to `main`.

## Accuracy note
This is an early prototype, not a complete or validated Iranian ANPR solution. No accuracy or real-time performance claim is made until it has been tested on representative Iranian plate footage and the target device.
