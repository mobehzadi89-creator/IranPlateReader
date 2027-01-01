package ir.six26.iranplatereader

/**
 * A plate rectangle in normalized image coordinates.
 *
 * Coordinates are fractions of the source image dimensions, not pixels.
 * The origin is the top-left corner; right and bottom are exclusive edges.
 */
data class NormalizedPlateBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    init {
        require(left.isFinite() && top.isFinite() && right.isFinite() && bottom.isFinite()) {
            "Plate box coordinates must be finite"
        }
        require(left >= 0f && top >= 0f && right <= 1f && bottom <= 1f) {
            "Plate box coordinates must be within [0, 1]"
        }
        require(right > left && bottom > top) {
            "Plate box must have positive width and height"
        }
    }

    val width: Float get() = right - left
    val height: Float get() = bottom - top
    val centerX: Float get() = (left + right) / 2f
    val centerY: Float get() = (top + bottom) / 2f
}

/** One detector hypothesis. Confidence is a probability-like score in [0, 1]. */
data class PlateDetection(
    val box: NormalizedPlateBox,
    val confidence: Float,
    val classLabel: String = "iranian_license_plate"
) {
    init {
        require(confidence.isFinite() && confidence in 0f..1f) {
            "Detection confidence must be finite and within [0, 1]"
        }
        require(classLabel.isNotBlank()) { "Detection class label must not be blank" }
    }
}

/**
 * Replaceable boundary for a future trained plate detector.
 *
 * Implementations receive the source image in the caller's chosen representation
 * and return normalized plate boxes. No detector weights or inference are bundled
 * by this interface; callers must not treat an empty implementation as detection.
 */
interface IranianPlateDetector<T> {
    fun detect(image: T): List<PlateDetection>
}
