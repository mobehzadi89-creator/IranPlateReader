package ir.six26.iranplatereader

/** A plate box mapped back to source-image pixel coordinates. */
data class PlatrixPlateBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val confidence: Float
)

/**
 * Decoder for Platrix's single-class YOLOv8 output [1,5,N]:
 * channel-major cx, cy, width, height, confidence.
 *
 * Coordinates are in the square letterboxed model-input space. The caller must
 * supply the exact resize scale and padding used during preprocessing.
 */
object PlatrixYoloOutputDecoder {
    fun decode(
        channelMajorOutput: FloatArray,
        candidateCount: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        scale: Float,
        padX: Float,
        padY: Float,
        confidenceThreshold: Float,
        iouThreshold: Float
    ): List<PlatrixPlateBox> {
        require(candidateCount > 0) { "candidateCount must be positive" }
        require(channelMajorOutput.size == candidateCount * 5) {
            "YOLO output must contain exactly 5 channels per candidate"
        }
        require(sourceWidth > 0 && sourceHeight > 0) { "Source dimensions must be positive" }
        require(scale.isFinite() && scale > 0f) { "scale must be finite and positive" }
        require(padX.isFinite() && padY.isFinite()) { "Padding must be finite" }
        require(confidenceThreshold.isFinite() && confidenceThreshold in 0f..1f)
        require(iouThreshold.isFinite() && iouThreshold in 0f..1f)
        require(channelMajorOutput.all { it.isFinite() }) { "YOLO output contains non-finite values" }

        val candidates = ArrayList<PlatrixPlateBox>()
        for (index in 0 until candidateCount) {
            val confidence = channelMajorOutput[4 * candidateCount + index]
            if (confidence < confidenceThreshold) continue

            val cx = channelMajorOutput[index]
            val cy = channelMajorOutput[candidateCount + index]
            val width = channelMajorOutput[2 * candidateCount + index]
            val height = channelMajorOutput[3 * candidateCount + index]
            if (width <= 0f || height <= 0f) continue

            val left = ((cx - width / 2f - padX) / scale).coerceIn(0f, sourceWidth.toFloat())
            val top = ((cy - height / 2f - padY) / scale).coerceIn(0f, sourceHeight.toFloat())
            val right = ((cx + width / 2f - padX) / scale).coerceIn(0f, sourceWidth.toFloat())
            val bottom = ((cy + height / 2f - padY) / scale).coerceIn(0f, sourceHeight.toFloat())
            if (right > left && bottom > top) {
                candidates += PlatrixPlateBox(left, top, right, bottom, confidence)
            }
        }

        val kept = ArrayList<PlatrixPlateBox>()
        for (candidate in candidates.sortedByDescending { it.confidence }) {
            if (kept.none { intersectionOverUnion(it, candidate) > iouThreshold }) {
                kept += candidate
            }
        }
        return kept
    }

    private fun intersectionOverUnion(a: PlatrixPlateBox, b: PlatrixPlateBox): Float {
        val left = maxOf(a.left, b.left)
        val top = maxOf(a.top, b.top)
        val right = minOf(a.right, b.right)
        val bottom = minOf(a.bottom, b.bottom)
        val intersection = maxOf(0f, right - left) * maxOf(0f, bottom - top)
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        val union = areaA + areaB - intersection
        return if (union > 0f) intersection / union else 0f
    }
}
