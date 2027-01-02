package ir.six26.iranplatereader

/**
 * Platrix CRNN image preparation.
 *
 * Input is an ARGB plate crop. Output is row-major grayscale [1,1,32,128]
 * normalized to [0,1], matching the public ONNX model card's tensor contract.
 * This is a deterministic bilinear resize; no undocumented enhancement is applied.
 */
object PlatrixCtcImagePreprocessor {
    const val INPUT_WIDTH = PlatrixCtcModelContract.INPUT_WIDTH
    const val INPUT_HEIGHT = PlatrixCtcModelContract.INPUT_HEIGHT

    fun toModelInput(argbPixels: IntArray, sourceWidth: Int, sourceHeight: Int): FloatArray {
        require(sourceWidth > 0 && sourceHeight > 0) { "Source dimensions must be positive" }
        val sourceCount = sourceWidth.toLong() * sourceHeight.toLong()
        require(sourceCount <= Int.MAX_VALUE.toLong()) { "Source image is too large" }
        require(argbPixels.size.toLong() == sourceCount) {
            "Pixel count does not match source dimensions"
        }

        val output = FloatArray(INPUT_WIDTH * INPUT_HEIGHT)
        for (y in 0 until INPUT_HEIGHT) {
            val sourceY = ((y + 0.5f) * sourceHeight / INPUT_HEIGHT - 0.5f)
                .coerceIn(0f, (sourceHeight - 1).toFloat())
            val y0 = sourceY.toInt()
            val y1 = (y0 + 1).coerceAtMost(sourceHeight - 1)
            val fy = sourceY - y0

            for (x in 0 until INPUT_WIDTH) {
                val sourceX = ((x + 0.5f) * sourceWidth / INPUT_WIDTH - 0.5f)
                    .coerceIn(0f, (sourceWidth - 1).toFloat())
                val x0 = sourceX.toInt()
                val x1 = (x0 + 1).coerceAtMost(sourceWidth - 1)
                val fx = sourceX - x0

                val p00 = argbPixels[y0 * sourceWidth + x0]
                val p10 = argbPixels[y0 * sourceWidth + x1]
                val p01 = argbPixels[y1 * sourceWidth + x0]
                val p11 = argbPixels[y1 * sourceWidth + x1]

                val red = interpolate(channel(p00, 16), channel(p10, 16),
                    channel(p01, 16), channel(p11, 16), fx, fy)
                val green = interpolate(channel(p00, 8), channel(p10, 8),
                    channel(p01, 8), channel(p11, 8), fx, fy)
                val blue = interpolate(channel(p00, 0), channel(p10, 0),
                    channel(p01, 0), channel(p11, 0), fx, fy)
                val gray = 0.299f * red + 0.587f * green + 0.114f * blue
                output[y * INPUT_WIDTH + x] = (gray / 255f).coerceIn(0f, 1f)
            }
        }
        return output
    }

    private fun channel(pixel: Int, shift: Int): Float = ((pixel ushr shift) and 0xff).toFloat()

    private fun interpolate(
        topLeft: Float, topRight: Float, bottomLeft: Float, bottomRight: Float,
        fx: Float, fy: Float
    ): Float {
        val top = topLeft + (topRight - topLeft) * fx
        val bottom = bottomLeft + (bottomRight - bottomLeft) * fx
        return top + (bottom - top) * fy
    }
}
