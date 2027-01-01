package ir.six26.iranplatereader

/**
 * Converts ARGB pixels from a resized character bitmap to row-major,
 * single-channel grayscale floats in [0, 1].
 *
 * This helper intentionally contains no Android or ONNX dependencies so its
 * input contract and normalization can be verified with local unit tests.
 */
object CharacterImagePreprocessor {
    fun toNormalizedGrayscale(argbPixels: IntArray, width: Int, height: Int): FloatArray {
        require(width > 0 && height > 0) { "Image dimensions must be positive" }
        val expectedPixelCount = width.toLong() * height.toLong()
        require(expectedPixelCount <= Int.MAX_VALUE.toLong()) {
            "Image dimensions exceed the supported pixel count"
        }
        require(argbPixels.size.toLong() == expectedPixelCount) {
            "Pixel count ${argbPixels.size} does not match image dimensions ${width}x${height}"
        }

        return FloatArray(argbPixels.size) { index ->
            val pixel = argbPixels[index]
            val red = (pixel ushr 16) and 0xff
            val green = (pixel ushr 8) and 0xff
            val blue = pixel and 0xff
            (0.299f * red + 0.587f * green + 0.114f * blue) / 255f
        }
    }
}
