package ir.six26.iranplatereader

import kotlin.math.roundToInt

data class PlatrixLetterboxTransform(
    val scale: Float,
    val padX: Float,
    val padY: Float,
    val resizedWidth: Int,
    val resizedHeight: Int
)

/**
 * Standard square YOLO letterbox input builder for Platrix plate_yolo.onnx.
 * Produces planar RGB float data [1,3,640,640] in [0,1] with 114 padding.
 */
object PlatrixYoloImagePreprocessor {
    const val INPUT_SIZE = 640
    private const val PAD_VALUE = 114f

    fun toModelInput(argbPixels: IntArray, sourceWidth: Int, sourceHeight: Int):
        Pair<FloatArray, PlatrixLetterboxTransform> {
        require(sourceWidth > 0 && sourceHeight > 0) { "Source dimensions must be positive" }
        val count = sourceWidth.toLong() * sourceHeight.toLong()
        require(count <= Int.MAX_VALUE.toLong() && argbPixels.size.toLong() == count) {
            "Pixel count does not match source dimensions"
        }

        val scale = minOf(INPUT_SIZE.toFloat() / sourceWidth, INPUT_SIZE.toFloat() / sourceHeight)
        val resizedWidth = (sourceWidth * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val resizedHeight = (sourceHeight * scale).roundToInt().coerceIn(1, INPUT_SIZE)
        val padX = kotlin.math.round((INPUT_SIZE - resizedWidth) / 2f - 0.1f)
        val padY = kotlin.math.round((INPUT_SIZE - resizedHeight) / 2f - 0.1f)
        val left = padX.toInt()
        val top = padY.toInt()
        val planeSize = INPUT_SIZE * INPUT_SIZE
        val tensor = FloatArray(planeSize * 3) { PAD_VALUE / 255f }

        for (y in 0 until resizedHeight) {
            val sy = ((y + 0.5f) * sourceHeight / resizedHeight - 0.5f)
                .coerceIn(0f, (sourceHeight - 1).toFloat())
            val y0 = sy.toInt()
            val y1 = (y0 + 1).coerceAtMost(sourceHeight - 1)
            val fy = sy - y0
            for (x in 0 until resizedWidth) {
                val sx = ((x + 0.5f) * sourceWidth / resizedWidth - 0.5f)
                    .coerceIn(0f, (sourceWidth - 1).toFloat())
                val x0 = sx.toInt()
                val x1 = (x0 + 1).coerceAtMost(sourceWidth - 1)
                val fx = sx - x0
                val p00 = argbPixels[y0 * sourceWidth + x0]
                val p10 = argbPixels[y0 * sourceWidth + x1]
                val p01 = argbPixels[y1 * sourceWidth + x0]
                val p11 = argbPixels[y1 * sourceWidth + x1]
                val offset = (top + y) * INPUT_SIZE + left + x
                tensor[offset] = interpolate(channel(p00,16), channel(p10,16), channel(p01,16), channel(p11,16), fx, fy) / 255f
                tensor[planeSize + offset] = interpolate(channel(p00,8), channel(p10,8), channel(p01,8), channel(p11,8), fx, fy) / 255f
                tensor[2 * planeSize + offset] = interpolate(channel(p00,0), channel(p10,0), channel(p01,0), channel(p11,0), fx, fy) / 255f
            }
        }
        return tensor to PlatrixLetterboxTransform(scale, padX, padY, resizedWidth, resizedHeight)
    }

    private fun channel(pixel: Int, shift: Int): Float = ((pixel ushr shift) and 0xff).toFloat()

    private fun interpolate(a: Float, b: Float, c: Float, d: Float, fx: Float, fy: Float): Float {
        val top = a + (b - a) * fx
        val bottom = c + (d - c) * fx
        return top + (bottom - top) * fy
    }
}
