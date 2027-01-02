package ir.six26.iranplatereader

import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Kotlin port of Platrix platrix.preprocessing.prep_crnn().
 *
 * Order and parameters mirror the training/serving preprocessing:
 * grayscale -> upscale to 40px if shorter -> bilateral(5,45,45) ->
 * CLAHE(2.0,8x8) -> unsharp(Gaussian sigma 1.0, weights 1.4/-0.4) ->
 * INTER_AREA resize to 128x32 -> float normalization is done by caller.
 *
 * CLAHE uses OpenCV-style tile histograms and bilinear interpolation. Cubic
 * enlargement uses a Catmull-Rom kernel as a close CPU-only equivalent.
 */
object PlatrixCrnnImagePreprocessor {
    const val OUTPUT_WIDTH = 128
    const val OUTPUT_HEIGHT = 32
    private const val UPSCALE_MIN_HEIGHT = 40

    fun toModelInput(argbPixels: IntArray, sourceWidth: Int, sourceHeight: Int): FloatArray {
        require(sourceWidth > 0 && sourceHeight > 0) { "Source dimensions must be positive" }
        val count = sourceWidth.toLong() * sourceHeight.toLong()
        require(count <= Int.MAX_VALUE && argbPixels.size.toLong() == count) {
            "Pixel count does not match source dimensions"
        }

        var gray = IntArray(argbPixels.size) { i ->
            val p = argbPixels[i]
            (0.299f * ((p ushr 16) and 255) +
                0.587f * ((p ushr 8) and 255) +
                0.114f * (p and 255)).roundToInt().coerceIn(0, 255)
        }
        var width = sourceWidth
        var height = sourceHeight

        if (height < UPSCALE_MIN_HEIGHT) {
            val scale = UPSCALE_MIN_HEIGHT.toFloat() / height
            val newWidth = max(1, (width * scale).toInt())
            gray = resizeCubic(gray, width, height, newWidth, UPSCALE_MIN_HEIGHT)
            width = newWidth
            height = UPSCALE_MIN_HEIGHT
        }

        gray = bilateral(gray, width, height)
        gray = clahe(gray, width, height, 2.0f, 8, 8)
        gray = unsharp(gray, width, height)

        val resized = resizeArea(gray, width, height, OUTPUT_WIDTH, OUTPUT_HEIGHT)
        return FloatArray(resized.size) { resized[it] / 255f }
    }

    private fun bilateral(src: IntArray, w: Int, h: Int): IntArray {
        val out = IntArray(src.size)
        val spatial = Array(5) { dy -> FloatArray(5) { dx ->
            exp(-((dx - 2) * (dx - 2) + (dy - 2) * (dy - 2)) / (2f * 45f * 45f))
        } }
        val colorDenom = 2f * 45f * 45f
        for (y in 0 until h) for (x in 0 until w) {
            val center = src[y * w + x]
            var sum = 0f
            var weights = 0f
            for (dy in -2..2) for (dx in -2..2) {
                val xx = (x + dx).coerceIn(0, w - 1)
                val yy = (y + dy).coerceIn(0, h - 1)
                val value = src[yy * w + xx]
                val diff = (value - center).toFloat()
                val weight = spatial[dy + 2][dx + 2] * exp(-(diff * diff) / colorDenom)
                sum += value * weight
                weights += weight
            }
            out[y * w + x] = if (weights > 0f) (sum / weights).roundToInt().coerceIn(0, 255) else center
        }
        return out
    }

    private fun clahe(src: IntArray, w: Int, h: Int, clipLimit: Float, tilesX: Int, tilesY: Int): IntArray {
        val tileW = (w + tilesX - 1) / tilesX
        val tileH = (h + tilesY - 1) / tilesY
        val maps = Array(tilesY) { ty -> Array(tilesX) { tx ->
            val x0 = tx * tileW
            val y0 = ty * tileH
            val x1 = min(w, x0 + tileW)
            val y1 = min(h, y0 + tileH)
            val hist = IntArray(256)
            for (y in y0 until y1) for (x in x0 until x1) hist[src[y * w + x]]++
            val area = max(1, (x1 - x0) * (y1 - y0))
            val limit = max(1, (clipLimit * area / 256f).toInt())
            var excess = 0
            for (i in hist.indices) if (hist[i] > limit) {
                excess += hist[i] - limit
                hist[i] = limit
            }
            val batch = excess / 256
            val residual = excess - batch * 256
            for (i in hist.indices) hist[i] += batch
            if (residual > 0) {
                val step = max(1, 256 / residual)
                var i = 0
                while (i < 256 && i / step < residual) { hist[i]++; i += step }
            }
            val lut = IntArray(256)
            var cumulative = 0
            for (i in 0..255) {
                cumulative += hist[i]
                lut[i] = (cumulative * 255f / area).roundToInt().coerceIn(0, 255)
            }
            lut
        } }
        val out = IntArray(src.size)
        for (y in 0 until h) for (x in 0 until w) {
            val gx = (x.toFloat() / tileW) - 0.5f
            val gy = (y.toFloat() / tileH) - 0.5f
            val x0 = floor(gx).toInt().coerceIn(0, tilesX - 1)
            val y0 = floor(gy).toInt().coerceIn(0, tilesY - 1)
            val x1 = min(tilesX - 1, x0 + 1)
            val y1 = min(tilesY - 1, y0 + 1)
            val fx = (gx - floor(gx)).coerceIn(0f, 1f)
            val fy = (gy - floor(gy)).coerceIn(0f, 1f)
            val v = src[y * w + x]
            val a = maps[y0][x0][v] * (1f - fx) + maps[y0][x1][v] * fx
            val b = maps[y1][x0][v] * (1f - fx) + maps[y1][x1][v] * fx
            out[y * w + x] = (a * (1f - fy) + b * fy).roundToInt().coerceIn(0, 255)
        }
        return out
    }

    private fun unsharp(src: IntArray, w: Int, h: Int): IntArray {
        val radius = 3
        val kernel = FloatArray(radius * 2 + 1) { i ->
            val x = (i - radius).toFloat()
            exp(-(x * x) / 2f)
        }
        val total = kernel.sum()
        for (i in kernel.indices) kernel[i] /= total
        val tmp = FloatArray(src.size)
        val blur = FloatArray(src.size)
        for (y in 0 until h) for (x in 0 until w) {
            var sum = 0f
            for (k in -radius..radius) sum += src[y * w + (x + k).coerceIn(0, w - 1)] * kernel[k + radius]
            tmp[y * w + x] = sum
        }
        for (y in 0 until h) for (x in 0 until w) {
            var sum = 0f
            for (k in -radius..radius) sum += tmp[(y + k).coerceIn(0, h - 1) * w + x] * kernel[k + radius]
            blur[y * w + x] = sum
        }
        return IntArray(src.size) { i ->
            (1.4f * src[i] - 0.4f * blur[i]).roundToInt().coerceIn(0, 255)
        }
    }

    private fun resizeCubic(src: IntArray, sw: Int, sh: Int, dw: Int, dh: Int): IntArray {
        val out = IntArray(dw * dh)
        for (y in 0 until dh) for (x in 0 until dw) {
            val sx = (x + 0.5f) * sw / dw - 0.5f
            val sy = (y + 0.5f) * sh / dh - 0.5f
            val ix = floor(sx).toInt()
            val iy = floor(sy).toInt()
            var value = 0f
            var weightSum = 0f
            for (m in -1..2) for (n in -1..2) {
                val weight = cubic(sx - (ix + n)) * cubic(sy - (iy + m))
                value += src[(iy + m).coerceIn(0, sh - 1) * sw + (ix + n).coerceIn(0, sw - 1)] * weight
                weightSum += weight
            }
            out[y * dw + x] = (value / weightSum).roundToInt().coerceIn(0, 255)
        }
        return out
    }

    private fun cubic(xValue: Float): Float {
        val x = kotlin.math.abs(xValue)
        return when {
            x <= 1f -> 1.5f * x * x * x - 2.5f * x * x + 1f
            x < 2f -> -0.5f * x * x * x + 2.5f * x * x - 4f * x + 2f
            else -> 0f
        }
    }

    private fun resizeArea(src: IntArray, sw: Int, sh: Int, dw: Int, dh: Int): IntArray {
        val out = IntArray(dw * dh)
        for (y in 0 until dh) {
            val y0 = y.toFloat() * sh / dh
            val y1 = (y + 1).toFloat() * sh / dh
            for (x in 0 until dw) {
                val x0 = x.toFloat() * sw / dw
                val x1 = (x + 1).toFloat() * sw / dw
                var sum = 0f
                var area = 0f
                for (sy in floor(y0).toInt() until kotlin.math.ceil(y1).toInt()) {
                    val wy = (min(y1, sy + 1f) - max(y0, sy.toFloat())).coerceAtLeast(0f)
                    for (sx in floor(x0).toInt() until kotlin.math.ceil(x1).toInt()) {
                        val wx = (min(x1, sx + 1f) - max(x0, sx.toFloat())).coerceAtLeast(0f)
                        val a = wx * wy
                        sum += src[sy.coerceIn(0, sh - 1) * sw + sx.coerceIn(0, sw - 1)] * a
                        area += a
                    }
                }
                out[y * dw + x] = if (area > 0f) (sum / area).roundToInt().coerceIn(0, 255) else 0
            }
        }
        return out
    }
}
