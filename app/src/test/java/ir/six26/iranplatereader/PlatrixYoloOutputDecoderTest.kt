package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Test

class PlatrixYoloOutputDecoderTest {
    private fun output(vararg boxes: FloatArray): FloatArray {
        val n = boxes.size
        val result = FloatArray(n * 5)
        boxes.forEachIndexed { i, b ->
            result[i] = b[0]
            result[n + i] = b[1]
            result[2 * n + i] = b[2]
            result[3 * n + i] = b[3]
            result[4 * n + i] = b[4]
        }
        return result
    }

    @Test
    fun mapsLetterboxedCoordinatesBackToOriginalImage() {
        val result = PlatrixYoloOutputDecoder.decode(
            output(floatArrayOf(320f, 320f, 160f, 80f, 0.9f)),
            candidateCount = 1,
            sourceWidth = 640,
            sourceHeight = 480,
            scale = 1f,
            padX = 0f,
            padY = 80f,
            confidenceThreshold = 0.25f,
            iouThreshold = 0.45f
        )
        assertEquals(1, result.size)
        assertEquals(240f, result[0].left, 0.001f)
        assertEquals(200f, result[0].top, 0.001f)
        assertEquals(400f, result[0].right, 0.001f)
        assertEquals(280f, result[0].bottom, 0.001f)
    }

    @Test
    fun filtersLowConfidenceAndSuppressesOverlappingBoxes() {
        val result = PlatrixYoloOutputDecoder.decode(
            output(
                floatArrayOf(100f, 100f, 80f, 40f, 0.9f),
                floatArrayOf(102f, 101f, 80f, 40f, 0.8f),
                floatArrayOf(300f, 300f, 40f, 20f, 0.1f)
            ),
            candidateCount = 3,
            sourceWidth = 640,
            sourceHeight = 640,
            scale = 1f,
            padX = 0f,
            padY = 0f,
            confidenceThreshold = 0.25f,
            iouThreshold = 0.45f
        )
        assertEquals(1, result.size)
        assertEquals(0.9f, result[0].confidence, 0f)
    }

    @Test
    fun clipsBoxesToSourceImageBounds() {
        val result = PlatrixYoloOutputDecoder.decode(
            output(floatArrayOf(5f, 5f, 20f, 20f, 0.9f)),
            1, 10, 10, 1f, 0f, 0f, 0.2f, 0.5f
        )
        assertEquals(1, result.size)
        assertEquals(0f, result[0].left, 0f)
        assertEquals(0f, result[0].top, 0f)
        assertEquals(10f, result[0].right, 0f)
        assertEquals(10f, result[0].bottom, 0f)
    }

    @Test
    fun rejectsUnexpectedOutputShape() {
        assertThrows(IllegalArgumentException::class.java) {
            PlatrixYoloOutputDecoder.decode(FloatArray(4), 1, 10, 10, 1f, 0f, 0f, 0.2f, 0.5f)
        }
    }
}
