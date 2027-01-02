package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PlatrixYoloImagePreprocessorTest {
    @Test
    fun createsPlanarRgb640SquareTensorAndLetterboxMetadata() {
        val (tensor, transform) = PlatrixYoloImagePreprocessor.toModelInput(
            intArrayOf(0xffff0000.toInt(), 0xffff0000.toInt()), 2, 1
        )
        val plane = 640 * 640
        assertEquals(plane * 3, tensor.size)
        assertEquals(320f, transform.scale, 0f)
        assertEquals(0f, transform.padX, 0f)
        assertEquals(160f, transform.padY, 0f)
        assertEquals(640, transform.resizedWidth)
        assertEquals(320, transform.resizedHeight)
        val center = 320 * 640 + 10
        assertEquals(1f, tensor[center], 0.0001f)
        assertEquals(0f, tensor[plane + center], 0.0001f)
        assertEquals(0f, tensor[2 * plane + center], 0.0001f)
    }

    @Test
    fun fillsLetterboxWithYoloPaddingValue() {
        val (tensor, _) = PlatrixYoloImagePreprocessor.toModelInput(
            intArrayOf(0xffffffff.toInt(), 0xffffffff.toInt()), 2, 1
        )
        val plane = 640 * 640
        assertEquals(114f / 255f, tensor[0], 0.0001f)
        assertEquals(1f, tensor[320 * 640 + 320], 0.0001f)
        assertEquals(114f / 255f, tensor[plane * 2 - 1], 0.0001f)
    }

    @Test
    fun usesIntegerTopPaddingForOddLetterboxRemainder() {
        val pixels = IntArray(640 * 479) { 0xff000000.toInt() }
        val (_, transform) = PlatrixYoloImagePreprocessor.toModelInput(pixels, 640, 479)
        assertEquals(80f, transform.padY, 0f)
        assertEquals(640, transform.resizedWidth)
        assertEquals(479, transform.resizedHeight)
    }

    @Test
    fun rejectsInvalidInput() {
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            PlatrixYoloImagePreprocessor.toModelInput(intArrayOf(), 0, 1)
        }
    }
}
