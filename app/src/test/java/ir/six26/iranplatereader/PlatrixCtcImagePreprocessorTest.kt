package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PlatrixCtcImagePreprocessorTest {
    @Test
    fun producesTheExpectedFlattenedCrnnTensor() {
        val pixels = IntArray(4) { 0xffffffff.toInt() }
        val result = PlatrixCtcImagePreprocessor.toModelInput(pixels, 2, 2)
        assertEquals(PlatrixCtcModelContract.INPUT_WIDTH * PlatrixCtcModelContract.INPUT_HEIGHT, result.size)
        assertTrue(result.all { it == 1f })
    }

    @Test
    fun normalizesBlackPixelsToZero() {
        val result = PlatrixCtcImagePreprocessor.toModelInput(intArrayOf(0xff000000.toInt()), 1, 1)
        assertTrue(result.all { it == 0f })
    }

    @Test
    fun convertsColorPixelsToGrayscale() {
        val result = PlatrixCtcImagePreprocessor.toModelInput(intArrayOf(0xffff0000.toInt()), 1, 1)
        assertTrue(result.all { kotlin.math.abs(it - 0.299f) < 0.0001f })
    }

    @Test
    fun rejectsWrongPixelCount() {
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            PlatrixCtcImagePreprocessor.toModelInput(intArrayOf(0), 2, 2)
        }
    }

    @Test
    fun rejectsZeroDimensions() {
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            PlatrixCtcImagePreprocessor.toModelInput(intArrayOf(), 0, 1)
        }
    }
}
