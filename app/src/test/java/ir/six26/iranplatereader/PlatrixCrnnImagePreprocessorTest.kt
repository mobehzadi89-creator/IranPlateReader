package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PlatrixCrnnImagePreprocessorTest {
    @Test
    fun returnsNormalizedCrnnTensorForSmallRgbCrop() {
        val pixels = IntArray(80 * 24) { index ->
            if ((index / 80 + index % 80) % 2 == 0) 0xffffffff.toInt() else 0xff202020.toInt()
        }
        val output = PlatrixCrnnImagePreprocessor.toModelInput(pixels, 80, 24)
        assertEquals(128 * 32, output.size)
        assertTrue(output.all { it.isFinite() && it in 0f..1f })
    }

    @Test
    fun rejectsPixelCountMismatch() {
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            PlatrixCrnnImagePreprocessor.toModelInput(intArrayOf(0xff000000.toInt()), 2, 2)
        }
    }

    @Test
    fun blankPlateRemainsAValidTensor() {
        val output = PlatrixCrnnImagePreprocessor.toModelInput(
            IntArray(160 * 50) { 0xff808080.toInt() }, 160, 50
        )
        assertEquals(4096, output.size)
        assertTrue(output.all { it.isFinite() && it in 0f..1f })
    }
}
