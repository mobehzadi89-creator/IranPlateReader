package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CharacterImagePreprocessorTest {
    @Test
    fun convertsBlackAndWhitePixelsToNormalizedGrayscale() {
        val result = CharacterImagePreprocessor.toNormalizedGrayscale(
            intArrayOf(0xff000000.toInt(), 0xffffffff.toInt()),
            width = 2,
            height = 1
        )

        assertEquals(0f, result[0], 0f)
        assertEquals(1f, result[1], 0f)
    }

    @Test
    fun convertsPrimaryColorsUsingDocumentedLuminanceWeights() {
        val result = CharacterImagePreprocessor.toNormalizedGrayscale(
            intArrayOf(0xffff0000.toInt(), 0xff00ff00.toInt(), 0xff0000ff.toInt()),
            width = 3,
            height = 1
        )

        assertEquals(0.299f, result[0], 0.0001f)
        assertEquals(0.587f, result[1], 0.0001f)
        assertEquals(0.114f, result[2], 0.0001f)
    }

    @Test
    fun outputIsFiniteAndWithinUnitRange() {
        val result = CharacterImagePreprocessor.toNormalizedGrayscale(
            intArrayOf(0xff123456.toInt(), 0xffabcdef.toInt()),
            width = 2,
            height = 1
        )

        assertTrue(result.all { it.isFinite() && it in 0f..1f })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMismatchedPixelCount() {
        CharacterImagePreprocessor.toNormalizedGrayscale(intArrayOf(0), 2, 2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsInvalidDimensions() {
        CharacterImagePreprocessor.toNormalizedGrayscale(intArrayOf(), 0, 1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsDimensionsWhosePixelCountOverflowsInt() {
        CharacterImagePreprocessor.toNormalizedGrayscale(
            intArrayOf(),
            width = 65_536,
            height = 65_536
        )
    }
}
