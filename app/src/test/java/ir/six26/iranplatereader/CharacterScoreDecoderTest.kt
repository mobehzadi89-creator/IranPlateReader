package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CharacterScoreDecoderTest {
    private val names = listOf("zero", "beh", "peh")
    private val labels = mapOf("zero" to "۰", "beh" to "ب", "peh" to "پ")

    @Test
    fun returnsHighestScoringClassAndPersianLabel() {
        val result = CharacterScoreDecoder.decode(
            floatArrayOf(-2f, 4f, 1f), names, labels
        )

        assertEquals("ب", result.label)
        assertEquals("beh", result.sourceClass)
        assertTrue(result.confidence > 0.9f)
        assertTrue(result.confidence <= 1f)
    }

    @Test
    fun handlesLargeLogitsWithoutOverflow() {
        val result = CharacterScoreDecoder.decode(
            floatArrayOf(10000f, 9999f, 9998f), names, labels
        )

        assertEquals("zero", result.sourceClass)
        assertTrue(result.confidence.isFinite())
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsWrongOutputSize() {
        CharacterScoreDecoder.decode(floatArrayOf(1f, 2f), names, labels)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNanScores() {
        CharacterScoreDecoder.decode(floatArrayOf(1f, Float.NaN, 2f), names, labels)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsInfiniteScores() {
        CharacterScoreDecoder.decode(floatArrayOf(1f, Float.POSITIVE_INFINITY, 2f), names, labels)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsDuplicateClassNames() {
        CharacterScoreDecoder.decode(
            floatArrayOf(1f, 2f, 3f),
            listOf("same", "same", "other"),
            mapOf("same" to "ب", "other" to "پ")
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMissingLabelMapping() {
        CharacterScoreDecoder.decode(floatArrayOf(1f, 2f, 3f), names, emptyMap())
    }
}
