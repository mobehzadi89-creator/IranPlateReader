package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class PlateCtcDecoderTest {
    private val labels = listOf("<blank>", "1", "2", "ب")

    private fun row(index: Int): FloatArray =
        FloatArray(labels.size) { if (it == index) 1f else 0f }

    @Test
    fun collapsesRepeatsAndRemovesBlankSeparators() {
        val decoded = PlateCtcDecoder.decode(
            arrayOf(row(1), row(1), row(0), row(1), row(2), row(2), row(3)),
            labels,
            blankIndex = 0
        )
        assertEquals("112ب", decoded)
    }

    @Test
    fun emptyInputReturnsEmptyString() {
        assertEquals("", PlateCtcDecoder.decode(emptyArray(), labels, 0))
    }

    @Test
    fun rejectsMismatchedModelOutputWidth() {
        assertThrows(IllegalArgumentException::class.java) {
            PlateCtcDecoder.decode(arrayOf(floatArrayOf(0f, 1f)), labels, 0)
        }
    }

    @Test
    fun rejectsDuplicateLabels() {
        assertThrows(IllegalArgumentException::class.java) {
            PlateCtcDecoder.decode(arrayOf(floatArrayOf(0f, 1f)), listOf("<blank>", "1", "1"), 0)
        }
    }

    @Test
    fun rejectsMultiCharacterNonBlankLabels() {
        assertThrows(IllegalArgumentException::class.java) {
            PlateCtcDecoder.decode(arrayOf(floatArrayOf(0f, 1f)), listOf("<blank>", "12"), 0)
        }
    }

    @Test
    fun rejectsNonFiniteScores() {
        val invalid = row(1)
        invalid[2] = Float.NaN
        assertThrows(IllegalArgumentException::class.java) {
            PlateCtcDecoder.decode(arrayOf(invalid), labels, 0)
        }
    }
}
