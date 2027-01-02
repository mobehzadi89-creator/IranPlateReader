package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class PlatrixCtcModelContractTest {
    private fun row(index: Int): FloatArray =
        FloatArray(PlatrixCtcModelContract.OUTPUT_CLASS_COUNT) { if (it == index) 1f else 0f }

    @Test
    fun exposesExpectedPlatrixTensorAndVocabularyContract() {
        assertEquals(128, PlatrixCtcModelContract.INPUT_WIDTH)
        assertEquals(32, PlatrixCtcModelContract.INPUT_HEIGHT)
        assertEquals(31, PlatrixCtcModelContract.OUTPUT_TIME_STEPS)
        assertEquals(32, PlatrixCtcModelContract.labels.size)
        assertEquals(33, PlatrixCtcModelContract.OUTPUT_CLASS_COUNT)
        assertEquals(32, PlatrixCtcModelContract.BLANK_INDEX)
    }

    @Test
    fun decodesPersianWholePlateCharactersAndCollapsesCtcRepeats() {
        val decoded = PlatrixCtcModelContract.decode(
            arrayOf(row(1), row(1), row(32), row(10), row(11), row(11))
        )
        assertEquals("1اب", decoded)
    }

    @Test
    fun rejectsWrongOutputClassCount() {
        assertThrows(IllegalArgumentException::class.java) {
            PlatrixCtcModelContract.decode(arrayOf(FloatArray(32)))
        }
    }
}
