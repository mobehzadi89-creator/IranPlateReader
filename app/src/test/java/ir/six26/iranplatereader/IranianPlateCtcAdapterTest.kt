package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class IranianPlateCtcAdapterTest {
    private val labels = listOf("<blank>", "۱", "۲", "ب", "۳", "۴", "۵", "۶", "۷")

    private fun row(vararg active: Int): FloatArray =
        FloatArray(labels.size) { if (it in active) 1f else 0f }

    @Test
    fun decodesAndExtractsIranianPrivatePlateCandidate() {
        // Blank frames separate repeated digits in the CTC sequence.
        val frames = arrayOf(
            row(1), row(2), row(0), row(3), row(0),
            row(4), row(5), row(6), row(0), row(7), row(8)
        )
        val result = IranianPlateCtcAdapter.recognize(frames, labels, 0)

        assertEquals("12 ب 345 67", result.candidates.single())
        assertTrue(result.supportsPersianLetters)
        assertTrue(result.engineName.contains("inference model not bundled"))
    }

    @Test
    fun doesNotClaimPersianSupportForDigitOnlyVocabulary() {
        val digitLabels = listOf("<blank>", "1", "2")
        val result = IranianPlateCtcAdapter.recognize(
            arrayOf(floatArrayOf(0f, 1f, 0f)), digitLabels, 0
        )
        assertTrue(!result.supportsPersianLetters)
    }

    @Test
    fun returnsDecodedTextEvenWhenItDoesNotMatchPlatePattern() {
        val result = IranianPlateCtcAdapter.recognize(
            arrayOf(row(1), row(2)),
            labels,
            0
        )
        assertEquals("12", result.normalizedText)
        assertTrue(result.candidates.isEmpty())
    }
}
