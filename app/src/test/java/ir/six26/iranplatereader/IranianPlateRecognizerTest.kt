package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Test

class IranianPlateRecognizerTest {
    @Test
    fun baselineReportsThatPersianLettersAreNotSupported() {
        val result = LatinOcrBaselineRecognizer().analyzeOcrText("12 B 345 67")

        assertEquals("ML Kit Latin baseline", result.engineName)
        assertFalse(result.supportsPersianLetters)
        assertEquals("12 B 345 67", result.normalizedText)
    }

    @Test
    fun baselineDoesNotInventPersianPlateCandidates() {
        val result = LatinOcrBaselineRecognizer().analyzeOcrText("12 B 345 67")

        assertEquals(emptyList<String>(), result.candidates)
    }

    @Test
    fun baselinePassesThroughCandidateOnlyWhenPersianLetterIsPresent() {
        val result = LatinOcrBaselineRecognizer().analyzeOcrText("۱۲ ب ۳۴۵ ۶۷")

        assertEquals(listOf("12 ب 345 67"), result.candidates)
        assertFalse(result.supportsPersianLetters)
    }
}
