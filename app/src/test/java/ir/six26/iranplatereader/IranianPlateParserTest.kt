package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class IranianPlateParserTest {
    @Test
    fun parsesPersianDigitsAndLetter() {
        assertEquals(
            listOf("12 ب 345 67"),
            IranianPlateParser.findCandidates("۱۲ ب ۳۴۵ ۶۷")
        )
    }

    @Test
    fun rejectsIncompletePlate() {
        assertEquals(emptyList<String>(), IranianPlateParser.findCandidates("۱۲ ب ۳۴۵"))
    }

    @Test
    fun normalizesArabicKafAndYeh() {
        assertEquals(
            listOf("12 ک 345 67"),
            IranianPlateParser.findCandidates("۱۲ ك ۳۴۵ ۶۷")
        )
    }

    @Test
    fun acceptsCommonSeparatorsBetweenPlateGroups() {
        assertEquals(
            listOf("12 ب 345 67"),
            IranianPlateParser.findCandidates("۱۲-ب-۳۴۵-۶۷")
        )
    }

    @Test
    fun doesNotMergeSeparatedDigitGroups() {
        assertEquals(
            emptyList<String>(),
            IranianPlateParser.findCandidates("12 345 67")
        )
    }

    @Test
    fun unsupportedPunctuationCannotJoinSeparateDigitsIntoAPlateNumber() {
        assertEquals(
            emptyList<String>(),
            IranianPlateParser.findCandidates("۱@۲ ب ۳۴۵ ۶۷")
        )
    }

    @Test
    fun stabilizesOnlyAfterRepeatedFrames() {
        val stabilizer = PlateResultStabilizer(windowSize = 5, requiredMatches = 3)
        val plate = "12 ب 345 67"

        assertNull(stabilizer.addFrame(listOf(plate)))
        assertNull(stabilizer.addFrame(emptyList()))
        assertNull(stabilizer.addFrame(listOf(plate)))
        assertEquals(plate, stabilizer.addFrame(listOf(plate)))
    }

    @Test
    fun oldResultsExpireFromWindow() {
        val stabilizer = PlateResultStabilizer(windowSize = 3, requiredMatches = 3)
        val plate = "12 ب 345 67"

        assertNull(stabilizer.addFrame(listOf(plate)))
        assertNull(stabilizer.addFrame(emptyList()))
        assertNull(stabilizer.addFrame(emptyList()))
        assertNull(stabilizer.addFrame(listOf(plate)))
    }
}
