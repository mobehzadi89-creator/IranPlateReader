package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Test

class PlateTextNormalizerTest {
    @Test
    fun convertsPersianAndArabicDigitsToAscii() {
        assertEquals("12 ب 345 67", PlateTextNormalizer.normalize("۱۲ ب ۳۴۵ ۶۷"))
        assertEquals("12 ب 345 67", PlateTextNormalizer.normalize("١٢ ب ٣٤٥ ٦٧"))
    }

    @Test
    fun canonicalizesArabicKafAndYeh() {
        assertEquals("12 ک 345 67", PlateTextNormalizer.normalize("۱۲ ك ۳۴۵ ۶۷"))
        assertEquals("12 ی 345 67", PlateTextNormalizer.normalize("۱۲ ى ۳۴۵ ۶۷"))
    }

    @Test
    fun turnsPunctuationIntoSeparatorsInsteadOfMergingGroups() {
        assertEquals("12 ب 345 67", PlateTextNormalizer.normalize("۱۲-ب-۳۴۵-۶۷"))
        assertEquals("12 345 67", PlateTextNormalizer.normalize("12.345.67"))
    }

    @Test
    fun collapsesWhitespaceAndRemovesUnsupportedSymbols() {
        assertEquals("12 ب 345 67", PlateTextNormalizer.normalize("  ۱۲   ب\n۳۴۵   ۶۷  "))
        assertEquals("12 ب 345 67", PlateTextNormalizer.normalize("۱۲ @ ب # ۳۴۵ ! ۶۷"))
    }
}
