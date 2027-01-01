package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class IranisCharacterClassifierTest {
    @Test
    fun outputOrderMatchesTheTrainedModelContract() {
        assertEquals(28, IranisCharacterClassifier.CLASS_NAMES.size)
        assertEquals("A", IranisCharacterClassifier.CLASS_NAMES[10])
        assertEquals("PwD", IranisCharacterClassifier.CLASS_NAMES[21])
        assertEquals("Y", IranisCharacterClassifier.CLASS_NAMES.last())
    }

    @Test
    fun everyModelClassHasOnePersianOrNumericLabel() {
        assertEquals(
            IranisCharacterClassifier.CLASS_NAMES.toSet(),
            IranisCharacterClassifier.CLASS_TO_LABEL.keys
        )
        assertEquals("ب", IranisCharacterClassifier.CLASS_TO_LABEL["B"])
        assertEquals("پ", IranisCharacterClassifier.CLASS_TO_LABEL["P"])
        assertEquals("ت", IranisCharacterClassifier.CLASS_TO_LABEL["Taxi"])
        assertEquals("<PWD>", IranisCharacterClassifier.CLASS_TO_LABEL["PwD"])
        assertTrue(IranisCharacterClassifier.CLASS_TO_LABEL.values.contains("ی"))
    }
}
