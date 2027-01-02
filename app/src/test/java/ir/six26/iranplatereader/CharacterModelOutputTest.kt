package ir.six26.iranplatereader

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class CharacterModelOutputTest {
    @Test
    fun acceptsOneBatchWithExpectedClassCount() {
        val scores = floatArrayOf(0.1f, 0.2f, 0.7f)
        assertArrayEquals(scores, CharacterModelOutput.singleBatchLogits(arrayOf(scores), 3), 0f)
    }

    @Test
    fun rejectsMissingOrMultipleBatches() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterModelOutput.singleBatchLogits(emptyArray<FloatArray>(), 3)
        }
        assertThrows(IllegalArgumentException::class.java) {
            CharacterModelOutput.singleBatchLogits(arrayOf(floatArrayOf(1f), floatArrayOf(2f)), 1)
        }
    }

    @Test
    fun rejectsWrongOutputType() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterModelOutput.singleBatchLogits("not a tensor", 3)
        }
        assertThrows(IllegalArgumentException::class.java) {
            CharacterModelOutput.singleBatchLogits(arrayOf(arrayOf(1f, 2f)), 2)
        }
    }

    @Test
    fun rejectsWrongClassCountAndNonFiniteScores() {
        assertThrows(IllegalArgumentException::class.java) {
            CharacterModelOutput.singleBatchLogits(arrayOf(floatArrayOf(1f, 2f)), 3)
        }
        assertThrows(IllegalArgumentException::class.java) {
            CharacterModelOutput.singleBatchLogits(arrayOf(floatArrayOf(1f, Float.NaN)), 2)
        }
    }
}
