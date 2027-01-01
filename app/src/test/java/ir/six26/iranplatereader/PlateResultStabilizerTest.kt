package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class PlateResultStabilizerTest {
    @Test
    fun candidateMustRepeatAcrossDistinctFrames() {
        val stabilizer = PlateResultStabilizer(windowSize = 5, requiredMatches = 3)

        assertNull(stabilizer.addFrame(listOf("12الف345")))
        assertNull(stabilizer.addFrame(listOf("12الف345")))
        assertEquals("12الف345", stabilizer.addFrame(listOf("12الف345")))
    }

    @Test
    fun duplicateCandidateWithinOneFrameCountsOnlyOnce() {
        val stabilizer = PlateResultStabilizer(windowSize = 5, requiredMatches = 3)

        assertNull(stabilizer.addFrame(listOf("12الف345", "12الف345")))
        assertNull(stabilizer.addFrame(emptyList()))
        assertNull(stabilizer.addFrame(emptyList()))
    }

    @Test
    fun resetClearsPreviousFrameEvidence() {
        val stabilizer = PlateResultStabilizer(windowSize = 5, requiredMatches = 3)

        stabilizer.addFrame(listOf("12الف345"))
        stabilizer.addFrame(listOf("12الف345"))
        stabilizer.reset()

        assertNull(stabilizer.addFrame(listOf("12الف345")))
        assertNull(stabilizer.addFrame(listOf("12الف345")))
    }

    @Test
    fun recentWindowExpiresOldCandidates() {
        val stabilizer = PlateResultStabilizer(windowSize = 3, requiredMatches = 3)

        stabilizer.addFrame(listOf("12الف345"))
        stabilizer.addFrame(emptyList())
        stabilizer.addFrame(emptyList())
        assertNull(stabilizer.addFrame(listOf("12الف345")))
    }
}
