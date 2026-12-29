package ir.six26.iranplatereader

/**
 * Suppresses one-frame OCR mistakes by requiring a candidate to recur across
 * several recent analyzed frames. Multiple candidates per frame are retained.
 * This does not prove that a plate is genuine.
 */
class PlateResultStabilizer(
    private val windowSize: Int = 5,
    private val requiredMatches: Int = 3
) {
    private val recentFrames = mutableListOf<Set<String>>()

    init {
        require(windowSize > 0) { "windowSize must be positive" }
        require(requiredMatches in 1..windowSize) {
            "requiredMatches must be between 1 and windowSize"
        }
    }

    @Synchronized
    fun addFrame(candidates: List<String>): String? {
        val frameCandidates = candidates
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .toSet()

        recentFrames.add(frameCandidates)
        if (recentFrames.size > windowSize) recentFrames.removeAt(0)

        return frameCandidates
            .asSequence()
            .map { candidate ->
                candidate to recentFrames.count { candidate in it }
            }
            .filter { (_, matches) -> matches >= requiredMatches }
            .maxByOrNull { (_, matches) -> matches }
            ?.first
    }

    @Synchronized
    fun reset() {
        recentFrames.clear()
    }
}
