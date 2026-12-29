package ir.six26.iranplatereader

/**
 * Suppresses one-frame OCR mistakes by requiring the same candidate in
 * several recent camera frames. This does not prove that a plate is genuine.
 */
class PlateResultStabilizer(
    private val windowSize: Int = 5,
    private val requiredMatches: Int = 3
) {
    private val recentFrames = mutableListOf<String?>()

    init {
        require(windowSize > 0) { "windowSize must be positive" }
        require(requiredMatches in 1..windowSize) {
            "requiredMatches must be between 1 and windowSize"
        }
    }

    @Synchronized
    fun addFrame(candidates: List<String>): String? {
        val candidate = candidates.firstOrNull()
        recentFrames.add(candidate)
        if (recentFrames.size > windowSize) recentFrames.removeAt(0)

        if (candidate == null) return null
        val matches = recentFrames.count { it == candidate }
        return candidate.takeIf { matches >= requiredMatches }
    }

    @Synchronized
    fun reset() {
        recentFrames.clear()
    }
}
