package ir.six26.iranplatereader

/**
 * Greedy CTC decoder for frame-by-frame character scores produced by a future
 * on-device Iranian plate OCR model.
 *
 * Each row contains class scores for one time step. labels[index] maps a class
 * to its output token; blankIndex is the CTC blank class.
 */
object PlateCtcDecoder {
    fun decode(
        timeSteps: Array<FloatArray>,
        labels: List<String>,
        blankIndex: Int
    ): String {
        require(labels.isNotEmpty()) { "labels must not be empty" }
        require(blankIndex in labels.indices) { "blankIndex is outside labels" }
        require(labels.distinct().size == labels.size) { "labels must be unique" }
        labels.forEachIndexed { index, token ->
            if (index != blankIndex) {
                require(token.codePointCount(0, token.length) == 1) {
                    "non-blank label at index $index must contain exactly one character"
                }
            }
        }
        if (timeSteps.isEmpty()) return ""

        val output = StringBuilder()
        var previousIndex = blankIndex

        for ((timeIndex, scores) in timeSteps.withIndex()) {
            require(scores.size == labels.size) {
                "time step $timeIndex has ${scores.size} scores; expected ${labels.size}"
            }
            require(scores.all { it.isFinite() }) {
                "time step $timeIndex contains a non-finite score"
            }

            val bestIndex = scores.indices.maxByOrNull { scores[it] }!!
            if (bestIndex != blankIndex && bestIndex != previousIndex) {
                output.append(labels[bestIndex])
            }
            previousIndex = bestIndex
        }
        return output.toString()
    }
}
