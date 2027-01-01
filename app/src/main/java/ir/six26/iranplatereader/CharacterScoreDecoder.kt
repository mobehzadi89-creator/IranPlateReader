package ir.six26.iranplatereader

/**
 * Validates and decodes one classifier output row using stable softmax.
 * Kept independent of Android/ONNX so malformed model outputs can be unit-tested.
 */
object CharacterScoreDecoder {
    fun decode(
        scores: FloatArray,
        classNames: List<String>,
        classToLabel: Map<String, String>
    ): CharacterPrediction {
        require(classNames.isNotEmpty()) { "Classifier must define at least one class" }
        require(scores.size == classNames.size) {
            "Unexpected model output size: ${scores.size}; expected ${classNames.size}"
        }
        require(scores.all { it.isFinite() }) {
            "Model returned non-finite class scores"
        }
        require(classNames.distinct().size == classNames.size) {
            "Classifier class names must be unique"
        }

        val bestIndex = scores.indices.maxByOrNull { scores[it] }
            ?: error("Model returned no classes")
        val maxLogit = scores[bestIndex].toDouble()
        val exponentials = scores.map { kotlin.math.exp(it.toDouble() - maxLogit) }
        val total = exponentials.sum()
        require(total.isFinite() && total > 0.0) {
            "Model returned invalid probability scores"
        }

        val className = classNames[bestIndex]
        val label = classToLabel[className]
            ?: throw IllegalArgumentException("No label mapping for model class '$className'")
        return CharacterPrediction(
            label = label,
            confidence = (exponentials[bestIndex] / total).toFloat(),
            sourceClass = className
        )
    }
}
