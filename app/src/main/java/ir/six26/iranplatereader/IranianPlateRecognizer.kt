package ir.six26.iranplatereader

/**
 * Output from a recognition backend. The backend name and Persian-letter capability
 * are exposed so the UI/reporting cannot silently present the Latin baseline as
 * a complete Iranian plate reader.
 */
data class PlateRecognitionResult(
    val normalizedText: String,
    val candidates: List<String>,
    val engineName: String,
    val supportsPersianLetters: Boolean
)

/**
 * Replaceable boundary for a future plate-specific model.
 *
 * The current implementation accepts OCR text only. A trained Iranian plate model
 * should implement a frame/image-based backend and return plate candidates directly.
 */
interface IranianPlateRecognizer {
    fun analyzeOcrText(text: String): PlateRecognitionResult
}

/** Temporary adapter for the existing ML Kit Latin OCR output. */
class LatinOcrBaselineRecognizer : IranianPlateRecognizer {
    override fun analyzeOcrText(text: String): PlateRecognitionResult =
        PlateRecognitionResult(
            normalizedText = PlateTextNormalizer.normalize(text),
            candidates = IranianPlateParser.findCandidates(text),
            engineName = "ML Kit Latin baseline",
            supportsPersianLetters = false
        )
}
