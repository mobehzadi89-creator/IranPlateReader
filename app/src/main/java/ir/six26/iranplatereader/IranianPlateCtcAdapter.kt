package ir.six26.iranplatereader

/**
 * Converts character scores from a future trained CTC model into normalized
 * Iranian plate candidates. This adapter does not provide model weights or
 * perform image detection/inference itself.
 */
object IranianPlateCtcAdapter {
    fun recognize(
        timeSteps: Array<FloatArray>,
        labels: List<String>,
        blankIndex: Int
    ): PlateRecognitionResult {
        val decoded = PlateCtcDecoder.decode(timeSteps, labels, blankIndex)
        val normalized = IranianPlateParser.normalizePlateText(decoded)
        return PlateRecognitionResult(
            normalizedText = normalized,
            candidates = IranianPlateParser.findCandidates(normalized),
            engineName = "Iranian CTC model adapter (model not bundled)",
            supportsPersianLetters = true
        )
    }
}
