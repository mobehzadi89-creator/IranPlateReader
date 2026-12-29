package ir.six26.iranplatereader

/**
 * Formatting filter for the common Iranian private-vehicle layout:
 * two digits, one Persian letter, three digits, two digits.
 *
 * This does not detect a plate in an image and does not validate all Iranian
 * plate categories. It only normalizes OCR text and extracts matching patterns.
 */
object IranianPlateParser {
    private val platePattern = Regex(
        "(?<![0-9])([0-9]{2})\\s*([اآبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی])\\s*([0-9]{3})\\s*([0-9]{2})(?![0-9])"
    )

    private val digitMap = mapOf(
        '۰' to '0', '۱' to '1', '۲' to '2', '۳' to '3', '۴' to '4',
        '۵' to '5', '۶' to '6', '۷' to '7', '۸' to '8', '۹' to '9',
        '٠' to '0', '١' to '1', '٢' to '2', '٣' to '3', '٤' to '4',
        '٥' to '5', '٦' to '6', '٧' to '7', '٨' to '8', '٩' to '9'
    )

    /**
     * Canonicalizes Arabic/Persian character variants and common OCR separators.
     * Punctuation is converted to spaces rather than deleted, preventing two
     * neighboring digit groups from accidentally merging.
     */
    fun normalizePlateText(input: String): String = buildString {
        input.forEach { original ->
            val mapped = when (original) {
                'ك' -> 'ک'
                'ي', 'ى' -> 'ی'
                '٫', '٬' -> ' '
                else -> digitMap[original] ?: original
            }
            when {
                mapped.isLetterOrDigit() -> append(mapped)
                mapped.isWhitespace() || mapped in "-–—|_./" -> append(' ')
            }
        }
    }.replace(Regex("\\s+"), " ").trim()

    fun findCandidates(ocrText: String): List<String> {
        val normalized = normalizePlateText(ocrText)
        return platePattern.findAll(normalized)
            .map { match ->
                "${match.groupValues[1]} ${match.groupValues[2]} ${match.groupValues[3]} ${match.groupValues[4]}"
            }
            .distinct()
            .toList()
    }
}
