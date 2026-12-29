package ir.six26.iranplatereader

/**
 * Extracts the common Iranian private-vehicle plate pattern from OCR text.
 * Expected order: two digits, one Persian letter, three digits, two digits.
 *
 * This is a formatting filter, not a plate detector or a guarantee of validity.
 */
object IranianPlateParser {
    private val platePattern = Regex(
        "(?<![0-9۰-۹٠-٩])([0-9۰-۹٠-٩]{2})\\s*([اآبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی])\\s*([0-9۰-۹٠-٩]{3})\\s*([0-9۰-۹٠-٩]{2})(?![0-9۰-۹٠-٩])"
    )

    private val digitMap = mapOf(
        '۰' to '0', '۱' to '1', '۲' to '2', '۳' to '3', '۴' to '4',
        '۵' to '5', '۶' to '6', '۷' to '7', '۸' to '8', '۹' to '9',
        '٠' to '0', '١' to '1', '٢' to '2', '٣' to '3', '٤' to '4',
        '٥' to '5', '٦' to '6', '٧' to '7', '٨' to '8', '٩' to '9'
    )

    fun findCandidates(ocrText: String): List<String> {
        val normalized = buildString {
            ocrText.forEach { append(digitMap[it] ?: it) }
        }
        return platePattern.findAll(normalized)
            .map { match ->
                "${match.groupValues[1]} ${match.groupValues[2]} ${match.groupValues[3]} ${match.groupValues[4]}"
            }
            .distinct()
            .toList()
    }
}
