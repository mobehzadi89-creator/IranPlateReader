package ir.six26.iranplatereader

/**
 * Contract for the external Platrix whole-plate CRNN model.
 *
 * This describes the downloaded candidate's tensor/vocabulary contract only.
 * It does not load model weights, preprocess images, or run ONNX inference.
 */
object PlatrixCtcModelContract {
    const val INPUT_WIDTH = 128
    const val INPUT_HEIGHT = 32
    const val OUTPUT_TIME_STEPS = 31
    const val BLANK_INDEX = 32
    const val OUTPUT_CLASS_COUNT = 33

    /** Index order copied from ocr_crnn.labels.json in Dibachain/Platrix. */
    val labels: List<String> = listOf(
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "ا", "ب", "ت", "ث", "ج", "ح", "د", "ز", "س", "ش",
        "ص", "ط", "ع", "ق", "ل", "م", "ن", "ه", "و", "پ", "ژ", "ی"
    )

    init {
        require(labels.size == BLANK_INDEX) {
            "Platrix vocabulary must contain exactly $BLANK_INDEX labels"
        }
        require(labels.distinct().size == labels.size) {
            "Platrix vocabulary labels must be unique"
        }
    }

    /**
     * Decodes CRNN logits shaped [time, 33] using the model's final CTC blank.
     * The returned text is raw OCR output; plate grammar filtering is separate.
     */
    fun decode(logits: Array<FloatArray>): String {
        require(logits.all { it.size == OUTPUT_CLASS_COUNT }) {
            "Platrix CRNN output must have $OUTPUT_CLASS_COUNT classes per time step"
        }
        return PlateCtcDecoder.decode(logits, labels + CTC_BLANK_TOKEN, BLANK_INDEX)
    }

    private const val CTC_BLANK_TOKEN = "<blank>"
}
