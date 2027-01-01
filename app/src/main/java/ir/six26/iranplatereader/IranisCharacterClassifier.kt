package ir.six26.iranplatereader

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * Runs the trained Iranis model on ONE already-cropped character.
 *
 * This is deliberately not wired to the camera pipeline yet: plate detection and
 * reliable character segmentation must happen before this classifier can be used.
 */
data class CharacterPrediction(
    val label: String,
    val confidence: Float,
    val sourceClass: String
)

class IranisCharacterClassifier(
    context: Context,
    modelAssetName: String = "iranis-character-cnn.onnx"
) : AutoCloseable {
    private val environment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val options = OrtSession.SessionOptions()
        try {
            session = context.applicationContext.assets.open(modelAssetName).use { stream ->
                environment.createSession(stream.readBytes(), options)
            }
        } finally {
            options.close()
        }
    }

    fun classify(characterCrop: Bitmap): CharacterPrediction {
        require(characterCrop.width > 0 && characterCrop.height > 0) {
            "Character crop must not be empty"
        }

        val resized = Bitmap.createScaledBitmap(characterCrop, INPUT_WIDTH, INPUT_HEIGHT, true)
        try {
            val pixels = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
            resized.getPixels(pixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
            val values = FloatArray(pixels.size)
            for (i in pixels.indices) {
                val pixel = pixels[i]
                val gray = 0.299f * Color.red(pixel) +
                    0.587f * Color.green(pixel) +
                    0.114f * Color.blue(pixel)
                values[i] = gray / 255f
            }

            OnnxTensor.createTensor(
                environment,
                FloatBuffer.wrap(values),
                longArrayOf(1, 1, INPUT_HEIGHT.toLong(), INPUT_WIDTH.toLong())
            ).use { tensor ->
                session.run(mapOf(INPUT_NAME to tensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = result.get(OUTPUT_NAME).orElseThrow {
                        IllegalStateException("Model output '$OUTPUT_NAME' was not found")
                    }.value as Array<FloatArray>
                    require(logits.size == 1) {
                        "Unexpected model batch size: ${logits.size}; expected 1"
                    }
                    val scores = logits[0]
                    require(scores.size == CLASS_NAMES.size) {
                        "Unexpected model output size: ${scores.size}; expected ${CLASS_NAMES.size}"
                    }
                    require(scores.all { it.isFinite() }) {
                        "Model returned non-finite class scores"
                    }
                    val maxLogit = scores.maxOrNull() ?: error("Model returned no scores")
                    val exp = scores.map { kotlin.math.exp((it - maxLogit).toDouble()) }
                    val total = exp.sum()
                    require(total.isFinite() && total > 0.0) {
                        "Model returned invalid probability scores"
                    }
                    val bestIndex = scores.indices.maxByOrNull { scores[it] }
                        ?: error("Model returned no classes")
                    val className = CLASS_NAMES[bestIndex]
                    return CharacterPrediction(
                        label = CLASS_TO_LABEL.getValue(className),
                        confidence = (exp[bestIndex] / total).toFloat(),
                        sourceClass = className
                    )
                }
            }
        } finally {
            if (resized !== characterCrop) resized.recycle()
        }
    }

    override fun close() {
        session.close()
    }

    companion object {
        const val INPUT_NAME = "character_image"
        const val OUTPUT_NAME = "class_logits"
        const val INPUT_WIDTH = 32
        const val INPUT_HEIGHT = 48

        // Must remain in the exact output-index order stored in the ONNX model.
        val CLASS_NAMES = listOf(
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "A", "B", "D", "Gh", "H", "J", "L", "M", "N", "P",
            "PuV", "PwD", "Sad", "Sin", "T", "Taxi", "V", "Y"
        )

        val CLASS_TO_LABEL = mapOf(
            "0" to "۰", "1" to "۱", "2" to "۲", "3" to "۳", "4" to "۴",
            "5" to "۵", "6" to "۶", "7" to "۷", "8" to "۸", "9" to "۹",
            "A" to "ا", "B" to "ب", "D" to "د", "Gh" to "ق", "H" to "ه",
            "J" to "ج", "L" to "ل", "M" to "م", "N" to "ن", "P" to "پ",
            "PuV" to "ع", "PwD" to "<PWD>", "Sad" to "ص", "Sin" to "س",
            "T" to "ط", "Taxi" to "ت", "V" to "و", "Y" to "ی"
        )
    }
}
