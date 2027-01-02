package ir.six26.iranplatereader

import android.content.res.AssetManager
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.FloatBuffer

/**
 * Owns the two Platrix ONNX sessions. Models are loaded from app assets.
 * Not wired into CameraX yet; callers must supply correctly preprocessed tensors.
 */
data class PlatrixRecognizedPlate(val box: PlatrixPlateBox, val text: String)\n\nclass PlatrixOnnxInferenceEngine(assets: AssetManager) : AutoCloseable {
    private val environment = OrtEnvironment.getEnvironment()
    private val detectorSession: OrtSession
    private val readerSession: OrtSession
    private val detectorInputName: String
    private val readerInputName: String

    init {
        val detectorBytes = assets.open(DETECTOR_ASSET).use { it.readBytes() }
        val readerBytes = assets.open(READER_ASSET).use { it.readBytes() }
        val options = OrtSession.SessionOptions()
        try {
            detectorSession = environment.createSession(detectorBytes, options)
            readerSession = environment.createSession(readerBytes, options)
        } catch (error: Throwable) {
            options.close()
            throw error
        }
        options.close()
        detectorInputName = detectorSession.inputNames.firstOrNull()
            ?: error("Platrix detector has no input tensor")
        readerInputName = readerSession.inputNames.firstOrNull()
            ?: error("Platrix CRNN has no input tensor")
    }

    /** Runs YOLO on a planar RGB tensor shaped [1,3,640,640]. */
    fun detect(input: FloatArray): FloatArray {
        require(input.size == 3 * YOLO_SIZE * YOLO_SIZE) {
            "YOLO input must contain " + (3 * YOLO_SIZE * YOLO_SIZE) + " floats"
        }
        val shape = longArrayOf(1, 3, YOLO_SIZE.toLong(), YOLO_SIZE.toLong())
        return runSingleOutput(detectorSession, detectorInputName, input, shape) { tensor ->
            val outputShape = (tensor.info as TensorInfo).shape
            require(outputShape.size == 3 && outputShape[0] == 1L && outputShape[1] == 5L) {
                "Unexpected Platrix YOLO output shape: " + outputShape.contentToString()
            }
            tensor.readFloatValues()
        }
    }

    /** Runs CRNN on [1,1,32,128], returning logits shaped [T,33]. */
    fun read(input: FloatArray): Array<FloatArray> {
        require(input.size == PlatrixCtcModelContract.INPUT_WIDTH *
            PlatrixCtcModelContract.INPUT_HEIGHT) {
            "CRNN input must contain 4096 floats"
        }
        val shape = longArrayOf(1, 1,
            PlatrixCtcModelContract.INPUT_HEIGHT.toLong(),
            PlatrixCtcModelContract.INPUT_WIDTH.toLong())
        return runSingleOutput(readerSession, readerInputName, input, shape) { tensor ->
            val outputShape = (tensor.info as TensorInfo).shape
            require(outputShape.size == 3 && outputShape[0] == 1L &&
                outputShape[2] == PlatrixCtcModelContract.OUTPUT_CLASS_COUNT.toLong()) {
                "Unexpected Platrix CRNN output shape: " + outputShape.contentToString()
            }
            val values = tensor.readFloatValues()
            val timeSteps = outputShape[1].toInt()
            require(values.size == timeSteps * PlatrixCtcModelContract.OUTPUT_CLASS_COUNT)
            Array(timeSteps) { time ->
                values.copyOfRange(
                    time * PlatrixCtcModelContract.OUTPUT_CLASS_COUNT,
                    (time + 1) * PlatrixCtcModelContract.OUTPUT_CLASS_COUNT
                )
            }
        }
    }

    fun readPlate(input: FloatArray): String =
        PlatrixCtcModelContract.decode(read(input))

    /** Full-frame detector pass with source-coordinate boxes. */
    fun detectPlates(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        confidenceThreshold: Float = 0.5f,
        iouThreshold: Float = 0.45f
    ): List<PlatrixPlateBox> {
        val (tensor, transform) = PlatrixYoloImagePreprocessor.toModelInput(argbPixels, width, height)
        val output = detect(tensor)
        return PlatrixYoloOutputDecoder.decode(
            channelMajorOutput = output,
            candidateCount = YOLO_CANDIDATE_COUNT,
            sourceWidth = width,
            sourceHeight = height,
            scale = transform.scale,
            padX = transform.padX,
            padY = transform.padY,
            confidenceThreshold = confidenceThreshold,
            iouThreshold = iouThreshold
        )
    }

    /** Crops one detector box, applies the CRNN train/serve preprocessing, and reads it. */
    fun readPlate(
        argbPixels: IntArray,
        sourceWidth: Int,
        sourceHeight: Int,
        box: PlatrixPlateBox
    ): String {
        require(argbPixels.size.toLong() == sourceWidth.toLong() * sourceHeight.toLong())
        val left = box.left.toInt().coerceIn(0, sourceWidth - 1)
        val top = box.top.toInt().coerceIn(0, sourceHeight - 1)
        val right = kotlin.math.ceil(box.right.toDouble()).toInt().coerceIn(left + 1, sourceWidth)
        val bottom = kotlin.math.ceil(box.bottom.toDouble()).toInt().coerceIn(top + 1, sourceHeight)
        val cropWidth = right - left
        val cropHeight = bottom - top
        val crop = IntArray(cropWidth * cropHeight)
        for (y in 0 until cropHeight) {
            System.arraycopy(argbPixels, (top + y) * sourceWidth + left, crop, y * cropWidth, cropWidth)
        }
        val input = PlatrixCrnnImagePreprocessor.toModelInput(crop, cropWidth, cropHeight)
        return readPlate(input)
    }

    /** Two-stage inference for a single frame; camera integration remains separate. */
    fun recognize(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        confidenceThreshold: Float = 0.5f,
        iouThreshold: Float = 0.45f
    ): List<PlatrixRecognizedPlate> {
        return detectPlates(argbPixels, width, height, confidenceThreshold, iouThreshold).map { box ->
            PlatrixRecognizedPlate(box, readPlate(argbPixels, width, height, box))
        }
    }

    private fun <T> runSingleOutput(
        session: OrtSession,
        inputName: String,
        input: FloatArray,
        shape: LongArray,
        transform: (OnnxTensor) -> T
    ): T {
        val inputTensor = OnnxTensor.createTensor(environment, FloatBuffer.wrap(input), shape)
        inputTensor.use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                val output = result[0] as? OnnxTensor
                    ?: error("ONNX model returned a non-tensor output")
                output.use { return transform(it) }
            }
        }
    }

    private fun OnnxTensor.readFloatValues(): FloatArray {
        val buffer = floatBuffer
        buffer.rewind()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    override fun close() {
        readerSession.close()
        detectorSession.close()
    }

    companion object {
        private const val DETECTOR_ASSET = "plate_yolo.onnx"
        private const val READER_ASSET = "ocr_crnn.onnx"
        private const val YOLO_SIZE = 640\n        private const val YOLO_CANDIDATE_COUNT = 8400
    }
}
