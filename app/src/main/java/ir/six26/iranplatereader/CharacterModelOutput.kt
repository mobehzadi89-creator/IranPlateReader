package ir.six26.iranplatereader

/**
 * Validates the runtime value returned by ONNX for the single-character model.
 * The model contract is a float tensor with shape [1, classCount].
 */
object CharacterModelOutput {
    fun singleBatchLogits(value: Any?, classCount: Int): FloatArray {
        require(classCount > 0) { "Class count must be positive" }
        val batch = value as? Array<*>
            ?: throw IllegalArgumentException("Model output must be a two-dimensional float array")
        require(batch.size == 1) {
            "Unexpected model batch size: ${batch.size}; expected 1"
        }
        val row = batch[0] as? FloatArray
            ?: throw IllegalArgumentException("Model output row must contain float scores")
        require(row.size == classCount) {
            "Unexpected model output size: ${row.size}; expected $classCount"
        }
        require(row.all { it.isFinite() }) {
            "Model returned non-finite class scores"
        }
        return row
    }
}
