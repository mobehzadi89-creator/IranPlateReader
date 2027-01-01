package ir.six26.iranplatereader

import kotlin.math.ceil
import kotlin.math.floor

/** Integer pixel bounds for cropping; right and bottom are exclusive. */
data class PixelCropBounds(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int
) {
    val width: Int get() = right - left
    val height: Int get() = bottom - top
}

/**
 * Converts normalized detector coordinates into safe bitmap crop bounds.
 *
 * Optional padding is expressed as a fraction of the detected box width/height.
 * It is clipped to the image edges, so the result is always a valid in-image crop.
 */
object PlateCropGeometry {
    fun toPixelBounds(
        box: NormalizedPlateBox,
        imageWidth: Int,
        imageHeight: Int,
        paddingFraction: Float = 0.08f
    ): PixelCropBounds {
        require(imageWidth > 0 && imageHeight > 0) { "Image dimensions must be positive" }
        require(paddingFraction.isFinite() && paddingFraction in 0f..1f) {
            "Padding fraction must be finite and within [0, 1]"
        }

        val padX = box.width * paddingFraction
        val padY = box.height * paddingFraction
        val left = floor((box.left - padX).coerceAtLeast(0f) * imageWidth).toInt()
        val top = floor((box.top - padY).coerceAtLeast(0f) * imageHeight).toInt()
        val right = ceil((box.right + padX).coerceAtMost(1f) * imageWidth).toInt()
        val bottom = ceil((box.bottom + padY).coerceAtMost(1f) * imageHeight).toInt()

        return PixelCropBounds(
            left = left.coerceIn(0, imageWidth - 1),
            top = top.coerceIn(0, imageHeight - 1),
            right = right.coerceIn(1, imageWidth),
            bottom = bottom.coerceIn(1, imageHeight)
        )
    }
}
