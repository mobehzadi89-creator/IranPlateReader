package ir.six26.iranplatereader

import android.graphics.Bitmap

/**
 * Crops a detected plate region from a bitmap.
 *
 * The returned bitmap is owned by the caller and must be recycled when no longer
 * needed. The source bitmap is never modified or recycled by this helper.
 */
object PlateBitmapCropper {
    fun crop(
        source: Bitmap,
        detection: PlateDetection,
        paddingFraction: Float = 0.08f
    ): Bitmap {
        require(!source.isRecycled) { "Source bitmap has already been recycled" }
        require(source.width > 0 && source.height > 0) { "Source bitmap is empty" }

        val bounds = PlateCropGeometry.toPixelBounds(
            box = detection.box,
            imageWidth = source.width,
            imageHeight = source.height,
            paddingFraction = paddingFraction
        )

        return Bitmap.createBitmap(
            source,
            bounds.left,
            bounds.top,
            bounds.width,
            bounds.height
        )
    }
}
