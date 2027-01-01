package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Test

class PlateCropGeometryTest {
    @Test
    fun convertsNormalizedBoxToPixelBoundsWithPadding() {
        val bounds = PlateCropGeometry.toPixelBounds(
            NormalizedPlateBox(0.25f, 0.25f, 0.75f, 0.75f),
            imageWidth = 200,
            imageHeight = 100,
            paddingFraction = 0.1f
        )

        assertEquals(40, bounds.left)
        assertEquals(20, bounds.top)
        assertEquals(160, bounds.right)
        assertEquals(80, bounds.bottom)
        assertEquals(120, bounds.width)
        assertEquals(60, bounds.height)
    }

    @Test
    fun clipsPaddingAtImageEdges() {
        val bounds = PlateCropGeometry.toPixelBounds(
            NormalizedPlateBox(0f, 0f, 0.2f, 0.2f),
            imageWidth = 100,
            imageHeight = 80,
            paddingFraction = 0.5f
        )

        assertEquals(0, bounds.left)
        assertEquals(0, bounds.top)
        assertEquals(30, bounds.right)
        assertEquals(24, bounds.bottom)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsEmptyImageDimensions() {
        PlateCropGeometry.toPixelBounds(
            NormalizedPlateBox(0.1f, 0.1f, 0.9f, 0.5f),
            imageWidth = 0,
            imageHeight = 100
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsInvalidPadding() {
        PlateCropGeometry.toPixelBounds(
            NormalizedPlateBox(0.1f, 0.1f, 0.9f, 0.5f),
            imageWidth = 100,
            imageHeight = 100,
            paddingFraction = Float.NaN
        )
    }
}
