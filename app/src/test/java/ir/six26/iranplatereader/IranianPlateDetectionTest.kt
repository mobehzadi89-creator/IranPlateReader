package ir.six26.iranplatereader

import org.junit.Assert.assertEquals
import org.junit.Test

class IranianPlateDetectionTest {
    @Test
    fun exposesNormalizedGeometryAndCenter() {
        val box = NormalizedPlateBox(0.1f, 0.2f, 0.7f, 0.6f)

        assertEquals(0.6f, box.width, 0.0001f)
        assertEquals(0.4f, box.height, 0.0001f)
        assertEquals(0.4f, box.centerX, 0.0001f)
        assertEquals(0.4f, box.centerY, 0.0001f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsCoordinatesOutsideImage() {
        NormalizedPlateBox(-0.01f, 0.1f, 0.5f, 0.5f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsZeroAreaBox() {
        NormalizedPlateBox(0.2f, 0.2f, 0.2f, 0.8f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonFiniteCoordinates() {
        NormalizedPlateBox(0f, 0f, Float.NaN, 1f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsInvalidConfidence() {
        PlateDetection(NormalizedPlateBox(0.1f, 0.1f, 0.9f, 0.5f), 1.1f)
    }

    @Test
    fun acceptsValidDetection() {
        val detection = PlateDetection(
            NormalizedPlateBox(0.1f, 0.2f, 0.8f, 0.5f),
            confidence = 0.93f
        )

        assertEquals("iranian_license_plate", detection.classLabel)
        assertEquals(0.93f, detection.confidence, 0.0001f)
    }
}
