package ir.six26.iranplatereader

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Size
import android.view.Gravity
import android.view.MotionEvent
import android.widget.TextView
import android.widget.Button
import android.widget.FrameLayout
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.SurfaceOrientedMeteringPointFactory
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var resultView: TextView
    private var camera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null
    @Volatile private var activityDestroyed = false
    private lateinit var torchButton: Button
    private var torchEnabled = false
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val processing = AtomicBoolean(false)
    private val plateStabilizer = PlateResultStabilizer(windowSize = 5, requiredMatches = 3)
    private val recognizerDelegate = lazy { TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS) }
    private val recognizer by recognizerDelegate
    private val plateRecognizer: IranianPlateRecognizer = LatinOcrBaselineRecognizer()

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else resultView.text = "برای خواندن پلاک، دسترسی دوربین لازم است."
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = FrameLayout(this)
        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FILL_CENTER }
        resultView = TextView(this).apply {
            text = "در حال آماده‌سازی دوربین…"
            textSize = 20f
            setTextColor(android.graphics.Color.WHITE)
            setBackgroundColor(0xB9000000.toInt())
            gravity = Gravity.CENTER
            setPadding(20, 24, 20, 24)
        }
        previewView.setOnTouchListener { _, event ->
            if (event.action == MotionEvent.ACTION_UP) {
                focusAt(event.x, event.y)
                true
            } else true
        }
        root.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(resultView, FrameLayout.LayoutParams(-1, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM))
        torchButton = Button(this).apply {
            text = "چراغ خاموش"
            isEnabled = false
            setOnClickListener {
                val activeCamera = camera ?: return@setOnClickListener
                if (!activeCamera.cameraInfo.hasFlashUnit()) {
                    resultView.text = "این دوربین چراغ فلاش ندارد."
                    return@setOnClickListener
                }
                torchEnabled = !torchEnabled
                activeCamera.cameraControl.enableTorch(torchEnabled)
                text = if (torchEnabled) "چراغ روشن" else "چراغ خاموش"
            }
        }
        root.addView(
            torchButton,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.END
            )
        )
        setContentView(root)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            if (activityDestroyed) return@addListener
            val provider = try {
                providerFuture.get()
            } catch (error: Exception) {
                if (!activityDestroyed) {
                    resultView.text = "خطا در آماده‌سازی دوربین: ${error.localizedMessage ?: "خطای ناشناخته"}"
                }
                return@addListener
            }
            cameraProvider = provider
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(1280, 720))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            analysis.setAnalyzer(cameraExecutor) { proxy ->
                if (activityDestroyed) {
                    proxy.close()
                    return@setAnalyzer
                }
                val mediaImage = try {
                    proxy.image
                } catch (error: Exception) {
                    proxy.close()
                    runOnUiThread {
                        if (activityDestroyed) return@runOnUiThread
                        resultView.text = "خطا در دریافت فریم دوربین: ${error.localizedMessage ?: "خطای ناشناخته"}"
                    }
                    return@setAnalyzer
                }
                if (mediaImage == null || !processing.compareAndSet(false, true)) {
                    proxy.close()
                    return@setAnalyzer
                }
                try {
                    val input = InputImage.fromMediaImage(mediaImage, proxy.imageInfo.rotationDegrees)
                    recognizer.process(input)
                        .addOnSuccessListener { result ->
                            try {
                                val recognition = plateRecognizer.analyzeOcrText(result.text)
                                val normalized = recognition.normalizedText
                                val plates = recognition.candidates
                                val stablePlate = plateStabilizer.addFrame(plates)
                                runOnUiThread {
                                    if (activityDestroyed) return@runOnUiThread
                                    resultView.text = when {
                                        stablePlate != null ->
                                            "پلاک احتمالی در چند فریم تکرار شد:\\n$stablePlate\\n\\nموتور فعلی آزمایشی است و حروف فارسی را مستقیماً تشخیص نمی‌دهد؛ نتیجه را دستی بررسی کنید."
                                        plates.isNotEmpty() ->
                                            "پلاک احتمالی دیده شد؛ در حال بررسی چند فریم…"
                                        normalized.isNotBlank() ->
                                            "متن در تصویر دیده شد، اما هنوز موتور اختصاصی خواندن حروف پلاک ایرانی نصب نشده است.\\n\\nفقط پلاک‌های ایران هدف این برنامه هستند؛ متن لاتین به‌عنوان شماره پلاک نمایش داده نمی‌شود."
                                        else -> "دوربین فعال است؛ پلاک را مقابل دوربین بگیرید."
                                    }
                                }
                            } catch (error: Exception) {
                                runOnUiThread {
                                    if (activityDestroyed) return@runOnUiThread
                                    resultView.text = "خطا در تحلیل متن تصویر: ${error.localizedMessage ?: "خطای ناشناخته"}"
                                }
                            }
                        }
                        .addOnFailureListener { error ->
                            runOnUiThread {
                                if (activityDestroyed) return@runOnUiThread
                                resultView.text = "خطا در خواندن تصویر: ${error.localizedMessage ?: "خطای ناشناخته"}"
                            }
                        }
                        .addOnCompleteListener {
                            processing.set(false)
                            proxy.close()
                        }
                } catch (error: Exception) {
                    // InputImage creation or task setup can fail synchronously.
                    // Always release the frame so analysis does not get stuck.
                    processing.set(false)
                    proxy.close()
                    runOnUiThread {
                        if (activityDestroyed) return@runOnUiThread
                        resultView.text = "خطا در آماده‌سازی تصویر: ${error.localizedMessage ?: "خطای ناشناخته"}"
                    }
                }
            }
            try {
                provider.unbindAll()
                camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                // Do not carry candidates from a previous camera session into this stream.
                plateStabilizer.reset()
                torchEnabled = false
                torchButton.isEnabled = camera?.cameraInfo?.hasFlashUnit() == true
                torchButton.text = if (torchButton.isEnabled) "چراغ خاموش" else "بدون فلاش"
                resultView.text = "دوربین فعال است؛ پلاک را مقابل دوربین بگیرید."
            } catch (e: Exception) {
                resultView.text = "خطا در راه‌اندازی دوربین: ${e.localizedMessage}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun focusAt(x: Float, y: Float) {
        if (activityDestroyed || previewView.width <= 0 || previewView.height <= 0) return
        val activeCamera = camera ?: return
        val factory = SurfaceOrientedMeteringPointFactory(
            previewView.width.toFloat(),
            previewView.height.toFloat()
        )
        val point = factory.createPoint(
            x.coerceIn(0f, previewView.width.toFloat()),
            y.coerceIn(0f, previewView.height.toFloat())
        )
        val action = FocusMeteringAction.Builder(point)
            .setAutoCancelDuration(3, TimeUnit.SECONDS)
            .build()
        try {
            activeCamera.cameraControl.startFocusAndMetering(action)
        } catch (error: Exception) {
            if (!activityDestroyed) {
                resultView.text = "خطا در فوکوس دوربین: ${error.localizedMessage ?: "خطای ناشناخته"}"
            }
        }
    }

    override fun onDestroy() {
        activityDestroyed = true
        // Stop camera callbacks before releasing OCR and executor resources.
        camera?.cameraControl?.enableTorch(false)
        cameraProvider?.unbindAll()
        camera = null
        cameraProvider = null
        cameraExecutor.shutdown()
        if (recognizerDelegate.isInitialized()) recognizer.close()
        super.onDestroy()
    }
}

object PlateTextNormalizer {
    /**
     * Use the same canonicalization rules as the plate parser so OCR text
     * normalization and candidate extraction cannot drift apart.
     */
    fun normalize(input: String): String = IranianPlateParser.normalizePlateText(input)
}
