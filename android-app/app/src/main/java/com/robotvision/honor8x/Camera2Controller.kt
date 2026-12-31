package com.robotvision.honor8x

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Surface
import android.view.TextureView
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs

class Camera2Controller(
    private val context: Context,
    private val previewView: TextureView,
    private val onFrame: (image: Image, rotationDeg: Int) -> Unit,
    private val onError: (String) -> Unit,
    private val onCameraIntrinsics: ((hfovDeg: Float, vfovDeg: Float) -> Unit)? = null
) {
    companion object {
        private const val TAG = "Camera2Controller"
        private const val TARGET_WIDTH = 640
        private const val TARGET_HEIGHT = 480
    }

    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private var bgThread: HandlerThread? = null
    private var bgHandler: Handler? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var previewSurface: Surface? = null
    private var cameraCharacteristics: CameraCharacteristics? = null
    private var sensorOrientationDeg: Int = 90
    private var selectedSize: Size = Size(TARGET_WIDTH, TARGET_HEIGHT)

    private val processing = AtomicBoolean(false)
    private var lastFrameMs: Long = 0L

    @Volatile
    var maxFps: Int = 20

    @Volatile
    var antiBlurEnabled: Boolean = true

    @Volatile
    var previewEnabled: Boolean = true

    fun start() {
        if (bgThread != null) return
        bgThread = HandlerThread("Camera2Bg").apply { start() }
        bgHandler = Handler(bgThread!!.looper)
        openBackCamera()
    }

    fun stop() {
        try {
            captureSession?.close()
        } catch (_: Exception) {
        }
        captureSession = null

        try {
            cameraDevice?.close()
        } catch (_: Exception) {
        }
        cameraDevice = null

        try {
            imageReader?.close()
        } catch (_: Exception) {
        }
        imageReader = null

        try {
            previewSurface?.release()
        } catch (_: Exception) {
        }
        previewSurface = null

        bgThread?.quitSafely()
        try {
            bgThread?.join(500)
        } catch (_: InterruptedException) {
        }
        bgThread = null
        bgHandler = null
    }

    fun updateCaptureSettings() {
        val device = cameraDevice ?: return
        val session = captureSession ?: return
        val handler = bgHandler ?: return
        try {
            val builder = createRequestBuilder(device) ?: return
            session.setRepeatingRequest(builder.build(), null, handler)
        } catch (e: Exception) {
            Log.w(TAG, "Failed to update capture settings: ${e.message}")
        }
    }

    @SuppressLint("MissingPermission")
    private fun openBackCamera() {
        val handler = bgHandler ?: return
        try {
            val camId = chooseRearCameraId() ?: run {
                onError("No rear camera found")
                return
            }
            val chars = cameraManager.getCameraCharacteristics(camId)
            cameraCharacteristics = chars
            sensorOrientationDeg = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
            selectedSize = chooseBestYuvSize(chars)
            val (hfovDeg, vfovDeg) = computeUprightFovDeg(chars, selectedSize, sensorOrientationDeg)
            Log.i(
                TAG,
                String.format(
                    "Opening camera %s size=%dx%d sensorRot=%d uprightFOV=%.1fx%.1f deg",
                    camId, selectedSize.width, selectedSize.height, sensorOrientationDeg, hfovDeg, vfovDeg
                )
            )
            onCameraIntrinsics?.invoke(hfovDeg, vfovDeg)

            imageReader = ImageReader.newInstance(
                selectedSize.width,
                selectedSize.height,
                ImageFormat.YUV_420_888,
                2
            ).apply {
                setOnImageAvailableListener({ reader ->
                    val image = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                    val now = SystemClock.elapsedRealtime()
                    val minIntervalMs = if (maxFps > 0) 1000L / maxFps else 0L
                    if (now - lastFrameMs < minIntervalMs || !processing.compareAndSet(false, true)) {
                        image.close()
                        return@setOnImageAvailableListener
                    }
                    lastFrameMs = now
                    try {
                        onFrame(image, sensorOrientationDeg)
                    } catch (e: Exception) {
                        Log.e(TAG, "Frame processing error", e)
                    } finally {
                        image.close()
                        processing.set(false)
                    }
                }, handler)
            }

            cameraManager.openCamera(camId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraDevice = camera
                    createCaptureSession(camera)
                }

                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                    cameraDevice = null
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    camera.close()
                    cameraDevice = null
                    this@Camera2Controller.onError("Camera2 error code: $error")
                }
            }, handler)
        } catch (e: CameraAccessException) {
            onError("Camera access error: ${e.message}")
        } catch (e: SecurityException) {
            onError("Camera permission denied")
        }
    }

    private fun createCaptureSession(camera: CameraDevice) {
        val readerSurface = imageReader?.surface ?: return
        val handler = bgHandler ?: return

        val surfaces = ArrayList<Surface>(2)
        surfaces.add(readerSurface)

        if (previewEnabled && previewView.isAvailable) {
            val st: SurfaceTexture? = previewView.surfaceTexture
            if (st != null) {
                st.setDefaultBufferSize(selectedSize.width, selectedSize.height)
                previewSurface?.release()
                previewSurface = Surface(st)
                surfaces.add(previewSurface!!)
            }
        }

        try {
            @Suppress("DEPRECATION")
            camera.createCaptureSession(surfaces, object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    if (cameraDevice !== camera) return
                    captureSession = session
                    try {
                        val builder = createRequestBuilder(camera) ?: return
                        session.setRepeatingRequest(builder.build(), null, handler)
                    } catch (e: Exception) {
                        onError("Capture start failed: ${e.message}")
                    }
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    onError("Camera2 session configuration failed")
                }
            }, handler)
        } catch (e: CameraAccessException) {
            onError("Session creation failed: ${e.message}")
        }
    }

    private fun createRequestBuilder(camera: CameraDevice): CaptureRequest.Builder? {
        val readerSurface = imageReader?.surface ?: return null
        val builder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
        builder.addTarget(readerSurface)
        previewSurface?.let {
            if (previewEnabled && it.isValid) {
                builder.addTarget(it)
            }
        }

        val chars = cameraCharacteristics
        if (antiBlurEnabled && chars != null) {
            // Fixed infinity focus avoids AF hunting during robot pitch/vibration.
            val minFocusDist = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
            if (minFocusDist > 0f && afModes != null && afModes.contains(CaptureRequest.CONTROL_AF_MODE_OFF)) {
                builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                builder.set(CaptureRequest.LENS_FOCUS_DISTANCE, 0.0f)
            } else {
                builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
            }

            // Favor higher minimum frame rate to keep exposure times shorter (less motion blur).
            val fpsRanges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            val bestRange = chooseFastFpsRange(fpsRanges)
            if (bestRange != null) {
                builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, bestRange)
            }
        } else {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
        }

        builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
        return builder
    }

    private fun chooseRearCameraId(): String? {
        for (id in cameraManager.cameraIdList) {
            val chars = cameraManager.getCameraCharacteristics(id)
            if (chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK) {
                return id
            }
        }
        return cameraManager.cameraIdList.firstOrNull()
    }

    private fun chooseBestYuvSize(chars: CameraCharacteristics): Size {
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?: return Size(TARGET_WIDTH, TARGET_HEIGHT)
        val sizes = map.getOutputSizes(ImageFormat.YUV_420_888)
            ?: return Size(TARGET_WIDTH, TARGET_HEIGHT)

        val exact = sizes.firstOrNull { it.width == TARGET_WIDTH && it.height == TARGET_HEIGHT }
        if (exact != null) return exact

        // Prefer smallest size >= 480x360 with close aspect ratio to 4:3.
        return sizes
            .filter { it.width in 320..1280 && it.height in 240..960 }
            .minByOrNull { abs(it.width * it.height - TARGET_WIDTH * TARGET_HEIGHT) }
            ?: Size(TARGET_WIDTH, TARGET_HEIGHT)
    }

    private fun chooseFastFpsRange(ranges: Array<Range<Int>>?): Range<Int>? {
        if (ranges.isNullOrEmpty()) return null
        return ranges.maxWithOrNull(compareBy<Range<Int>> { it.lower }.thenBy { it.upper })
    }

    /**
     * Computes the upright (post-rotation) camera HFOV and VFOV in degrees from Camera2
     * physical sensor size and focal length, accounting for stream aspect-ratio cropping.
     * Falls back to safe portrait defaults (53 x 67 deg) if HAL omits lens metadata.
     */
    private fun computeUprightFovDeg(
        chars: CameraCharacteristics,
        streamSize: Size,
        rotationDeg: Int
    ): Pair<Float, Float> {
        val defaultPortrait = Pair(53.0f, 67.0f)
        val physical = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return defaultPortrait
        val focalLengths = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
        val focal = focalLengths?.firstOrNull() ?: return defaultPortrait
        if (physical.width <= 0f || physical.height <= 0f || focal <= 0f) return defaultPortrait

        // Compute effective cropped sensor dimensions matching selected stream aspect ratio.
        val sensorAspect = physical.width / physical.height
        val streamAspect = streamSize.width.toFloat() / streamSize.height.toFloat()
        val effSensorW: Float
        val effSensorH: Float
        if (streamAspect > sensorAspect) {
            effSensorW = physical.width
            effSensorH = physical.width / streamAspect
        } else {
            effSensorH = physical.height
            effSensorW = physical.height * streamAspect
        }

        val sensorHfovDeg = Math.toDegrees(2.0 * kotlin.math.atan((effSensorW / (2.0 * focal)))).toFloat()
        val sensorVfovDeg = Math.toDegrees(2.0 * kotlin.math.atan((effSensorH / (2.0 * focal)))).toFloat()

        val normRot = ((rotationDeg % 360) + 360) % 360
        return if (normRot == 90 || normRot == 270) {
            Pair(sensorVfovDeg, sensorHfovDeg)
        } else {
            Pair(sensorHfovDeg, sensorVfovDeg)
        }
    }
}
