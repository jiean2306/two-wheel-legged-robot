package com.robotvision.honor8x

import android.Manifest
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.SurfaceTexture
import android.os.BatteryManager
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.TextureView
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

class MainActivity : AppCompatActivity(), UsbSocketServer.Listener {

    enum class InferenceEngine {
        NCNN,
        ONNX,
        OFF
    }

    companion object {
        private const val TAG = "MainActivity"
        private const val REQ_CAMERA = 1001
        private const val DEFAULT_INPUT_SIZE = 320
        private const val DEFAULT_CONF = 0.40f
        private const val DEFAULT_NMS = 0.45f
        private const val DEFAULT_MAX_FPS = 20
        private const val THROTTLE_FPS = 10
        private const val THERMAL_HIGH_C = 45.0f
        private const val THERMAL_LOW_C = 42.0f
        private const val NUM_THREADS = 4
        private const val MCU_SEND_PERIOD_MS = 50L  // 20 Hz to ESP32
    }

    private lateinit var previewView: TextureView
    private lateinit var overlayView: OverlayView
    private lateinit var statusText: TextView
    private lateinit var bannerText: TextView
    private lateinit var btnEngine: Button
    private lateinit var btnAntiBlur: Button
    private lateinit var btnDim: Button

    private val ncnnDetector = YoloNcnnDetector()
    private val onnxDetector = OnnxYoloDetector()
    private val robotTracker = RobotTracker()
    private lateinit var usbSerialBridge: UsbSerialMcuBridge
    private lateinit var socketServer: UsbSocketServer
    private lateinit var cameraController: Camera2Controller
    private var mcuExecutor: ScheduledExecutorService? = null

    private val frameSeq = AtomicLong(0L)
    private var lastFrameDoneNs: Long = 0L
    private var lastHudUpdateMs: Long = 0L
    private var smoothedFps: Float = 0f
    private var thermalThrottled: Boolean = false

    // Per-engine smoothed inference time (ms) for live side-by-side NCNN vs ONNX benchmark.
    @Volatile
    private var ncnnAvgInfMs: Float = 0f

    @Volatile
    private var onnxAvgInfMs: Float = 0f

    @Volatile
    private var activeEngine: InferenceEngine = InferenceEngine.NCNN

    @Volatile
    private var confThreshold: Float = DEFAULT_CONF

    // Locked to human-only (COCO class 0 = "person") for Search & Rescue.
    @Volatile
    private var allowedClasses: IntArray? = intArrayOf(0)

    @Volatile
    private var isDimmed: Boolean = false

    @Volatile
    private var adbConnected: Boolean = false

    @Volatile
    private var esp32Status: String = "NO USB"

    @Volatile
    private var lastObjs: List<Detection> = emptyList()

    @Volatile
    private var lastDetTimestampMs: Long = 0L

    @Volatile
    private var latestSetpoint: RobotSetpoint = RobotTracker().safeStopSetpoint()

    private var ncnnReady: Boolean = false
    private var onnxReady: Boolean = false
    private var cameraStarted: Boolean = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        overlayView = findViewById(R.id.overlayView)
        statusText = findViewById(R.id.statusText)
        bannerText = findViewById(R.id.bannerText)
        btnEngine = findViewById(R.id.btnEngine)
        btnAntiBlur = findViewById(R.id.btnAntiBlur)
        btnDim = findViewById(R.id.btnDim)

        findViewById<View>(R.id.hudContainer).addOnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
            overlayView.topInsetPx = v.bottom.toFloat()
        }

        socketServer = UsbSocketServer(UsbSocketServer.DEFAULT_SOCKET_NAME, this)
        usbSerialBridge = UsbSerialMcuBridge(
            context = this,
            baudRate = UsbSerialMcuBridge.DEFAULT_BAUD,
            onStatusChanged = { label, _ ->
                esp32Status = label
                runOnUiThread { updateHud(currentEngineInfMs(), lastObjs.size) }
            }
        )

        cameraController = Camera2Controller(
            context = this,
            previewView = previewView,
            onFrame = { image, rotDeg -> processFrame(image, rotDeg) },
            onError = { msg -> showBanner("CAMERA: $msg") },
            onCameraIntrinsics = { hfovDeg, vfovDeg ->
                robotTracker.updateCameraFov(hfovDeg, vfovDeg)
                Log.i(TAG, String.format(Locale.US, "Updated tracker FOV: %.1f x %.1f deg", hfovDeg, vfovDeg))
            }
        ).apply {
            maxFps = DEFAULT_MAX_FPS
            antiBlurEnabled = true
        }

        btnEngine.setOnClickListener {
            val next = when (activeEngine) {
                InferenceEngine.NCNN -> InferenceEngine.ONNX
                InferenceEngine.ONNX -> InferenceEngine.OFF
                InferenceEngine.OFF -> InferenceEngine.NCNN
            }
            setEngine(next)
        }

        btnAntiBlur.setOnClickListener {
            val next = !cameraController.antiBlurEnabled
            cameraController.antiBlurEnabled = next
            btnAntiBlur.setText(if (next) R.string.btn_antiblur_on else R.string.btn_antiblur_off)
            cameraController.updateCaptureSettings()
        }

        btnDim.setOnClickListener {
            setDimmed(!isDimmed)
        }

        ncnnReady = ncnnDetector.init(
            assetManager = assets,
            paramPath = "model.ncnn.param",
            binPath = "model.ncnn.bin",
            inputSize = DEFAULT_INPUT_SIZE,
            numClasses = CocoLabels.COUNT,
            numThreads = NUM_THREADS
        )

        onnxReady = onnxDetector.init(
            assetManager = assets,
            assetPath = "model.onnx",
            inputSize = DEFAULT_INPUT_SIZE,
            numClasses = CocoLabels.COUNT,
            numThreads = NUM_THREADS
        )

        if (!ncnnReady && !onnxReady) {
            showBanner("Neither NCNN nor ONNX model could be loaded. Check app/src/main/assets/.")
            activeEngine = InferenceEngine.OFF
        } else if (!ncnnReady) {
            showBanner("NCNN model missing; falling back to ONNX Runtime CPU.")
            activeEngine = InferenceEngine.ONNX
        } else if (!onnxReady) {
            showBanner("ONNX baseline model missing (NCNN active).")
        }
        updateEngineButtonLabel()

        previewView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
                maybeStartCamera()
            }

            override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {}
            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean = true
            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {}
        }

        usbSerialBridge.start()
        startMcuLoop()
        socketServer.start()
        ensureCameraPermission()
    }

    override fun onResume() {
        super.onResume()
        usbSerialBridge.tryConnectExisting()
        if (hasCameraPermission() && previewView.isAvailable) {
            maybeStartCamera()
        }
        updateHud(currentEngineInfMs(), lastObjs.size)
    }

    override fun onPause() {
        stopCamera()
        usbSerialBridge.sendPacket(robotTracker.safeStopPacket())
        super.onPause()
    }

    override fun onDestroy() {
        stopCamera()
        stopMcuLoop()
        usbSerialBridge.stop(robotTracker.safeStopPacket())
        socketServer.stop()
        ncnnDetector.release()
        onnxDetector.release()
        super.onDestroy()
    }

    override fun onClientConnected(connected: Boolean) {
        adbConnected = connected
        runOnUiThread { updateHud(currentEngineInfMs(), lastObjs.size) }
    }

    override fun onCommand(commandLine: String) {
        Log.i(TAG, "USB CMD: $commandLine")
        val parts = commandLine.split(Regex("\\s+"), limit = 2)
        val cmd = parts[0].uppercase(Locale.US)
        val arg = if (parts.size > 1) parts[1].trim() else ""

        when (cmd) {
            "SET_FPS" -> {
                val fps = arg.toIntOrNull()?.coerceIn(1, 30) ?: return
                cameraController.maxFps = fps
                Log.i(TAG, "Set maxFps=$fps")
            }

            "SET_CONF" -> {
                val conf = arg.toFloatOrNull()?.coerceIn(0.05f, 0.95f) ?: return
                confThreshold = conf
                Log.i(TAG, "Set confThreshold=$conf")
            }

            "SET_CLASSES" -> {
                allowedClasses = if (arg.isEmpty() || arg.equals("all", ignoreCase = true)) {
                    null
                } else {
                    val parsed = arg.split(',').mapNotNull { it.trim().toIntOrNull() }
                    if (parsed.isEmpty()) null else parsed.toIntArray()
                }
                Log.i(TAG, "Set allowedClasses=${allowedClasses?.joinToString(",") ?: "all"}")
            }

            "SET_DIM" -> {
                val dim = arg == "1" || arg.equals("true", ignoreCase = true)
                runOnUiThread { setDimmed(dim) }
            }

            "SET_ENGINE" -> {
                val eng = when (arg.lowercase(Locale.US)) {
                    "ncnn", "on" -> InferenceEngine.NCNN
                    "onnx" -> InferenceEngine.ONNX
                    "off", "none" -> InferenceEngine.OFF
                    else -> return
                }
                runOnUiThread { setEngine(eng) }
            }

            "SET_DIST" -> {
                val toks = arg.split(Regex("\\s+")).filter { it.isNotEmpty() }
                val targetM = toks.getOrNull(0)?.toFloatOrNull()
                val scale = toks.getOrNull(1)?.toFloatOrNull()
                robotTracker.updateDistanceConfig(targetDistanceM = targetM, distanceScale = scale)
                Log.i(TAG, "Set dist target=${robotTracker.cfg.targetDistanceM}m scale=${robotTracker.cfg.distanceScale}")
            }

            "SET_CAM_HEIGHT" -> {
                val h = arg.toFloatOrNull() ?: return
                robotTracker.updateCameraHeight(h)
                Log.i(TAG, "Set cameraHeightM=${robotTracker.cfg.cameraHeightM}m")
            }
        }
    }

    private fun setEngine(engine: InferenceEngine) {
        activeEngine = engine
        smoothedFps = 0f
        lastFrameDoneNs = 0L
        if (engine == InferenceEngine.OFF) {
            lastObjs = emptyList()
            robotTracker.resetFilter()
            val stopSp = robotTracker.safeStopSetpoint()
            latestSetpoint = stopSp
            overlayView.updateDetections(emptyList(), stopSp)
            usbSerialBridge.sendPacket(RobotTracker.encodeMcuPacket(stopSp))
        }
        Log.i(TAG, "Switched inference engine to $engine")
        updateEngineButtonLabel()
        updateHud(currentEngineInfMs(), lastObjs.size)
    }

    private fun updateEngineButtonLabel() {
        val textRes = when (activeEngine) {
            InferenceEngine.NCNN -> R.string.btn_engine_ncnn
            InferenceEngine.ONNX -> R.string.btn_engine_onnx
            InferenceEngine.OFF -> R.string.btn_engine_off
        }
        btnEngine.setText(textRes)
    }

    private fun startMcuLoop() {
        if (mcuExecutor != null) return
        mcuExecutor = Executors.newSingleThreadScheduledExecutor().also { exec ->
            exec.scheduleAtFixedRate({
                try {
                    if (activeEngine == InferenceEngine.OFF) {
                        val stopSp = robotTracker.safeStopSetpoint()
                        latestSetpoint = stopSp
                        usbSerialBridge.sendPacket(RobotTracker.encodeMcuPacket(stopSp))
                        return@scheduleAtFixedRate
                    }
                    val ageMs = if (lastDetTimestampMs > 0L) {
                        SystemClock.elapsedRealtime() - lastDetTimestampMs
                    } else {
                        Long.MAX_VALUE
                    }
                    val sp = if (ageMs > robotTracker.cfg.watchdogTimeoutMs) {
                        robotTracker.resetFilter()
                        robotTracker.safeStopSetpoint().also { latestSetpoint = it }
                    } else {
                        latestSetpoint
                    }
                    usbSerialBridge.sendPacket(RobotTracker.encodeMcuPacket(sp))
                } catch (e: Exception) {
                    Log.w(TAG, "MCU loop error: ${e.message}")
                }
            }, 200L, MCU_SEND_PERIOD_MS, TimeUnit.MILLISECONDS)
        }
    }

    private fun stopMcuLoop() {
        mcuExecutor?.shutdownNow()
        mcuExecutor = null
    }

    private fun processFrame(image: android.media.Image, rotationDeg: Int) {
        val engine = activeEngine
        val t0Ns = SystemClock.elapsedRealtimeNanos()
        val (objs, uprightSize) = when (engine) {
            InferenceEngine.NCNN -> {
                if (ncnnReady) {
                    ncnnDetector.detect(
                        image = image,
                        rotationDeg = rotationDeg,
                        confThresh = confThreshold,
                        nmsThresh = DEFAULT_NMS,
                        allowedClasses = allowedClasses
                    )
                } else {
                    Pair(emptyList(), Pair(image.width, image.height))
                }
            }

            InferenceEngine.ONNX -> {
                if (onnxReady) {
                    onnxDetector.detect(
                        image = image,
                        rotationDeg = rotationDeg,
                        confThresh = confThreshold,
                        nmsThresh = DEFAULT_NMS,
                        allowedClasses = allowedClasses
                    )
                } else {
                    Pair(emptyList(), Pair(image.width, image.height))
                }
            }

            InferenceEngine.OFF -> {
                Pair(emptyList(), Pair(image.width, image.height))
            }
        }
        val t1Ns = SystemClock.elapsedRealtimeNanos()
        val infMs = (t1Ns - t0Ns) / 1_000_000f

        if (engine == InferenceEngine.NCNN && ncnnReady) {
            ncnnAvgInfMs = if (ncnnAvgInfMs == 0f) infMs else (0.85f * ncnnAvgInfMs + 0.15f * infMs)
        } else if (engine == InferenceEngine.ONNX && onnxReady) {
            onnxAvgInfMs = if (onnxAvgInfMs == 0f) infMs else (0.85f * onnxAvgInfMs + 0.15f * infMs)
        }

        if (lastFrameDoneNs > 0L) {
            val dtSec = (t1Ns - lastFrameDoneNs) / 1_000_000_000f
            if (dtSec > 0f) {
                val instFps = 1f / dtSec
                smoothedFps = if (smoothedFps == 0f) instFps else (0.8f * smoothedFps + 0.2f * instFps)
            }
        }
        lastFrameDoneNs = t1Ns

        val annotatedObjs = robotTracker.annotateDetections(objs)
        lastObjs = annotatedObjs
        lastDetTimestampMs = SystemClock.elapsedRealtime()

        val sp = if (engine == InferenceEngine.OFF) {
            robotTracker.safeStopSetpoint()
        } else {
            robotTracker.compute(annotatedObjs, 0L)
        }
        latestSetpoint = sp

        val seq = frameSeq.incrementAndGet()
        val frame = FrameResult(
            seq = seq,
            tsMs = System.currentTimeMillis(),
            fps = smoothedFps,
            infMs = infMs,
            imgW = uprightSize.first,
            imgH = uprightSize.second,
            objs = annotatedObjs,
            action = sp.action.name
        )
        socketServer.enqueueLine(frame.toNdjsonLine())

        if (!isDimmed) {
            overlayView.updateDetections(annotatedObjs, sp)
        }

        val nowMs = SystemClock.elapsedRealtime()
        if (nowMs - lastHudUpdateMs >= 300L) {
            lastHudUpdateMs = nowMs
            val tempC = readBatteryTempC()
            applyThermalThrottle(tempC)
            runOnUiThread { updateHud(infMs, annotatedObjs.size, tempC) }
        }
    }

    private fun applyThermalThrottle(tempC: Float) {
        if (!thermalThrottled && tempC >= THERMAL_HIGH_C) {
            thermalThrottled = true
            cameraController.maxFps = THROTTLE_FPS
            Log.w(TAG, "Thermal throttle ON (${tempC}C) -> maxFps=$THROTTLE_FPS")
        } else if (thermalThrottled && tempC <= THERMAL_LOW_C) {
            thermalThrottled = false
            cameraController.maxFps = DEFAULT_MAX_FPS
            Log.i(TAG, "Thermal throttle OFF (${tempC}C) -> maxFps=$DEFAULT_MAX_FPS")
        }
    }

    private fun currentEngineInfMs(): Float {
        return when (activeEngine) {
            InferenceEngine.NCNN -> ncnnAvgInfMs
            InferenceEngine.ONNX -> onnxAvgInfMs
            InferenceEngine.OFF -> 0f
        }
    }

    private fun setDimmed(dim: Boolean) {
        isDimmed = dim
        overlayView.drawEnabled = !dim
        overlayView.visibility = if (dim) View.INVISIBLE else View.VISIBLE
        previewView.alpha = if (dim) 0.05f else 1.0f
        val lp = window.attributes
        lp.screenBrightness = if (dim) 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        window.attributes = lp
        btnDim.setText(if (dim) R.string.btn_dim_on else R.string.btn_dim_off)
    }

    private fun updateHud(infMs: Float, objCount: Int, tempC: Float = readBatteryTempC()) {
        val engineLabel = when (activeEngine) {
            InferenceEngine.NCNN -> if (ncnnReady) "NCNN" else "NCNN-MISSING"
            InferenceEngine.ONNX -> if (onnxReady) "ONNX" else "ONNX-MISSING"
            InferenceEngine.OFF -> "OFF"
        }
        val sp = latestSetpoint
        val lockStr = when {
            activeEngine == InferenceEngine.OFF -> "PAUSED"
            sp.stale -> "STALE"
            sp.targetLocked -> "HUMAN"
            else -> "SEARCH"
        }
        val adbLabel = if (adbConnected) "ON" else "OFF"
        val classLabel = if (allowedClasses?.size == 1 && allowedClasses?.get(0) == 0) "PERSON" else "ALL"

        val benchLine = when {
            ncnnAvgInfMs > 0f && onnxAvgInfMs > 0f -> {
                val ratio = onnxAvgInfMs / ncnnAvgInfMs
                String.format(
                    Locale.US,
                    "\nBENCH: NCNN %.1fms vs ONNX %.1fms (%.2fx faster)",
                    ncnnAvgInfMs,
                    onnxAvgInfMs,
                    ratio
                )
            }
            ncnnAvgInfMs > 0f -> String.format(Locale.US, "\nBENCH: NCNN %.1fms | tap btn to test ONNX", ncnnAvgInfMs)
            onnxAvgInfMs > 0f -> String.format(Locale.US, "\nBENCH: ONNX %.1fms | tap btn to test NCNN", onnxAvgInfMs)
            else -> ""
        }

        val distLine = if (sp.targetLocked) {
            val side = when {
                sp.yawErrDeg < -5f -> String.format(Locale.US, "L%.0f°", -sp.yawErrDeg)
                sp.yawErrDeg > 5f -> String.format(Locale.US, "R%.0f°", sp.yawErrDeg)
                else -> "CTR"
            }
            String.format(
                Locale.US,
                "DIST: %.2fm(%s) BOX %.0f%% %s | ACT: %s",
                sp.distanceM,
                sp.distanceMethod,
                sp.boxSizePct,
                side,
                sp.action.name
            )
        } else {
            "DIST: -- | ACT: ${sp.action.name}"
        }

        statusText.text = String.format(
            Locale.US,
            "ENG: %s | %s | FPS: %.1f/%d | INF: %.1fms\nESP32: %s | ADB: %s | TEMP: %.1fC | %s\n%s\nCMD: v=%+.2fm/s yaw=%+.2frad/s | OBJ: %d%s",
            engineLabel,
            classLabel,
            smoothedFps,
            cameraController.maxFps,
            infMs,
            esp32Status,
            adbLabel,
            tempC,
            lockStr,
            distLine,
            sp.linearVelMS,
            sp.yawRateRadS,
            objCount,
            benchLine
        )
    }

    private fun readBatteryTempC(): Float {
        val intent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
        return tenths / 10f
    }

    private fun showBanner(message: String) {
        runOnUiThread {
            bannerText.text = message
            bannerText.visibility = View.VISIBLE
        }
    }

    private fun hasCameraPermission(): Boolean {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
    }

    private fun ensureCameraPermission() {
        if (!hasCameraPermission()) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
        } else {
            maybeStartCamera()
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_CAMERA && grantResults.isNotEmpty() &&
            grantResults[0] == PackageManager.PERMISSION_GRANTED
        ) {
            maybeStartCamera()
        } else {
            showBanner("CAMERA permission is required for offline human detection.")
        }
    }

    private fun maybeStartCamera() {
        if (!cameraStarted && hasCameraPermission() && previewView.isAvailable) {
            cameraStarted = true
            cameraController.start()
        }
    }

    private fun stopCamera() {
        if (cameraStarted) {
            cameraStarted = false
            cameraController.stop()
        }
    }
}
