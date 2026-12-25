package com.robotvision.honor8x

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import android.media.Image
import android.util.Log
import java.nio.FloatBuffer
import java.util.Collections
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure ONNX Runtime CPU baseline detector running the exact same YOLO11n (320x320 FP32)
 * model as YoloNcnnDetector so users can toggle NCNN ON/OFF and benchmark real speedup.
 */
class OnnxYoloDetector {
    companion object {
        private const val TAG = "OnnxYoloDetector"
        private const val PAD_VALUE = 114f / 255f
        private const val INV_255 = 1f / 255f
    }

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var inputName: String = "images"
    private var inputSize: Int = 320
    private var numClasses: Int = CocoLabels.COUNT

    // Pre-allocated buffers to avoid per-frame GC churn.
    private var yBuf = ByteArray(0)
    private var uBuf = ByteArray(0)
    private var vBuf = ByteArray(0)
    private var nchwBuf = FloatArray(0)
    private var outFlatBuf = FloatArray(0)

    @Volatile
    var isReady: Boolean = false
        private set

    fun init(
        assetManager: AssetManager,
        assetPath: String = "model.onnx",
        inputSize: Int = 320,
        numClasses: Int = CocoLabels.COUNT,
        numThreads: Int = 4
    ): Boolean {
        release()
        if (inputSize <= 0 || numClasses <= 0) {
            Log.e(TAG, "Invalid arguments: inputSize=$inputSize numClasses=$numClasses")
            return false
        }
        return try {
            val modelBytes = assetManager.open(assetPath).use { it.readBytes() }
            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(numThreads.coerceAtLeast(1))
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val ortSession = opts.use { ortEnv.createSession(modelBytes, it) }
            val inName = ortSession.inputNames.firstOrNull() ?: "images"

            env = ortEnv
            session = ortSession
            inputName = inName
            this.inputSize = inputSize
            this.numClasses = numClasses
            nchwBuf = FloatArray(3 * inputSize * inputSize)
            isReady = true
            Log.i(
                TAG,
                "ONNX model loaded: asset=$assetPath input=$inName imgsz=$inputSize classes=$numClasses threads=$numThreads"
            )
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load ONNX model '$assetPath': ${e.message}", e)
            release()
            false
        }
    }

    fun detect(
        image: Image,
        rotationDeg: Int,
        confThresh: Float,
        nmsThresh: Float,
        allowedClasses: IntArray?
    ): Pair<List<Detection>, Pair<Int, Int>> {
        val ortEnv = env
        val ortSession = session
        if (!isReady || ortEnv == null || ortSession == null) {
            return Pair(emptyList(), Pair(image.width, image.height))
        }

        val srcW = image.width
        val srcH = image.height
        val planes = image.planes
        if (planes.size < 3 || srcW <= 0 || srcH <= 0) {
            return Pair(emptyList(), Pair(srcW, srcH))
        }

        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]

        val yRowStride = yPlane.rowStride
        val uRowStride = uPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixelStride = vPlane.pixelStride

        val ySize = yPlane.buffer.remaining()
        val uSize = uPlane.buffer.remaining()
        val vSize = vPlane.buffer.remaining()

        if (yBuf.size < ySize) yBuf = ByteArray(ySize)
        if (uBuf.size < uSize) uBuf = ByteArray(uSize)
        if (vBuf.size < vSize) vBuf = ByteArray(vSize)

        yPlane.buffer.duplicate().get(yBuf, 0, ySize)
        uPlane.buffer.duplicate().get(uBuf, 0, uSize)
        vPlane.buffer.duplicate().get(vBuf, 0, vSize)

        val normRot = ((rotationDeg % 360) + 360) % 360
        val uprightW = if (normRot == 90 || normRot == 270) srcH else srcW
        val uprightH = if (normRot == 90 || normRot == 270) srcW else srcH

        val scale = min(inputSize.toFloat() / uprightW.toFloat(), inputSize.toFloat() / uprightH.toFloat())
        val resizedW = (uprightW * scale).roundToInt().coerceIn(1, inputSize)
        val resizedH = (uprightH * scale).roundToInt().coerceIn(1, inputSize)
        val padLeft = (inputSize - resizedW) / 2
        val padTop = (inputSize - resizedH) / 2

        fillLetterboxedNchw(
            srcW = srcW,
            srcH = srcH,
            uprightW = uprightW,
            uprightH = uprightH,
            normRot = normRot,
            resizedW = resizedW,
            resizedH = resizedH,
            padLeft = padLeft,
            padTop = padTop,
            ySize = ySize,
            yRowStride = yRowStride,
            uSize = uSize,
            uRowStride = uRowStride,
            uPixelStride = uPixelStride,
            vSize = vSize,
            vRowStride = vRowStride,
            vPixelStride = vPixelStride
        )

        val shape = longArrayOf(1L, 3L, inputSize.toLong(), inputSize.toLong())
        val fb = FloatBuffer.wrap(nchwBuf)

        val detections = OnnxTensor.createTensor(ortEnv, fb, shape).use { inTensor ->
            ortSession.run(Collections.singletonMap(inputName, inTensor)).use { result ->
                val outTensor = result[0] as? OnnxTensor ?: return@use emptyList()
                val outShape = outTensor.info.shape
                val rows: Int
                val cols: Int
                when (outShape.size) {
                    3 -> {
                        rows = outShape[1].toInt()
                        cols = outShape[2].toInt()
                    }
                    2 -> {
                        rows = outShape[0].toInt()
                        cols = outShape[1].toInt()
                    }
                    else -> {
                        Log.e(TAG, "Unexpected ONNX output shape: ${outShape.contentToString()}")
                        return@use emptyList()
                    }
                }

                val total = rows * cols
                if (total <= 0) return@use emptyList()
                if (outFlatBuf.size < total) outFlatBuf = FloatArray(total)
                val outBuf = outTensor.floatBuffer
                outBuf.rewind()
                outBuf.get(outFlatBuf, 0, total)

                decodeYoloOutput(
                    data = outFlatBuf,
                    rows = rows,
                    cols = cols,
                    numClasses = numClasses,
                    confThresh = confThresh,
                    nmsThresh = nmsThresh,
                    uprightW = uprightW,
                    uprightH = uprightH,
                    padLeft = padLeft,
                    padTop = padTop,
                    scale = scale,
                    allowedClasses = allowedClasses
                )
            }
        }

        return Pair(detections, Pair(uprightW, uprightH))
    }

    fun release() {
        isReady = false
        try {
            session?.close()
        } catch (_: Exception) {
        }
        session = null
        env = null
    }

    private fun fillLetterboxedNchw(
        srcW: Int,
        srcH: Int,
        uprightW: Int,
        uprightH: Int,
        normRot: Int,
        resizedW: Int,
        resizedH: Int,
        padLeft: Int,
        padTop: Int,
        ySize: Int,
        yRowStride: Int,
        uSize: Int,
        uRowStride: Int,
        uPixelStride: Int,
        vSize: Int,
        vRowStride: Int,
        vPixelStride: Int
    ) {
        val planeSize = inputSize * inputSize
        java.util.Arrays.fill(nchwBuf, 0, planeSize * 3, PAD_VALUE)

        val sxRatio = uprightW.toFloat() / resizedW.toFloat()
        val syRatio = uprightH.toFloat() / resizedH.toFloat()

        val gOff = planeSize
        val bOff = planeSize * 2

        for (dy in 0 until resizedH) {
            val uy = ((dy + 0.5f) * syRatio).toInt().coerceIn(0, uprightH - 1)
            val dstRowBase = (padTop + dy) * inputSize + padLeft

            for (dx in 0 until resizedW) {
                val ux = ((dx + 0.5f) * sxRatio).toInt().coerceIn(0, uprightW - 1)

                // Inverse rotation mapping from upright (ux, uy) back to raw camera (sx, sy).
                val sx: Int
                val sy: Int
                when (normRot) {
                    90 -> {
                        sx = uy
                        sy = srcH - 1 - ux
                    }
                    180 -> {
                        sx = srcW - 1 - ux
                        sy = srcH - 1 - uy
                    }
                    270 -> {
                        sx = srcW - 1 - uy
                        sy = ux
                    }
                    else -> {
                        sx = ux
                        sy = uy
                    }
                }

                val yIdx = sy * yRowStride + sx
                val yVal = if (yIdx in 0 until ySize) (yBuf[yIdx].toInt() and 0xFF) else 0

                val uvx = sx shr 1
                val uvy = sy shr 1
                val uIdx = uvy * uRowStride + uvx * uPixelStride
                val vIdx = uvy * vRowStride + uvx * vPixelStride
                val uVal = (if (uIdx in 0 until uSize) (uBuf[uIdx].toInt() and 0xFF) else 128) - 128
                val vVal = (if (vIdx in 0 until vSize) (vBuf[vIdx].toInt() and 0xFF) else 128) - 128

                // BT.601 integer-approx YUV -> RGB
                val r = (yVal + ((359 * vVal) shr 8)).coerceIn(0, 255)
                val g = (yVal - ((88 * uVal + 183 * vVal) shr 8)).coerceIn(0, 255)
                val b = (yVal + ((454 * uVal) shr 8)).coerceIn(0, 255)

                val idx = dstRowBase + dx
                nchwBuf[idx] = r * INV_255
                nchwBuf[gOff + idx] = g * INV_255
                nchwBuf[bOff + idx] = b * INV_255
            }
        }
    }

    private class RawCandidate(
        val classId: Int,
        val conf: Float,
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float
    )

    private fun decodeYoloOutput(
        data: FloatArray,
        rows: Int,
        cols: Int,
        numClasses: Int,
        confThresh: Float,
        nmsThresh: Float,
        uprightW: Int,
        uprightH: Int,
        padLeft: Int,
        padTop: Int,
        scale: Float,
        allowedClasses: IntArray?
    ): List<Detection> {
        val numAttrs = 4 + numClasses
        val channelsFirst: Boolean
        val numAnchors: Int
        when {
            rows == numAttrs -> {
                channelsFirst = true
                numAnchors = cols
            }
            cols == numAttrs -> {
                channelsFirst = false
                numAnchors = rows
            }
            else -> return emptyList()
        }

        val candidates = ArrayList<RawCandidate>(32)
        val srcWf = uprightW.toFloat()
        val srcHf = uprightH.toFloat()
        val padLf = padLeft.toFloat()
        val padTf = padTop.toFloat()
        val invScale = 1f / scale

        for (i in 0 until numAnchors) {
            var bestCls = -1
            var bestScore = confThresh

            if (allowedClasses != null && allowedClasses.isNotEmpty()) {
                for (c in allowedClasses) {
                    if (c !in 0 until numClasses) continue
                    val score = if (channelsFirst) data[(4 + c) * cols + i] else data[i * cols + (4 + c)]
                    if (score > bestScore) {
                        bestScore = score
                        bestCls = c
                    }
                }
            } else {
                for (c in 0 until numClasses) {
                    val score = if (channelsFirst) data[(4 + c) * cols + i] else data[i * cols + (4 + c)]
                    if (score > bestScore) {
                        bestScore = score
                        bestCls = c
                    }
                }
            }

            if (bestCls < 0) continue

            val cxLb = if (channelsFirst) data[i] else data[i * cols]
            val cyLb = if (channelsFirst) data[cols + i] else data[i * cols + 1]
            val wLb = if (channelsFirst) data[2 * cols + i] else data[i * cols + 2]
            val hLb = if (channelsFirst) data[3 * cols + i] else data[i * cols + 3]

            if (wLb <= 0f || hLb <= 0f) continue

            val halfW = wLb * 0.5f
            val halfH = hLb * 0.5f
            val x1 = ((cxLb - halfW - padLf) * invScale).coerceIn(0f, srcWf)
            val y1 = ((cyLb - halfH - padTf) * invScale).coerceIn(0f, srcHf)
            val x2 = ((cxLb + halfW - padLf) * invScale).coerceIn(0f, srcWf)
            val y2 = ((cyLb + halfH - padTf) * invScale).coerceIn(0f, srcHf)

            if (x2 <= x1 || y2 <= y1) continue
            candidates.add(RawCandidate(bestCls, bestScore, x1, y1, x2, y2))
        }

        if (candidates.isEmpty()) return emptyList()
        candidates.sortByDescending { it.conf }

        val suppressed = BooleanArray(candidates.size)
        val results = ArrayList<Detection>(min(candidates.size, 64))

        for (i in candidates.indices) {
            if (suppressed[i]) continue
            val a = candidates[i]
            results.add(
                Detection(
                    classId = a.classId,
                    label = CocoLabels.labelOf(a.classId),
                    conf = a.conf,
                    cx = ((a.x1 + a.x2) * 0.5f) / srcWf,
                    cy = ((a.y1 + a.y2) * 0.5f) / srcHf,
                    w = (a.x2 - a.x1) / srcWf,
                    h = (a.y2 - a.y1) / srcHf
                )
            )
            for (j in i + 1 until candidates.size) {
                if (suppressed[j] || candidates[j].classId != a.classId) continue
                val b = candidates[j]
                if (computeIou(a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2) > nmsThresh) {
                    suppressed[j] = true
                }
            }
        }
        return results
    }

    private fun computeIou(
        ax1: Float, ay1: Float, ax2: Float, ay2: Float,
        bx1: Float, by1: Float, bx2: Float, by2: Float
    ): Float {
        val ix1 = max(ax1, bx1)
        val iy1 = max(ay1, by1)
        val ix2 = min(ax2, bx2)
        val iy2 = min(ay2, by2)
        val iw = max(0f, ix2 - ix1)
        val ih = max(0f, iy2 - iy1)
        val inter = iw * ih
        if (inter <= 0f) return 0f
        val areaA = max(0f, ax2 - ax1) * max(0f, ay2 - ay1)
        val areaB = max(0f, bx2 - bx1) * max(0f, by2 - by1)
        val union = areaA + areaB - inter
        return if (union > 0f) inter / union else 0f
    }
}
