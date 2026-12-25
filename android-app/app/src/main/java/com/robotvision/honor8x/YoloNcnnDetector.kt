package com.robotvision.honor8x

import android.content.res.AssetManager
import android.media.Image
import android.util.Log

class YoloNcnnDetector {
    companion object {
        private const val TAG = "YoloNcnnDetector"
        private const val FLOATS_PER_DET = 6

        @Volatile
        private var nativeLoaded = false

        init {
            try {
                System.loadLibrary("robotvision")
                nativeLoaded = true
            } catch (e: UnsatisfiedLinkError) {
                Log.e(TAG, "Failed to load native library 'robotvision'", e)
                nativeLoaded = false
            }
        }
    }

    private var nativeHandle: Long = 0L
    private val outMeta = IntArray(2)

    val isReady: Boolean
        get() = nativeLoaded && nativeHandle != 0L

    fun init(
        assetManager: AssetManager,
        paramPath: String = "model.ncnn.param",
        binPath: String = "model.ncnn.bin",
        inputSize: Int = 320,
        numClasses: Int = CocoLabels.COUNT,
        numThreads: Int = 4
    ): Boolean {
        if (!nativeLoaded) {
            Log.e(TAG, "Native library not loaded.")
            return false
        }
        if (!assetExists(assetManager, paramPath) || !assetExists(assetManager, binPath)) {
            Log.w(TAG, "Missing model assets ($paramPath / $binPath).")
            return false
        }
        release()
        nativeHandle = nativeInit(assetManager, paramPath, binPath, inputSize, numClasses, numThreads)
        return nativeHandle != 0L
    }

    fun detect(
        image: Image,
        rotationDeg: Int,
        confThresh: Float,
        nmsThresh: Float,
        allowedClasses: IntArray?
    ): Pair<List<Detection>, Pair<Int, Int>> {
        if (!isReady) {
            return Pair(emptyList(), Pair(image.width, image.height))
        }

        val planes = image.planes
        if (planes.size < 3) {
            return Pair(emptyList(), Pair(image.width, image.height))
        }

        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]

        outMeta[0] = image.width
        outMeta[1] = image.height

        val raw = nativeDetectYuv(
            nativeHandle,
            yPlane.buffer, yPlane.rowStride,
            uPlane.buffer, uPlane.rowStride, uPlane.pixelStride,
            vPlane.buffer, vPlane.rowStride, vPlane.pixelStride,
            image.width, image.height,
            rotationDeg,
            confThresh,
            nmsThresh,
            allowedClasses,
            outMeta
        )

        val count = raw.size / FLOATS_PER_DET
        val detections = ArrayList<Detection>(count)
        for (i in 0 until count) {
            val base = i * FLOATS_PER_DET
            val classId = raw[base].toInt()
            detections.add(
                Detection(
                    classId = classId,
                    label = CocoLabels.labelOf(classId),
                    conf = raw[base + 1],
                    cx = raw[base + 2],
                    cy = raw[base + 3],
                    w = raw[base + 4],
                    h = raw[base + 5]
                )
            )
        }
        return Pair(detections, Pair(outMeta[0], outMeta[1]))
    }

    fun release() {
        val handle = nativeHandle
        if (handle != 0L && nativeLoaded) {
            nativeHandle = 0L
            nativeRelease(handle)
        }
    }

    private fun assetExists(mgr: AssetManager, path: String): Boolean {
        return try {
            mgr.open(path).use { true }
        } catch (_: Exception) {
            false
        }
    }

    private external fun nativeInit(
        assetManager: AssetManager,
        paramPath: String,
        binPath: String,
        inputSize: Int,
        numClasses: Int,
        numThreads: Int
    ): Long

    private external fun nativeDetectYuv(
        handle: Long,
        yBuffer: java.nio.ByteBuffer, yRowStride: Int,
        uBuffer: java.nio.ByteBuffer, uRowStride: Int, uPixelStride: Int,
        vBuffer: java.nio.ByteBuffer, vRowStride: Int, vPixelStride: Int,
        width: Int, height: Int,
        rotationDeg: Int,
        confThresh: Float,
        nmsThresh: Float,
        allowedClasses: IntArray?,
        outMeta: IntArray
    ): FloatArray

    private external fun nativeRelease(handle: Long)
}
