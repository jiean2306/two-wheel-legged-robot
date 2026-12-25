package com.robotvision.honor8x

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.tan

data class TrackerConfig(
    val targetClassId: Int = 0,          // COCO 0 = "person"
    val minConf: Float = 0.40f,
    val hfovDeg: Float = 66.0f,
    val targetBboxH: Float = 0.55f,      // Stop safely in front of detected human
    val distDeadband: Float = 0.04f,
    val yawDeadbandRad: Float = 0.04f,
    val kpLinear: Float = 1.4f,          // m/s per unit bbox height error
    val kpYaw: Float = 1.8f,             // rad/s per rad yaw error
    val maxForwardVelMS: Float = 0.65f,
    val maxReverseVelMS: Float = 0.20f,
    val maxYawRateRadS: Float = 1.2f,
    val nominalLegHeightM: Float = 0.24f,
    val emaAlpha: Float = 0.35f,
    val watchdogTimeoutMs: Long = 300L
)

data class RobotSetpoint(
    val linearVelMS: Float,              // +forward, -backward
    val yawRateRadS: Float,              // +left (CCW), -right (CW)
    val legHeightM: Float,
    val targetLocked: Boolean,           // bit 0 = HUMAN_LOCKED
    val stale: Boolean,                  // bit 1 = watchdog/stale
    val targetConf: Float = 0f,
    val yawErrRad: Float = 0f,
    val target: Detection? = null
)

/**
 * Onboard Search & Rescue human tracker + 10-byte CRC-8 binary MCU packet encoder.
 * Ports pi-vision/robot_vision/protocol.py, tracker_controller.py, and mcu_bridge.py.
 */
class RobotTracker(val cfg: TrackerConfig = TrackerConfig()) {

    companion object {
        const val PACKET_SIZE = 10
        const val HEADER_1: Byte = 0xAA.toByte()
        const val HEADER_2: Byte = 0x55.toByte()
        const val FLAG_TARGET_LOCKED = 0x01
        const val FLAG_STALE = 0x02

        fun crc8(data: ByteArray, offset: Int, length: Int, poly: Int = 0x07, init: Int = 0x00): Int {
            var crc = init and 0xFF
            for (i in offset until (offset + length)) {
                crc = crc xor (data[i].toInt() and 0xFF)
                for (bit in 0 until 8) {
                    crc = if ((crc and 0x80) != 0) {
                        ((crc shl 1) xor poly) and 0xFF
                    } else {
                        (crc shl 1) and 0xFF
                    }
                }
            }
            return crc
        }

        /**
         * Encodes a 10-byte little-endian UART packet (<BBBhhHB):
         *   [0]    0xAA
         *   [1]    0x55
         *   [2]    u8   flags (bit 0 = human_locked, bit 1 = stale)
         *   [3..4] i16  v_mm_s
         *   [5..6] i16  yaw_mrad_s
         *   [7..8] u16  height_mm
         *   [9]    u8   CRC-8 (poly 0x07, init 0x00) over bytes [2..8]
         */
        fun encodeMcuPacket(sp: RobotSetpoint): ByteArray {
            var flags = 0
            if (sp.targetLocked) flags = flags or FLAG_TARGET_LOCKED
            if (sp.stale) flags = flags or FLAG_STALE

            val vMmS = (sp.linearVelMS * 1000f).roundToInt().coerceIn(-32768, 32767)
            val yawMradS = (sp.yawRateRadS * 1000f).roundToInt().coerceIn(-32768, 32767)
            val heightMm = (sp.legHeightM * 1000f).roundToInt().coerceIn(0, 65535)

            val buf = ByteArray(PACKET_SIZE)
            val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
            bb.put(HEADER_1)
            bb.put(HEADER_2)
            bb.put(flags.toByte())
            bb.putShort(vMmS.toShort())
            bb.putShort(yawMradS.toShort())
            bb.putShort(heightMm.toShort())
            val ck = crc8(buf, 2, 7)
            bb.put(ck.toByte())
            return buf
        }
    }

    private var emaYaw: Float? = null
    private var emaH: Float? = null

    @Synchronized
    fun resetFilter() {
        emaYaw = null
        emaH = null
    }

    fun safeStopSetpoint(): RobotSetpoint {
        return RobotSetpoint(
            linearVelMS = 0f,
            yawRateRadS = 0f,
            legHeightM = cfg.nominalLegHeightM,
            targetLocked = false,
            stale = true
        )
    }

    fun safeStopPacket(): ByteArray = encodeMcuPacket(safeStopSetpoint())

    @Synchronized
    fun compute(objs: List<Detection>, frameAgeMs: Long): RobotSetpoint {
        if (frameAgeMs > cfg.watchdogTimeoutMs) {
            resetFilter()
            return safeStopSetpoint()
        }

        val target = selectTarget(objs)
        if (target == null) {
            resetFilter()
            return RobotSetpoint(
                linearVelMS = 0f,
                yawRateRadS = 0f,
                legHeightM = cfg.nominalLegHeightM,
                targetLocked = false,
                stale = false
            )
        }

        val halfHfovRad = Math.toRadians((cfg.hfovDeg * 0.5f).toDouble())
        val normX = (target.cx - 0.5f) * 2.0f
        val yawErrRad = atan(normX * tan(halfHfovRad)).toFloat()

        val alpha = cfg.emaAlpha.coerceIn(0.05f, 1.0f)
        val curYaw = emaYaw
        val curH = emaH
        val smoothYaw: Float
        val smoothH: Float
        if (curYaw == null || curH == null) {
            smoothYaw = yawErrRad
            smoothH = target.h
        } else {
            smoothYaw = alpha * yawErrRad + (1f - alpha) * curYaw
            smoothH = alpha * target.h + (1f - alpha) * curH
        }
        emaYaw = smoothYaw
        emaH = smoothH

        // Positive yawErr (human on right, cx > 0.5) -> negative yawRate (turn right / CW).
        val yawRate = if (abs(smoothYaw) < cfg.yawDeadbandRad) {
            0f
        } else {
            (-cfg.kpYaw * smoothYaw).coerceIn(-cfg.maxYawRateRadS, cfg.maxYawRateRadS)
        }

        // Positive distErr (human appears smaller than desired) -> move forward (+v).
        val distErr = cfg.targetBboxH - smoothH
        val linVel = if (abs(distErr) < cfg.distDeadband) {
            0f
        } else {
            (cfg.kpLinear * distErr).coerceIn(-cfg.maxReverseVelMS, cfg.maxForwardVelMS)
        }

        return RobotSetpoint(
            linearVelMS = linVel,
            yawRateRadS = yawRate,
            legHeightM = cfg.nominalLegHeightM,
            targetLocked = true,
            stale = false,
            targetConf = target.conf,
            yawErrRad = smoothYaw,
            target = target
        )
    }

    private fun selectTarget(objs: List<Detection>): Detection? {
        var best: Detection? = null
        var bestScore = -1f
        for (d in objs) {
            if (d.classId != cfg.targetClassId) continue
            if (d.conf < cfg.minConf) continue
            val area = max(d.w * d.h, 1e-4f)
            val score = d.conf * area
            if (score > bestScore) {
                bestScore = score
                best = d
            }
        }
        return best
    }
}
