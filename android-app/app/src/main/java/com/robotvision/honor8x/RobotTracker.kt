package com.robotvision.honor8x

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.tan

enum class MoveAction {
    STOP_STALE,
    SEARCH,
    FORWARD,
    FORWARD_LEFT,
    FORWARD_RIGHT,
    TURN_LEFT,
    TURN_RIGHT,
    BACK_UP,
    ARRIVED
}

data class DistanceEstimate(
    val distanceM: Float,
    val method: String,          // "H"=height, "W"=width, "G"=ground-plane, "C"=cropped
    val topClipped: Boolean,
    val bottomClipped: Boolean
)

data class TrackerConfig(
    val targetClassId: Int = 0,              // COCO 0 = "person"
    val minConf: Float = 0.40f,
    // Portrait defaults (Honor 8X rear camera auto-updates these via Camera2Controller).
    @Volatile var hfovDeg: Float = 53.0f,
    @Volatile var vfovDeg: Float = 67.0f,
    // Physical monocular distance model.
    @Volatile var assumedPersonHeightM: Float = 1.70f,
    @Volatile var assumedPersonWidthM: Float = 0.45f, // Natural torso/hip width; safe across 1.0-2.0 m
    @Volatile var cameraHeightM: Float = 0.0f,
    @Volatile var mountPitchRad: Float = 0.0f,
    @Volatile var distanceScale: Float = 0.917f, // Calibrated at 2.0 m on Honor 8X (raw median 2.18 m)
    // Move-towards-human control policy (meters / radians).
    @Volatile var targetDistanceM: Float = 1.20f,
    val distDeadbandM: Float = 0.20f,        // > 1.40 m => too far => move forward
    val tooCloseDistanceM: Float = 0.75f,    // < 0.75 m => back up gently
    val yawDeadbandRad: Float = 0.087f,      // ~5 deg centered deadband
    val turnFirstAngleRad: Float = 0.61f,    // ~35 deg => rotate before driving forward
    val kpLinearM: Float = 0.55f,            // m/s per meter of distance error
    val kpYaw: Float = 1.8f,                 // rad/s per rad of yaw error
    val maxForwardVelMS: Float = 0.65f,
    val maxReverseVelMS: Float = 0.20f,
    val maxYawRateRadS: Float = 1.2f,
    val nominalLegHeightM: Float = 0.24f,
    val emaAlpha: Float = 0.35f,
    val watchdogTimeoutMs: Long = 300L
)

data class RobotSetpoint(
    val linearVelMS: Float,                  // +forward, -backward
    val yawRateRadS: Float,                  // +left (CCW), -right (CW)
    val legHeightM: Float,
    val targetLocked: Boolean,               // bit 0 = HUMAN_LOCKED
    val stale: Boolean,                      // bit 1 = watchdog/stale
    val targetConf: Float = 0f,
    val yawErrRad: Float = 0f,
    val yawErrDeg: Float = 0f,
    val distanceM: Float = 0f,
    val distanceMethod: String = "",
    val boxSizePct: Float = 0f,
    val action: MoveAction = MoveAction.SEARCH,
    val arrived: Boolean = false,            // bit 2 = FLAG_ARRIVED
    val target: Detection? = null
)

/**
 * Onboard Search & Rescue human distance estimator, move-towards-human tracker,
 * and 10-byte CRC-8 binary MCU packet encoder.
 * Mirrors pi-vision/robot_vision/protocol.py, tracker_controller.py, and mcu_bridge.py.
 */
class RobotTracker(val cfg: TrackerConfig = TrackerConfig()) {

    companion object {
        const val PACKET_SIZE = 10
        const val HEADER_1: Byte = 0xAA.toByte()
        const val HEADER_2: Byte = 0x55.toByte()
        const val FLAG_TARGET_LOCKED = 0x01
        const val FLAG_STALE = 0x02
        const val FLAG_ARRIVED = 0x04

        private const val CLIP_MARGIN = 0.03f
        private const val MIN_DIST_M = 0.25f
        private const val MAX_DIST_M = 15.0f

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
         *   [2]    u8   flags (bit 0 = human_locked, bit 1 = stale, bit 2 = arrived)
         *   [3..4] i16  v_mm_s
         *   [5..6] i16  yaw_mrad_s
         *   [7..8] u16  height_mm
         *   [9]    u8   CRC-8 (poly 0x07, init 0x00) over bytes [2..8]
         */
        fun encodeMcuPacket(sp: RobotSetpoint): ByteArray {
            var flags = 0
            if (sp.targetLocked) flags = flags or FLAG_TARGET_LOCKED
            if (sp.stale) flags = flags or FLAG_STALE
            if (sp.arrived) flags = flags or FLAG_ARRIVED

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
    private var emaDistM: Float? = null

    @Synchronized
    fun updateCameraFov(hfovDeg: Float, vfovDeg: Float) {
        if (hfovDeg in 20f..140f && vfovDeg in 20f..140f) {
            cfg.hfovDeg = hfovDeg
            cfg.vfovDeg = vfovDeg
        }
    }

    @Synchronized
    fun updateDistanceConfig(targetDistanceM: Float? = null, distanceScale: Float? = null) {
        if (targetDistanceM != null && targetDistanceM in 0.4f..8.0f) {
            cfg.targetDistanceM = targetDistanceM
        }
        if (distanceScale != null && distanceScale in 0.2f..3.0f) {
            cfg.distanceScale = distanceScale
        }
    }

    @Synchronized
    fun updateCameraHeight(cameraHeightM: Float) {
        if (cameraHeightM in 0f..2.5f) {
            cfg.cameraHeightM = cameraHeightM
        }
    }

    @Synchronized
    fun resetFilter() {
        emaYaw = null
        emaDistM = null
    }

    fun safeStopSetpoint(): RobotSetpoint {
        return RobotSetpoint(
            linearVelMS = 0f,
            yawRateRadS = 0f,
            legHeightM = cfg.nominalLegHeightM,
            targetLocked = false,
            stale = true,
            action = MoveAction.STOP_STALE,
            arrived = false
        )
    }

    fun safeStopPacket(): ByteArray = encodeMcuPacket(safeStopSetpoint())

    fun estimateYawRad(det: Detection): Float {
        val halfHfovRad = Math.toRadians((cfg.hfovDeg * 0.5f).toDouble())
        val normX = (det.cx - 0.5f) * 2.0f
        return atan(normX * tan(halfHfovRad)).toFloat()
    }

    fun estimateDistance(det: Detection, imuPitchRad: Float = 0f): DistanceEstimate {
        val halfHfovRad = Math.toRadians((cfg.hfovDeg * 0.5f).toDouble())
        val halfVfovRad = Math.toRadians((cfg.vfovDeg * 0.5f).toDouble())
        val tanHalfH = tan(halfHfovRad).toFloat().coerceAtLeast(1e-3f)
        val tanHalfV = tan(halfVfovRad).toFloat().coerceAtLeast(1e-3f)

        val yTop = det.cy - det.h * 0.5f
        val yBottom = det.cy + det.h * 0.5f
        val xLeft = det.cx - det.w * 0.5f
        val xRight = det.cx + det.w * 0.5f

        val topClipped = yTop <= CLIP_MARGIN
        val bottomClipped = yBottom >= (1.0f - CLIP_MARGIN)
        val sideClipped = xLeft <= CLIP_MARGIN || xRight >= (1.0f - CLIP_MARGIN)

        val zHeight = cfg.assumedPersonHeightM / (2.0f * max(det.h, 0.02f) * tanHalfV)
        val zWidth = cfg.assumedPersonWidthM / (2.0f * max(det.w, 0.02f) * tanHalfH)

        var rawDist: Float
        var method: String

        if (!topClipped && !bottomClipped) {
            if (det.w > det.h * 0.75f) {
                // Sitting, crouching, or lying-down human: box is wide relative to height,
                // so fuse with width to keep "bigger box = closer" safe.
                rawDist = min(zHeight, zWidth)
                method = "W"
            } else {
                rawDist = zHeight
                method = "H"
            }
        } else if (cfg.cameraHeightM > 0.05f && !bottomClipped) {
            val bottomAngle = atan((yBottom - 0.5f) * 2.0f * tanHalfV) - cfg.mountPitchRad - imuPitchRad
            if (bottomAngle > 0.04f) {
                val zGround = cfg.cameraHeightM / tan(bottomAngle)
                rawDist = min(zHeight, zGround)
                method = "G"
            } else {
                rawDist = min(zHeight, zWidth)
                method = if (sideClipped) "C" else "W"
            }
        } else {
            rawDist = min(zHeight, zWidth)
            method = if (sideClipped) "C" else "W"
        }

        val scaled = (rawDist * cfg.distanceScale).coerceIn(MIN_DIST_M, MAX_DIST_M)
        return DistanceEstimate(
            distanceM = scaled,
            method = method,
            topClipped = topClipped,
            bottomClipped = bottomClipped
        )
    }

    fun annotateDetections(objs: List<Detection>, imuPitchRad: Float = 0f): List<Detection> {
        if (objs.isEmpty()) return objs
        return objs.map { d ->
            if (d.classId == cfg.targetClassId) {
                val est = estimateDistance(d, imuPitchRad)
                val yawDeg = Math.toDegrees(estimateYawRad(d).toDouble()).toFloat()
                d.copy(distM = est.distanceM, yawDeg = yawDeg)
            } else {
                d
            }
        }
    }

    @Synchronized
    fun compute(objs: List<Detection>, frameAgeMs: Long, imuPitchRad: Float = 0f): RobotSetpoint {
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
                stale = false,
                action = MoveAction.SEARCH,
                arrived = false
            )
        }

        val yawErrRad = estimateYawRad(target)
        val distEst = estimateDistance(target, imuPitchRad)

        val alpha = cfg.emaAlpha.coerceIn(0.05f, 1.0f)
        val curYaw = emaYaw
        val curDist = emaDistM
        val smoothYaw: Float
        val smoothDist: Float
        if (curYaw == null || curDist == null) {
            smoothYaw = yawErrRad
            smoothDist = distEst.distanceM
        } else {
            smoothYaw = alpha * yawErrRad + (1f - alpha) * curYaw
            smoothDist = alpha * distEst.distanceM + (1f - alpha) * curDist
        }
        emaYaw = smoothYaw
        emaDistM = smoothDist

        val yawErrDeg = Math.toDegrees(smoothYaw.toDouble()).toFloat()
        val absYaw = abs(smoothYaw)

        // Positive yawErr (human on right, cx > 0.5) -> negative yawRate (turn right / CW).
        val yawRate = if (absYaw < cfg.yawDeadbandRad) {
            0f
        } else {
            (-cfg.kpYaw * smoothYaw).coerceIn(-cfg.maxYawRateRadS, cfg.maxYawRateRadS)
        }

        val farThreshold = cfg.targetDistanceM + cfg.distDeadbandM
        val linVel: Float
        val arrived: Boolean
        val action: MoveAction

        when {
            smoothDist < cfg.tooCloseDistanceM -> {
                val err = smoothDist - cfg.tooCloseDistanceM  // negative -> reverse
                linVel = (cfg.kpLinearM * err).coerceIn(-cfg.maxReverseVelMS, 0f)
                arrived = false
                action = MoveAction.BACK_UP
            }
            smoothDist > farThreshold -> {
                arrived = false
                if (absYaw >= cfg.turnFirstAngleRad) {
                    // Turn toward human first before driving forward.
                    linVel = 0f
                    action = if (smoothYaw < 0f) MoveAction.TURN_LEFT else MoveAction.TURN_RIGHT
                } else {
                    val distErr = smoothDist - cfg.targetDistanceM
                    val turnScale = cos(smoothYaw).coerceIn(0.3f, 1.0f)
                    linVel = (cfg.kpLinearM * distErr * turnScale).coerceIn(0f, cfg.maxForwardVelMS)
                    action = when {
                        yawRate > 0f -> MoveAction.FORWARD_LEFT
                        yawRate < 0f -> MoveAction.FORWARD_RIGHT
                        else -> MoveAction.FORWARD
                    }
                }
            }
            else -> {
                // Inside comfortable stop band [tooCloseDistanceM, targetDistanceM + distDeadbandM].
                linVel = 0f
                if (yawRate > 0f) {
                    arrived = false
                    action = MoveAction.TURN_LEFT
                } else if (yawRate < 0f) {
                    arrived = false
                    action = MoveAction.TURN_RIGHT
                } else {
                    arrived = true
                    action = MoveAction.ARRIVED
                }
            }
        }

        return RobotSetpoint(
            linearVelMS = linVel,
            yawRateRadS = yawRate,
            legHeightM = cfg.nominalLegHeightM,
            targetLocked = true,
            stale = false,
            targetConf = target.conf,
            yawErrRad = smoothYaw,
            yawErrDeg = yawErrDeg,
            distanceM = smoothDist,
            distanceMethod = distEst.method,
            boxSizePct = max(target.w, target.h) * 100f,
            action = action,
            arrived = arrived,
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
