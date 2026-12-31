package com.robotvision.honor8x

import java.util.Locale

data class Detection(
    val classId: Int,
    val label: String,
    val conf: Float,
    // Normalized [0.0, 1.0] coordinates in upright frame.
    val cx: Float,
    val cy: Float,
    val w: Float,
    val h: Float,
    val distM: Float? = null,
    val yawDeg: Float? = null
)

data class FrameResult(
    val seq: Long,
    val tsMs: Long,
    val fps: Float,
    val infMs: Float,
    val imgW: Int,
    val imgH: Int,
    val objs: List<Detection>,
    val action: String? = null
) {
    fun toNdjsonLine(): String {
        val sb = StringBuilder(144 + objs.size * 128)
        sb.append("{\"seq\":").append(seq)
            .append(",\"ts_ms\":").append(tsMs)
            .append(",\"fps\":").append(String.format(Locale.US, "%.1f", fps))
            .append(",\"inf_ms\":").append(String.format(Locale.US, "%.1f", infMs))
            .append(",\"img_w\":").append(imgW)
            .append(",\"img_h\":").append(imgH)
        if (action != null) {
            val safeAction = action.replace("\\", "\\\\").replace("\"", "\\\"")
            sb.append(",\"action\":\"").append(safeAction).append('"')
        }
        sb.append(",\"objs\":[")

        for (i in objs.indices) {
            if (i > 0) sb.append(',')
            val o = objs[i]
            val safeLabel = o.label.replace("\\", "\\\\").replace("\"", "\\\"")
            sb.append("{\"cls\":").append(o.classId)
                .append(",\"label\":\"").append(safeLabel)
                .append("\",\"conf\":").append(String.format(Locale.US, "%.3f", o.conf))
                .append(",\"cx\":").append(String.format(Locale.US, "%.4f", o.cx))
                .append(",\"cy\":").append(String.format(Locale.US, "%.4f", o.cy))
                .append(",\"w\":").append(String.format(Locale.US, "%.4f", o.w))
                .append(",\"h\":").append(String.format(Locale.US, "%.4f", o.h))
            if (o.distM != null) {
                sb.append(",\"dist_m\":").append(String.format(Locale.US, "%.2f", o.distM))
            }
            if (o.yawDeg != null) {
                sb.append(",\"yaw_deg\":").append(String.format(Locale.US, "%.1f", o.yawDeg))
            }
            sb.append('}')
        }
        sb.append("]}")
        return sb.toString()
    }
}
