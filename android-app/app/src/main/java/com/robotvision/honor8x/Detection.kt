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
    val h: Float
)

data class FrameResult(
    val seq: Long,
    val tsMs: Long,
    val fps: Float,
    val infMs: Float,
    val imgW: Int,
    val imgH: Int,
    val objs: List<Detection>
) {
    fun toNdjsonLine(): String {
        val sb = StringBuilder(128 + objs.size * 96)
        sb.append("{\"seq\":").append(seq)
            .append(",\"ts_ms\":").append(tsMs)
            .append(",\"fps\":").append(String.format(Locale.US, "%.1f", fps))
            .append(",\"inf_ms\":").append(String.format(Locale.US, "%.1f", infMs))
            .append(",\"img_w\":").append(imgW)
            .append(",\"img_h\":").append(imgH)
            .append(",\"objs\":[")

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
                .append('}')
        }
        sb.append("]}")
        return sb.toString()
    }
}
