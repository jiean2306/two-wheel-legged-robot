package com.robotvision.honor8x

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import java.util.Locale
import kotlin.math.abs

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val boxPaint = Paint().apply {
        color = Color.parseColor("#66BBFF")
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
    }

    private val targetBoxPaint = Paint().apply {
        color = Color.parseColor("#00FF66")
        style = Paint.Style.STROKE
        strokeWidth = 8f
        isAntiAlias = true
    }

    private val textBgPaint = Paint().apply {
        color = Color.argb(205, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val textPaint = Paint().apply {
        color = Color.parseColor("#66BBFF")
        textSize = 30f
        isAntiAlias = true
    }

    private val targetTextPaint = Paint().apply {
        color = Color.parseColor("#00FF66")
        textSize = 34f
        isFakeBoldText = true
        isAntiAlias = true
    }

    private val centerLinePaint = Paint().apply {
        color = Color.argb(115, 255, 255, 255)
        strokeWidth = 2f
    }

    private val crosshairPaint = Paint().apply {
        color = Color.argb(175, 0, 255, 102)
        strokeWidth = 3f
    }

    private val arrowPaint = Paint().apply {
        color = Color.parseColor("#00FF66")
        style = Paint.Style.STROKE
        strokeWidth = 6f
        isAntiAlias = true
    }

    private val pillBgPaint = Paint().apply {
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    private val pillTextPaint = Paint().apply {
        color = Color.WHITE
        textSize = 34f
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
        isAntiAlias = true
    }

    private val pillRect = RectF()

    @Volatile
    private var detections: List<Detection> = emptyList()

    @Volatile
    private var currentSetpoint: RobotSetpoint? = null

    @Volatile
    var drawEnabled: Boolean = true

    @Volatile
    var topInsetPx: Float = 0f

    fun updateDetections(objs: List<Detection>, setpoint: RobotSetpoint? = null) {
        detections = objs
        currentSetpoint = setpoint
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (!drawEnabled) return

        val vw = width.toFloat()
        val vh = height.toFloat()
        val midX = vw * 0.5f
        val midY = vh * 0.5f

        // Vertical robot center reference line + center crosshair.
        canvas.drawLine(midX, 0f, midX, vh, centerLinePaint)
        canvas.drawLine(midX - 24f, midY, midX + 24f, midY, crosshairPaint)
        canvas.drawLine(midX, midY - 24f, midX, midY + 24f, crosshairPaint)

        val sp = currentSetpoint
        val locked = sp?.target

        for (d in detections) {
            val isLocked = locked != null &&
                d.classId == locked.classId &&
                d.cx == locked.cx &&
                d.cy == locked.cy &&
                d.w == locked.w &&
                d.h == locked.h

            val left = (d.cx - d.w * 0.5f) * vw
            val top = (d.cy - d.h * 0.5f) * vh
            val right = (d.cx + d.w * 0.5f) * vw
            val bottom = (d.cy + d.h * 0.5f) * vh

            val bPaint = if (isLocked) targetBoxPaint else boxPaint
            val tPaint = if (isLocked) targetTextPaint else textPaint
            canvas.drawRect(left, top, right, bottom, bPaint)

            val label = if (isLocked) {
                val activeSp = sp!!
                val side = formatSide(activeSp.yawErrDeg)
                String.format(
                    Locale.US,
                    "HUMAN %.0f%% | %.1fm | BOX %.0f%% | %s",
                    d.conf * 100f,
                    activeSp.distanceM,
                    activeSp.boxSizePct,
                    side
                )
            } else if (d.distM != null) {
                String.format(Locale.US, "%s %.0f%% | %.1fm", d.label, d.conf * 100f, d.distM)
            } else {
                String.format(Locale.US, "%s %.0f%%", d.label, d.conf * 100f)
            }

            val tw = tPaint.measureText(label)
            val boxH = if (isLocked) 46f else 40f
            // Keep label inside visible frame and clear of the top HUD bar.
            val minTop = topInsetPx.coerceAtLeast(0f)
            val rawTop = if (top >= boxH) (top - boxH) else top
            val textTop = rawTop.coerceIn(minTop, (vh - boxH).coerceAtLeast(minTop))
            val textLeft = left.coerceIn(0f, (vw - tw - 18f).coerceAtLeast(0f))
            canvas.drawRect(textLeft, textTop, textLeft + tw + 18f, textTop + boxH, textBgPaint)
            canvas.drawText(label, textLeft + 9f, textTop + boxH - 12f, tPaint)

            if (isLocked) {
                val targetX = d.cx * vw
                val dx = targetX - midX
                if (abs(dx) > vw * 0.04f) {
                    val arrowY = (d.cy * vh).coerceIn(vh * 0.2f, vh * 0.72f)
                    canvas.drawLine(midX, arrowY, targetX, arrowY, arrowPaint)
                    val dir = if (dx > 0f) -1f else 1f
                    canvas.drawLine(targetX, arrowY, targetX + dir * 22f, arrowY - 14f, arrowPaint)
                    canvas.drawLine(targetX, arrowY, targetX + dir * 22f, arrowY + 14f, arrowPaint)
                }
            }
        }

        if (sp != null) {
            drawActionPill(canvas, vw, vh, sp)
        }
    }

    private fun drawActionPill(canvas: Canvas, vw: Float, vh: Float, sp: RobotSetpoint) {
        val side = formatSide(sp.yawErrDeg)
        val (text, bgColor) = when (sp.action) {
            MoveAction.STOP_STALE -> "STOPPED (NO FRESH FRAME)" to Color.argb(215, 110, 110, 110)
            MoveAction.SEARCH -> "○ SEARCHING FOR HUMAN..." to Color.argb(200, 50, 60, 75)
            MoveAction.FORWARD -> String.format(Locale.US, "▲ MOVE FORWARD (%.1fm)", sp.distanceM) to Color.argb(220, 0, 145, 70)
            MoveAction.FORWARD_LEFT -> String.format(Locale.US, "↖ FORWARD + LEFT (%.1fm | %s)", sp.distanceM, side) to Color.argb(220, 0, 130, 170)
            MoveAction.FORWARD_RIGHT -> String.format(Locale.US, "↗ FORWARD + RIGHT (%.1fm | %s)", sp.distanceM, side) to Color.argb(220, 0, 130, 170)
            MoveAction.TURN_LEFT -> String.format(Locale.US, "◀ TURN LEFT (%.1fm | %s)", sp.distanceM, side) to Color.argb(220, 190, 120, 0)
            MoveAction.TURN_RIGHT -> String.format(Locale.US, "▶ TURN RIGHT (%.1fm | %s)", sp.distanceM, side) to Color.argb(220, 190, 120, 0)
            MoveAction.BACK_UP -> String.format(Locale.US, "▼ TOO CLOSE — BACK UP (%.1fm)", sp.distanceM) to Color.argb(220, 195, 45, 45)
            MoveAction.ARRIVED -> String.format(Locale.US, "● ARRIVED / HOLD (%.1fm)", sp.distanceM) to Color.argb(225, 0, 170, 90)
        }

        val padH = 26f
        val pillH = 62f
        val tw = pillTextPaint.measureText(text)
        val pillW = (tw + padH * 2f).coerceAtMost(vw - 24f)
        // Sit comfortably above the bottom button bar (~155dp on Honor 8X).
        val density = resources.displayMetrics.density
        val bottomClearance = 152f * density
        val top = (vh - bottomClearance - pillH).coerceAtLeast(80f * density)
        val left = (vw - pillW) * 0.5f

        pillRect.set(left, top, left + pillW, top + pillH)
        pillBgPaint.color = bgColor
        canvas.drawRoundRect(pillRect, 18f, 18f, pillBgPaint)
        val textY = top + pillH * 0.5f - (pillTextPaint.descent() + pillTextPaint.ascent()) * 0.5f
        canvas.drawText(text, vw * 0.5f, textY, pillTextPaint)
    }

    private fun formatSide(yawErrDeg: Float): String {
        return when {
            yawErrDeg < -5.0f -> String.format(Locale.US, "L %.0f°", abs(yawErrDeg))
            yawErrDeg > 5.0f -> String.format(Locale.US, "R %.0f°", abs(yawErrDeg))
            else -> "CTR"
        }
    }
}
