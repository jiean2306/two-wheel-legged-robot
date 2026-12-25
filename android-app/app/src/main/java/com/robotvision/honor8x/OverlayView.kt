package com.robotvision.honor8x

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import java.util.Locale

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
        color = Color.argb(200, 0, 0, 0)
        style = Paint.Style.FILL
    }

    private val textPaint = Paint().apply {
        color = Color.parseColor("#66BBFF")
        textSize = 32f
        isAntiAlias = true
    }

    private val targetTextPaint = Paint().apply {
        color = Color.parseColor("#00FF66")
        textSize = 36f
        isFakeBoldText = true
        isAntiAlias = true
    }

    private val centerLinePaint = Paint().apply {
        color = Color.argb(120, 255, 255, 255)
        strokeWidth = 2f
    }

    private val crosshairPaint = Paint().apply {
        color = Color.argb(160, 0, 255, 102)
        strokeWidth = 3f
    }

    @Volatile
    private var detections: List<Detection> = emptyList()

    @Volatile
    private var lockedTarget: Detection? = null

    @Volatile
    var drawEnabled: Boolean = true

    fun updateDetections(objs: List<Detection>, target: Detection? = null) {
        detections = objs
        lockedTarget = target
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

        val locked = lockedTarget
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
                String.format(Locale.US, "TARGET: %s %.0f%%", d.label, d.conf * 100f)
            } else {
                String.format(Locale.US, "%s %.0f%%", d.label, d.conf * 100f)
            }
            val tw = tPaint.measureText(label)
            val boxH = if (isLocked) 46f else 42f
            val textTop = (top - boxH).coerceAtLeast(0f)
            canvas.drawRect(left, textTop, left + tw + 18f, textTop + boxH, textBgPaint)
            canvas.drawText(label, left + 9f, textTop + boxH - 12f, tPaint)
        }
    }
}
