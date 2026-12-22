package com.m51.crystalcam.camera

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Stamps a non-destructive Leica / Hasselblad / Alpha Pro Gallery Frame (~7% height card)
 * appended below the full-resolution photo without covering any image pixels.
 * Displays sensor title (IMX682 / IMX616), MP badge (64MP / 32MP / 16MP / 8MP),
 * focal length, aperture, shutter speed, ISO, and active 3D LUT color palette dots.
 */
object PhotoWatermarkRenderer {

    fun applyLeicaGalleryFrame(
        source: Bitmap,
        exif: ExifMetadata,
        activeLookLabel: String,
        sensorTitle: String = "IMX682",
        megapixelBadge: String = "16MP",
        lutPaletteColors: IntArray = intArrayOf()
    ): Bitmap {
        val w = source.width
        val h = source.height
        // Non-destructive ~7% height card appended strictly below the photo
        val barHeight = (h * 0.072f).roundToInt().coerceIn(88, 380)
        val out = Bitmap.createBitmap(w, h + barHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)

        // Draw original photo untouched at top
        canvas.drawBitmap(source, 0f, 0f, null)

        // Crisp museum-matte gallery card background
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            style = Paint.Style.FILL
        }
        canvas.drawRect(0f, h.toFloat(), w.toFloat(), (h + barHeight).toFloat(), bgPaint)

        // Subtle top hairline separator
        val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(228, 231, 236)
            strokeWidth = (barHeight * 0.014f).coerceAtLeast(1.5f)
        }
        canvas.drawLine(0f, h.toFloat(), w.toFloat(), h.toFloat(), linePaint)

        val padX = (w * 0.038f).coerceAtLeast(26f)
        val centerY = h + barHeight * 0.50f

        val titleSize = (barHeight * 0.25f).coerceIn(20f, 78f)
        val subSize = (barHeight * 0.165f).coerceIn(14f, 48f)

        val brandBold = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(18, 20, 24)
            textSize = titleSize
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            letterSpacing = 0.06f
        }
        val brandAccent = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(214, 152, 0) // Brushed Leica/Hasselblad gold accent
            textSize = titleSize
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            letterSpacing = 0.05f
        }
        val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(108, 114, 124)
            textSize = subSize
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
            letterSpacing = 0.04f
        }

        val topBaseline = centerY - barHeight * 0.05f
        val botBaseline = centerY + barHeight * 0.27f

        // Left side: SAMSUNG M51 · IMX682 [64MP] + active 3D LUT / XML profile
        val leftMain = "SAMSUNG M51"
        val dotSep = "  ·  "
        val sensorText = sensorTitle.ifBlank { "IMX682" }
        canvas.drawText(leftMain, padX, topBaseline, brandBold)
        val w1 = brandBold.measureText(leftMain)
        canvas.drawText(dotSep, padX + w1, topBaseline, brandAccent)
        val w2 = brandAccent.measureText(dotSep)
        canvas.drawText(sensorText, padX + w1 + w2, topBaseline, brandBold)
        val w3 = brandBold.measureText(sensorText)

        // Compact high-contrast MP pill badge (e.g. 64MP / 32MP / 16MP / 8MP)
        val badgeText = megapixelBadge.ifBlank { "16MP" }
        val badgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(24, 28, 34)
            textSize = (subSize * 0.92f)
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        }
        val badgeTextW = badgePaint.measureText(badgeText)
        val badgePadH = titleSize * 0.34f
        val badgeLeft = padX + w1 + w2 + w3 + titleSize * 0.45f
        val badgeTop = topBaseline - titleSize * 0.78f
        val badgeBottom = topBaseline + titleSize * 0.14f
        val badgeRect = RectF(badgeLeft, badgeTop, badgeLeft + badgeTextW + badgePadH * 2f, badgeBottom)
        val badgeStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(38, 42, 50)
            style = Paint.Style.STROKE
            strokeWidth = (barHeight * 0.015f).coerceAtLeast(1.8f)
        }
        val cornerR = (barHeight * 0.06f).coerceAtLeast(6f)
        canvas.drawRoundRect(badgeRect, cornerR, cornerR, badgeStroke)
        canvas.drawText(badgeText, badgeLeft + badgePadH, topBaseline - titleSize * 0.12f, badgePaint)

        val safeLook = activeLookLabel.ifBlank { "M51 CrystalClear Pro" }
        canvas.drawText(safeLook, padX, botBaseline, subPaint)

        // Right side: Live EXIF telemetry (e.g. 26mm  f/1.8  1/100s  ISO 100) + timestamp
        val eqFocalMm = estimate35mmEquiv(exif.focalLengthMm)
        val apertureStr = String.format(Locale.US, "f/%.1f", exif.aperture)
        val shutterStr = CameraFormatters.formatShutter(exif.exposureTimeNs ?: 16_666_666L)
        val isoStr = "ISO ${exif.iso ?: 100}"
        val exifLine = "${eqFocalMm}mm   $apertureStr   $shutterStr   $isoStr"
        val dateLine = SimpleDateFormat("yyyy.MM.dd  HH:mm", Locale.US).format(Date())

        val rightTelemetryPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(22, 26, 32)
            textSize = (titleSize * 0.88f)
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            textAlign = Paint.Align.RIGHT
        }
        val rightDatePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(118, 124, 134)
            textSize = subSize
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL)
            textAlign = Paint.Align.RIGHT
        }

        val rightX = w - padX
        canvas.drawText(exifLine, rightX, topBaseline, rightTelemetryPaint)
        canvas.drawText(dateLine, rightX, botBaseline, rightDatePaint)

        // Vertical hairline divider to the left of EXIF block
        val exifWidth = rightTelemetryPaint.measureText(exifLine)
        val divX = (rightX - exifWidth - padX * 0.45f).coerceAtLeast(w * 0.52f)
        val dividerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(212, 216, 222)
            strokeWidth = (barHeight * 0.014f).coerceAtLeast(2f)
        }
        canvas.drawLine(divX, h + barHeight * 0.22f, divX, h + barHeight * 0.78f, dividerPaint)

        // Active 3D LUT Color Palette Dots (or iconic Leica/Alpha optical palette) beside divider
        val palette = if (lutPaletteColors.isNotEmpty()) {
            lutPaletteColors
        } else {
            intArrayOf(
                Color.rgb(218, 41, 28),
                Color.rgb(214, 152, 0),
                Color.rgb(46, 90, 136)
            )
        }
        val dotRadius = (barHeight * 0.052f).coerceIn(4.5f, 15f)
        val dotSpacing = dotRadius * 2.55f
        val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        val dotRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(220, 224, 230)
            style = Paint.Style.STROKE
            strokeWidth = (barHeight * 0.008f).coerceAtLeast(1f)
        }
        var dotX = divX - padX * 0.34f
        val minDotX = badgeRect.right + padX * 0.35f
        for (idx in palette.indices.reversed()) {
            if (dotX - dotRadius < minDotX) break
            dotPaint.color = palette[idx]
            canvas.drawCircle(dotX, centerY, dotRadius, dotPaint)
            canvas.drawCircle(dotX, centerY, dotRadius, dotRingPaint)
            dotX -= dotSpacing
        }

        return out
    }

    private fun estimate35mmEquiv(physicalMm: Float): Int {
        // Galaxy M51 main IMX682 (~5.4mm -> 26mm equiv), Front IMX616 (~3.7mm -> 26mm), UW (~1.8mm -> 13mm), Macro (~2.2mm -> 24mm)
        return when {
            physicalMm <= 2.1f -> 13
            physicalMm <= 3.2f -> 24
            physicalMm >= 7.0f -> 52
            else -> 26
        }
    }
}
