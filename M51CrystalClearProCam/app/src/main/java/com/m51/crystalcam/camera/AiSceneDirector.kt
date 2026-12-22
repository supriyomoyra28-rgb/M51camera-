package com.m51.crystalcam.camera

import kotlin.math.max

enum class AiSceneType(val badgeLabel: String) {
    AUTO("AI"),
    PORTRAIT("AI: Portrait"),
    MACRO("AI: Macro"),
    NIGHT_HDR("AI: Night HDR+"),
    BACKLIGHT("AI: Backlight"),
    NATURE("AI: Nature")
}

data class AiSceneState(
    val enabled: Boolean = true,
    val scene: AiSceneType = AiSceneType.AUTO,
    val faceCount: Int = 0,
    val gyroAntiBlurArmed: Boolean = false
)

/**
 * 3 Hz Hysteresis AI Scene Director (v5.3.0):
 * Uses native Camera2 telemetry (focus diopters, hardware ISP face count, ISO, and 10 Hz RGB histogram)
 * with 4-tick (~1.33s) temporal hysteresis so the HUD scene badge never flickers.
 * Zero external ML libraries, zero JVM heap churn.
 */
class AiSceneDirector {

    companion object {
        private const val TICK_INTERVAL_MS = 333L
        private const val HYSTERESIS_TICKS = 4
        private const val MACRO_DIOPTERS_THRESHOLD = 4.8f
        private const val NIGHT_ISO_THRESHOLD = 800
        private const val GYRO_ANTIBLUR_RAD_THRESHOLD = 0.38f
        private const val GYRO_ANTIBLUR_SHUTTER_NS = 18_000_000L
    }

    private var lastTickMs: Long = 0L
    private var currentScene: AiSceneType = AiSceneType.AUTO
    private var candidateScene: AiSceneType = AiSceneType.AUTO
    private var consecutiveMatches: Int = 0
    private var lastEmittedState: AiSceneState = AiSceneState()

    @Synchronized
    fun reset(enabled: Boolean = true): AiSceneState {
        lastTickMs = 0L
        currentScene = AiSceneType.AUTO
        candidateScene = AiSceneType.AUTO
        consecutiveMatches = 0
        val next = AiSceneState(enabled = enabled, scene = AiSceneType.AUTO, faceCount = 0, gyroAntiBlurArmed = false)
        lastEmittedState = next
        return next
    }

    @Synchronized
    fun evaluate(
        nowMs: Long,
        enabled: Boolean,
        isFront: Boolean,
        focusDistanceDiopters: Float,
        faceCount: Int,
        previewIso: Int,
        histogram: RgbHistogramData?,
        gyroRadPerSec: Float,
        previewExposureNs: Long
    ): AiSceneState? {
        if (!enabled) {
            return if (lastEmittedState.enabled || lastEmittedState.scene != AiSceneType.AUTO) {
                reset(enabled = false)
            } else {
                null
            }
        }

        if (nowMs - lastTickMs < TICK_INTERVAL_MS) return null
        lastTickMs = nowMs

        val detected = classifyInstantScene(
            isFront = isFront,
            focusDistanceDiopters = focusDistanceDiopters,
            faceCount = faceCount,
            previewIso = previewIso,
            histogram = histogram
        )

        if (detected == currentScene) {
            candidateScene = detected
            consecutiveMatches = 0
        } else if (detected == candidateScene) {
            consecutiveMatches++
            if (consecutiveMatches >= HYSTERESIS_TICKS) {
                currentScene = detected
                consecutiveMatches = 0
            }
        } else {
            candidateScene = detected
            consecutiveMatches = 1
        }

        val antiBlurArmed = gyroRadPerSec > GYRO_ANTIBLUR_RAD_THRESHOLD &&
            previewExposureNs > GYRO_ANTIBLUR_SHUTTER_NS

        val next = AiSceneState(
            enabled = true,
            scene = currentScene,
            faceCount = faceCount,
            gyroAntiBlurArmed = antiBlurArmed
        )
        if (next == lastEmittedState) return null
        lastEmittedState = next
        return next
    }

    private fun classifyInstantScene(
        isFront: Boolean,
        focusDistanceDiopters: Float,
        faceCount: Int,
        previewIso: Int,
        histogram: RgbHistogramData?
    ): AiSceneType {
        // 1. Close-focus Macro (diopters >= 4.8 ~= <= 20.8 cm)
        if (!isFront && focusDistanceDiopters >= MACRO_DIOPTERS_THRESHOLD) {
            return AiSceneType.MACRO
        }
        // 2. Hardware ISP Face Detection -> Portrait
        if (faceCount > 0) {
            return AiSceneType.PORTRAIT
        }
        // 3. Low-light high ISO -> Night HDR+
        if (previewIso >= NIGHT_ISO_THRESHOLD) {
            return AiSceneType.NIGHT_HDR
        }
        // 4. Histogram-driven Backlight & Nature detection
        if (histogram != null && histogram.red.size >= 64 && histogram.green.size >= 64 && histogram.blue.size >= 64) {
            var totalEnergy = 0f
            var shadowEnergy = 0f
            var highlightEnergy = 0f
            var midR = 0f
            var midG = 0f
            var midB = 0f

            for (i in 0 until 64) {
                val r = histogram.red[i]
                val g = histogram.green[i]
                val b = histogram.blue[i]
                val lum = 0.299f * r + 0.587f * g + 0.114f * b
                totalEnergy += lum
                if (i <= 6) shadowEnergy += lum
                if (i >= 58) highlightEnergy += lum
                if (i in 14..50) {
                    midR += r
                    midG += g
                    midB += b
                }
            }

            if (totalEnergy > 0.05f) {
                val shadowRatio = shadowEnergy / totalEnergy
                val highlightRatio = highlightEnergy / totalEnergy
                if (highlightRatio >= 0.14f && shadowRatio >= 0.16f) {
                    return AiSceneType.BACKLIGHT
                }
                val midMaxRb = max(midR, midB).coerceAtLeast(0.01f)
                if (!isFront && previewIso in 1..320 && midG > midMaxRb * 1.18f && midG > 0.45f) {
                    return AiSceneType.NATURE
                }
            }
        }
        return AiSceneType.AUTO
    }
}
