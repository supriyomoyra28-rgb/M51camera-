package com.m51.crystalcam.camera

import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import java.io.Closeable
import java.util.ArrayDeque
import java.util.LinkedHashMap
import kotlin.math.abs

/**
 * Paired Camera2 Image + TotalCaptureResult matched by exact `SENSOR_TIMESTAMP`.
 * Caller owns `image` once drained from `FrameRing` and MUST call `close()`.
 */
class PairedFrame(
    val image: Image,
    val result: TotalCaptureResult,
    val timestampNs: Long
) : Closeable {
    override fun close() {
        runCatching { image.close() }
    }
}

/**
 * Phase 2 Zero-Shutter-Lag (ZSL) Ring Buffer.
 * - Pairs `RAW_SENSOR` (Path A) or `YUV_420_888` (Path B) `Image` frames with `TotalCaptureResult`
 *   strictly by `SENSOR_TIMESTAMP`.
 * - Default capacity = 6 (`ImageReader.maxImages = 10`), with automatic fallback capacity = 4
 *   (`ImageReader.maxImages = 7`) when Samsung HAL `onConfigureFailed` triggers.
 * - Strict `Image.close()` ownership on eviction, clear, stop, and post-merge.
 */
class FrameRing(
    private val capacity: Int = DEFAULT_CAPACITY
) : Closeable {

    companion object {
        const val DEFAULT_CAPACITY = 6
        const val DEFAULT_MAX_IMAGES = 10
        const val FALLBACK_CAPACITY = 4
        const val FALLBACK_MAX_IMAGES = 7
        private const val MAX_PENDING_UNMATCHED = 8
    }

    private val lock = Any()
    private var closed = false
    private val pendingImages = LinkedHashMap<Long, Image>()
    private val pendingResults = LinkedHashMap<Long, TotalCaptureResult>()
    private val matchedRing = ArrayDeque<PairedFrame>()

    fun onImageAvailable(image: Image) {
        val ts = image.timestamp
        synchronized(lock) {
            if (closed) {
                runCatching { image.close() }
                return
            }
            val matchingResult = pendingResults.remove(ts)
            if (matchingResult != null) {
                pushMatchedLocked(PairedFrame(image, matchingResult, ts))
            } else {
                pendingImages.put(ts, image)?.let { dup -> runCatching { dup.close() } }
                trimPendingImagesLocked()
            }
        }
    }

    fun onCaptureResult(result: TotalCaptureResult) {
        val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
        synchronized(lock) {
            if (closed) return
            val matchingImage = pendingImages.remove(ts)
            if (matchingImage != null) {
                pushMatchedLocked(PairedFrame(matchingImage, result, ts))
            } else {
                pendingResults[ts] = result
                trimPendingResultsLocked()
            }
        }
    }

    fun size(): Int = synchronized(lock) { matchedRing.size }

    /**
     * Drains up to `maxFrames` most-recent paired frames, transferring `Image.close()` ownership
     * to the caller. Any remaining older entries in the ring are closed cleanly.
     */
    fun drainMatchedForMerge(maxFrames: Int = capacity): List<PairedFrame> {
        synchronized(lock) {
            if (matchedRing.isEmpty()) return emptyList()
            val out = ArrayList<PairedFrame>(matchedRing.size.coerceAtMost(maxFrames))
            while (matchedRing.size > maxFrames) {
                matchedRing.removeFirst().close()
            }
            while (matchedRing.isNotEmpty()) {
                out.add(matchedRing.removeFirst())
            }
            return out
        }
    }

    /**
     * Verifies whether drained ZSL frames share consistent exposure time & ISO (within 5% tolerance).
     * If AE drifted across the ZSL window, caller should discard/close these frames and fire an
     * equal-exposure locked burst instead.
     */
    fun hasConsistentExposure(frames: List<PairedFrame>): Boolean {
        if (frames.size < 2) return false
        val refExp = frames.first().result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return false
        val refIso = frames.first().result.get(CaptureResult.SENSOR_SENSITIVITY) ?: return false
        if (refExp <= 0L || refIso <= 0) return false

        for (i in 1 until frames.size) {
            val exp = frames[i].result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return false
            val iso = frames[i].result.get(CaptureResult.SENSOR_SENSITIVITY) ?: return false
            val expDrift = abs(exp - refExp).toDouble() / refExp.toDouble()
            val isoDrift = abs(iso - refIso).toDouble() / refIso.toDouble()
            if (expDrift > 0.05 || isoDrift > 0.05) return false
        }
        return true
    }

    fun clear() {
        synchronized(lock) {
            while (matchedRing.isNotEmpty()) {
                matchedRing.removeFirst().close()
            }
            pendingImages.values.forEach { img -> runCatching { img.close() } }
            pendingImages.clear()
            pendingResults.clear()
        }
    }

    override fun close() {
        synchronized(lock) {
            closed = true
            while (matchedRing.isNotEmpty()) {
                matchedRing.removeFirst().close()
            }
            pendingImages.values.forEach { img -> runCatching { img.close() } }
            pendingImages.clear()
            pendingResults.clear()
        }
    }

    private fun pushMatchedLocked(frame: PairedFrame) {
        while (matchedRing.size >= capacity) {
            matchedRing.removeFirst().close()
        }
        matchedRing.addLast(frame)
    }

    private fun trimPendingImagesLocked() {
        while (pendingImages.size > MAX_PENDING_UNMATCHED) {
            val oldestKey = pendingImages.keys.firstOrNull() ?: break
            pendingImages.remove(oldestKey)?.let { img -> runCatching { img.close() } }
        }
    }

    private fun trimPendingResultsLocked() {
        while (pendingResults.size > MAX_PENDING_UNMATCHED * 2) {
            val oldestKey = pendingResults.keys.firstOrNull() ?: break
            pendingResults.remove(oldestKey)
        }
    }
}
