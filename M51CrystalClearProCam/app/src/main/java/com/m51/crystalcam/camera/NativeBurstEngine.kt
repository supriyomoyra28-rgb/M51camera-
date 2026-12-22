package com.m51.crystalcam.camera

import android.content.Context
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.util.Log
import androidx.annotation.Keep
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class NativeRawMergeResult(
    val mergedBuffer: ByteBuffer,
    val width: Int,
    val height: Int,
    val rowStrideBytes: Int,
    val referenceIndex: Int,
    val mergeMs: Float,
    val snrGainDb: Float
)

data class NativeYuvMergeResult(
    val yBuffer: ByteBuffer,
    val uBuffer: ByteBuffer,
    val vBuffer: ByteBuffer,
    val width: Int,
    val height: Int,
    val referenceIndex: Int,
    val mergeMs: Float,
    val snrGainDb: Float
)

/**
 * Phase 2 Shared Native C++17 arm64-v8a NEON Burst Align + Robust Wiener Merge Engine.
 * All raw `external` JNI entry points are strictly `private` and wrapped by bounds-validated
 * Kotlin APIs with `@Keep` protection against R8 shrinking.
 */
@Keep
object NativeBurstEngine {

    private const val TAG = "M51Bench"
    private const val MAX_FRAMES = 12
    private const val MAX_DIM = 10000

    @Volatile
    var isAvailable: Boolean = false
        private set

    init {
        isAvailable = runCatching {
            System.loadLibrary("m51_burst_merge")
            true
        }.onFailure { err ->
            Log.w(TAG, "Native library m51_burst_merge unavailable: ${err.message}")
        }.getOrDefault(false)
    }

    @JvmStatic
    private external fun mergeRawBurstNative(
        rawBuffers: Array<ByteBuffer>,
        width: Int,
        height: Int,
        rowStrideBytes: Int,
        cfaPattern: Int,
        whiteLevel: Int,
        blackLevelArr: IntArray,
        noiseS: Float,
        noiseO: Float,
        outRawBuffer: ByteBuffer,
        outMetrics: FloatArray
    ): Boolean

    @JvmStatic
    private external fun mergeYuvBurstNative(
        yBuffers: Array<ByteBuffer>,
        uBuffers: Array<ByteBuffer>,
        vBuffers: Array<ByteBuffer>,
        width: Int,
        height: Int,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
        iso: Int,
        noiseS: Float,
        noiseO: Float,
        outYBuffer: ByteBuffer,
        outUBuffer: ByteBuffer,
        outVBuffer: ByteBuffer,
        outMetrics: FloatArray
    ): Boolean

    /**
     * Extracts dynamic `(S, O)` from `CaptureResult.SENSOR_NOISE_PROFILE` when exposed by HAL
     * (e.g., Samsung Galaxy M51 ID 0 LEVEL_3), returning `(0f, 0f)` to trigger calibrated ISO model.
     */
    fun extractNoiseProfile(result: TotalCaptureResult?): Pair<Float, Float> {
        if (result == null) return 0f to 0f
        val profile = runCatching { result.get(CaptureResult.SENSOR_NOISE_PROFILE) }.getOrNull()
        if (profile != null && profile.isNotEmpty()) {
            var sumS = 0.0
            var sumO = 0.0
            var count = 0
            for (pair in profile) {
                val s = pair.first
                val o = pair.second
                if (s.isFinite() && o.isFinite() && s > 0.0 && o >= 0.0) {
                    sumS += s
                    sumO += o
                    count++
                }
            }
            if (count > 0) {
                return (sumS / count).toFloat() to (sumO / count).toFloat()
            }
        }
        return 0f to 0f
    }

    /**
     * Path A: 10-bit `RAW_SENSOR` shared align + robust Wiener merge (handles RGGB on ID 0/1 & GRBG on ID 2).
     */
    fun mergeRawBurst(
        context: Context?,
        frames: List<PairedFrame>,
        profile: CameraHardwareProfile
    ): NativeRawMergeResult? {
        if (!isAvailable || frames.size !in 2..MAX_FRAMES) return null
        val firstImg = frames.first().image
        val w = firstImg.width
        val h = firstImg.height
        if (w < 64 || h < 64 || w > MAX_DIM || h > MAX_DIM || (w and 1) != 0 || (h and 1) != 0) return null

        val rowStride = firstImg.planes[0].rowStride
        if (rowStride < w * 2) return null

        val buffers = Array(frames.size) { idx ->
            val img = frames[idx].image
            require(img.width == w && img.height == h) { "Mismatched RAW frame dimensions" }
            require(img.planes[0].rowStride == rowStride) { "Mismatched RAW rowStride" }
            val buf = img.planes[0].buffer
            require(buf.isDirect) { "RAW plane buffer must be direct" }
            buf
        }

        val outBytes = (h - 1) * rowStride + w * 2
        val outBuf = ByteBuffer.allocateDirect(outBytes).order(ByteOrder.nativeOrder())
        val metrics = FloatArray(3)
        val (noiseS, noiseO) = extractNoiseProfile(frames.first().result)
        val blackArr = if (profile.blackLevelPattern.size >= 4) {
            profile.blackLevelPattern.take(4).toIntArray()
        } else {
            intArrayOf(64, 64, 64, 64)
        }

        val ok = Bench.time("NativeBurstMerge", context) {
            mergeRawBurstNative(
                rawBuffers = buffers,
                width = w,
                height = h,
                rowStrideBytes = rowStride,
                cfaPattern = profile.colorFilterArrangement,
                whiteLevel = profile.whiteLevel,
                blackLevelArr = blackArr,
                noiseS = noiseS,
                noiseO = noiseO,
                outRawBuffer = outBuf,
                outMetrics = metrics
            )
        }
        if (!ok) return null

        Log.i(
            TAG,
            String.format(
                java.util.Locale.US,
                "NativeBurstMerge RAW (%dx%d, %dF, ref=%d): %.1fms | flat-patch SNR gain = %+.2fdB",
                w, h, frames.size, metrics[0].toInt(), metrics[1], metrics[2]
            )
        )
        return NativeRawMergeResult(
            mergedBuffer = outBuf,
            width = w,
            height = h,
            rowStrideBytes = rowStride,
            referenceIndex = metrics[0].toInt().coerceIn(0, frames.lastIndex),
            mergeMs = metrics[1],
            snrGainDb = metrics[2]
        )
    }

    /**
     * Path B: `YUV_420_888` shared align + robust Wiener merge (merges Y first, then U/V at half-res).
     */
    fun mergeYuvBurst(
        context: Context?,
        frames: List<PairedFrame>,
        fallbackIso: Int
    ): NativeYuvMergeResult? {
        if (!isAvailable || frames.size !in 2..MAX_FRAMES) return null
        val firstImg: Image = frames.first().image
        val w = firstImg.width
        val h = firstImg.height
        if (w < 64 || h < 64 || w > MAX_DIM || h > MAX_DIM) return null

        val yPlane0 = firstImg.planes[0]
        val uPlane0 = firstImg.planes[1]
        val vPlane0 = firstImg.planes[2]
        val yRowStride = yPlane0.rowStride
        val uvRowStride = uPlane0.rowStride
        val uvPixelStride = uPlane0.pixelStride
        if (yRowStride < w || uvRowStride < 1 || uvPixelStride !in 1..4) return null

        val yArr = Array(frames.size) { idx ->
            val p = frames[idx].image.planes[0]
            require(p.buffer.isDirect && p.rowStride == yRowStride) { "Invalid Y plane buffer" }
            p.buffer
        }
        val uArr = Array(frames.size) { idx ->
            val p = frames[idx].image.planes[1]
            require(p.buffer.isDirect && p.rowStride == uvRowStride && p.pixelStride == uvPixelStride) { "Invalid U plane buffer" }
            p.buffer
        }
        val vArr = Array(frames.size) { idx ->
            val p = frames[idx].image.planes[2]
            require(p.buffer.isDirect && p.rowStride == uvRowStride && p.pixelStride == uvPixelStride) { "Invalid V plane buffer" }
            p.buffer
        }

        val uvW = (w + 1) / 2
        val uvH = (h + 1) / 2
        val outY = ByteBuffer.allocateDirect(w * h)
        val outU = ByteBuffer.allocateDirect(uvW * uvH)
        val outV = ByteBuffer.allocateDirect(uvW * uvH)
        val metrics = FloatArray(3)

        val refRes = frames.first().result
        val iso = refRes?.get(CaptureResult.SENSOR_SENSITIVITY) ?: fallbackIso
        val (noiseS, noiseO) = extractNoiseProfile(refRes)

        val ok = Bench.time("NativeBurstMerge", context) {
            mergeYuvBurstNative(
                yBuffers = yArr,
                uBuffers = uArr,
                vBuffers = vArr,
                width = w,
                height = h,
                yRowStride = yRowStride,
                uvRowStride = uvRowStride,
                uvPixelStride = uvPixelStride,
                iso = iso,
                noiseS = noiseS,
                noiseO = noiseO,
                outYBuffer = outY,
                outUBuffer = outU,
                outVBuffer = outV,
                outMetrics = metrics
            )
        }
        if (!ok) return null

        Log.i(
            TAG,
            String.format(
                java.util.Locale.US,
                "NativeBurstMerge YUV (%dx%d, %dF, ref=%d, ISO=%d): %.1fms | flat-patch SNR gain = %+.2fdB",
                w, h, frames.size, metrics[0].toInt(), iso, metrics[1], metrics[2]
            )
        )
        return NativeYuvMergeResult(
            yBuffer = outY,
            uBuffer = outU,
            vBuffer = outV,
            width = w,
            height = h,
            referenceIndex = metrics[0].toInt().coerceIn(0, frames.lastIndex),
            mergeMs = metrics[1],
            snrGainDb = metrics[2]
        )
    }
}
