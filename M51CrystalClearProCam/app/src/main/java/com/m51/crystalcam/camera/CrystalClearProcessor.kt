package com.m51.crystalcam.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import kotlin.math.sin
import kotlin.math.cos
import android.graphics.RectF
import android.graphics.Paint
import android.graphics.Canvas
import android.media.Image
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

class YuvFrameSnapshot(
    val width: Int,
    val height: Int,
    val yPlane: ByteArray,
    val uPlane: ByteArray,
    val vPlane: ByteArray,
    val evBucket: Float,
    val gyroRadPerSec: Float = 0f
) {
    companion object {
        fun fromImage(image: Image, evBucket: Float, gyroRadPerSec: Float = 0f): YuvFrameSnapshot {
            val w = image.width
            val h = image.height
            val yOut = ByteArray(w * h)
            val uvW = w / 2
            val uvH = h / 2
            val uOut = ByteArray(uvW * uvH)
            val vOut = ByteArray(uvW * uvH)

            copyPlane(image.planes[0], w, h, yOut)
            copyPlane(image.planes[1], uvW, uvH, uOut)
            copyPlane(image.planes[2], uvW, uvH, vOut)

            return YuvFrameSnapshot(w, h, yOut, uOut, vOut, evBucket, gyroRadPerSec)
        }

        private fun copyPlane(plane: Image.Plane, width: Int, height: Int, dest: ByteArray) {
            val buffer = plane.buffer.duplicate()
            buffer.rewind()
            val rowStride = plane.rowStride
            val pixelStride = plane.pixelStride

            if (pixelStride == 1 && rowStride == width) {
                buffer.get(dest, 0, min(width * height, buffer.remaining()))
                return
            }

            val rowBuf = ByteArray(rowStride)
            var dstIdx = 0
            for (row in 0 until height) {
                val remaining = buffer.remaining()
                if (remaining <= 0) break
                val toRead = min(rowStride, remaining)
                buffer.get(rowBuf, 0, toRead)
                if (pixelStride == 1) {
                    val len = min(width, toRead)
                    System.arraycopy(rowBuf, 0, dest, dstIdx, len)
                    dstIdx += width
                } else {
                    var srcIdx = 0
                    for (col in 0 until width) {
                        dest[dstIdx++] = if (srcIdx < toRead) rowBuf[srcIdx] else 128.toByte()
                        srcIdx += pixelStride
                    }
                }
            }
        }
    }
}

object CrystalClearProcessor {

    private data class ShiftVector(val dx: Int, val dy: Int, val confidence: Float)

    private val lumaMotionLut = FloatArray(256) { d ->
        exp(-(d * d).toFloat() / (2f * 26f * 26f))
    }

    private val chromaMotionLut = FloatArray(512) { d ->
        exp(-(d * d).toFloat() / (2f * 22f * 22f))
    }

    private val perceptualToneLut = FloatArray(256) { i ->
        val x = i / 255.0f
        val sCurve = x * x * (3.0f - 2.0f * x)
        val filmic = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f)
        (0.58f * x + 0.24f * sCurve + 0.18f * filmic).coerceIn(0f, 1f) * 255.0f
    }

    suspend fun process8FrameBurst(
        frames: List<YuvFrameSnapshot>,
        rotationDegrees: Int,
        mirrorHorizontal: Boolean,
        boostShadowsForNight: Boolean,
        sharpness: Float = 1.25f,
        chromaDenoise: Float = 1.35f,
        faceRectNorm: RectF? = null,
        onProgress: (Float) -> Unit
    ): Bitmap = withContext(Dispatchers.Default) {
        require(frames.isNotEmpty()) { "Burst frame list cannot be empty" }

        val w = frames[0].width
        val h = frames[0].height
        val uvW = w / 2
        val uvH = h / 2
        val workers = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)

        onProgress(0.08f)

        val balancedIndices = frames.indices.filter { abs(frames[it].evBucket) < 0.1f }
            .ifEmpty { frames.indices.toList() }
        val anchorIdx = balancedIndices.maxByOrNull { idx -> computeSharpnessScore(frames[idx], faceRectNorm) / (1.0 + frames[idx].gyroRadPerSec * 4.0) } ?: 0
        val anchor = frames[anchorIdx]

        val shifts = coroutineScope {
            frames.indices.map { idx ->
                async(Dispatchers.Default) {
                    if (idx == anchorIdx) ShiftVector(0, 0, 1.0f) else estimateGlobalShift(anchor, frames[idx])
                }
            }.awaitAll()
        }
        onProgress(0.32f)

        val mergedY = FloatArray(w * h)
        val mergedU = FloatArray(uvW * uvH)
        val mergedV = FloatArray(uvW * uvH)

        val anchorY = anchor.yPlane
        val anchorU = anchor.uPlane
        val anchorV = anchor.vPlane

        val frameGains = FloatArray(frames.size) { i -> 2.0f.pow(-frames[i].evBucket).coerceIn(0.45f, 2.2f) }
        val frameGyroWeights = FloatArray(frames.size) { i -> 1.0f / (1.0f + frames[i].gyroRadPerSec * 3.0f) }
        val frameUnder = BooleanArray(frames.size) { i -> frames[i].evBucket < -0.25f }
        val frameOver = BooleanArray(frames.size) { i -> frames[i].evBucket > 0.25f }

        coroutineScope {
            val rowsPerWorker = (h + workers - 1) / workers
            (0 until workers).map { worker ->
                val yStart = worker * rowsPerWorker
                val yEnd = min(h, yStart + rowsPerWorker)
                async(Dispatchers.Default) {
                    for (y in yStart until yEnd) {
                        val rowOff = y * w
                        for (x in 0 until w) {
                            val ay = (anchorY[rowOff + x].toInt() and 0xFF).toFloat()
                            var acc = ay * 1.25f
                            var wSum = 1.25f

                            for (fIdx in frames.indices) {
                                if (fIdx == anchorIdx) continue
                                val sh = shifts[fIdx]
                                val sy = y + sh.dy
                                val sx = x + sh.dx
                                if (sy < 0 || sy >= h || sx < 0 || sx >= w) continue

                                val fyRaw = (frames[fIdx].yPlane[sy * w + sx].toInt() and 0xFF).toFloat()
                                val fyComp = (fyRaw * frameGains[fIdx]).coerceIn(0f, 255f)
                                val absDiff = abs(fyComp - ay)
                                val diffIdx = absDiff.toInt().coerceIn(0, 255)
                                val huberW = if (boostShadowsForNight) {
                                    if (absDiff <= 14f) 1.0f else (14f / absDiff)
                                } else 1.0f
                                val gyroW = if (boostShadowsForNight) frameGyroWeights[fIdx] else 1.0f
                                val mw = lumaMotionLut[diffIdx] * sh.confidence * huberW * gyroW

                                val valBlend: Float
                                val hw: Float
                                if (frameUnder[fIdx] && ay > 215f && fyRaw < 245f) {
                                    val hb = ((ay - 215f) / 40f).coerceIn(0f, 1f)
                                    valBlend = ay * (1f - hb * 0.45f) + (fyRaw * 1.35f).coerceAtMost(255f) * (hb * 0.45f)
                                    hw = 1.15f * mw
                                } else if (frameOver[fIdx] && ay < 85f && fyRaw < 235f) {
                                    valBlend = fyComp
                                    hw = (if (boostShadowsForNight) 1.65f else 1.35f) * mw
                                } else {
                                    valBlend = fyComp
                                    hw = 0.90f * mw
                                }
                                acc += valBlend * hw
                                wSum += hw
                            }
                            mergedY[rowOff + x] = (acc / wSum).coerceIn(0f, 255f)
                        }
                    }
                }
            }.awaitAll()
        }
        onProgress(0.62f)

        coroutineScope {
            val rowsPerWorker = (uvH + workers - 1) / workers
            (0 until workers).map { worker ->
                val yStart = worker * rowsPerWorker
                val yEnd = min(uvH, yStart + rowsPerWorker)
                async(Dispatchers.Default) {
                    for (y in yStart until yEnd) {
                        val rowOff = y * uvW
                        for (x in 0 until uvW) {
                            val au = (anchorU[rowOff + x].toInt() and 0xFF).toFloat()
                            val av = (anchorV[rowOff + x].toInt() and 0xFF).toFloat()
                            var uAcc = au * 1.25f
                            var vAcc = av * 1.25f
                            var wSum = 1.25f

                            for (fIdx in frames.indices) {
                                if (fIdx == anchorIdx) continue
                                val sh = shifts[fIdx]
                                val sy = y + (sh.dy / 2)
                                val sx = x + (sh.dx / 2)
                                if (sy < 0 || sy >= uvH || sx < 0 || sx >= uvW) continue

                                val sIdx = sy * uvW + sx
                                val fu = (frames[fIdx].uPlane[sIdx].toInt() and 0xFF).toFloat()
                                val fv = (frames[fIdx].vPlane[sIdx].toInt() and 0xFF).toFloat()
                                val cDiff = (abs(fu - au) + abs(fv - av)).toInt().coerceIn(0, 511)
                                val wc = chromaMotionLut[cDiff] * sh.confidence
                                uAcc += fu * wc
                                vAcc += fv * wc
                                wSum += wc
                            }
                            mergedU[rowOff + x] = (uAcc / wSum).coerceIn(0f, 255f)
                            mergedV[rowOff + x] = (vAcc / wSum).coerceIn(0f, 255f)
                        }
                    }
                }
            }.awaitAll()
        }
        IspImageProcessor.applyLuminanceGuidedChromaBilateral(
            lumaY = mergedY, lumaW = w, lumaH = h,
            uPlane = mergedU, vPlane = mergedV, uvW = uvW, uvH = uvH,
            chromaStrength = if (boostShadowsForNight) chromaDenoise.coerceAtLeast(1.3f) else chromaDenoise
        )
        IspImageProcessor.applyAdaptiveEdgeDeconvolution(
            lumaY = mergedY, width = w, height = h,
            sharpness = sharpness,
            noiseFloor = if (boostShadowsForNight) 9.5f else 7.5f
        )
        onProgress(0.75f)

        val argb = IntArray(w * h)
        val chromaBoost = 1.07f
        val strength = 0.60f
        val coringThreshold = 6.5f

        coroutineScope {
            val rowsPerWorker = (h + workers - 1) / workers
            (0 until workers).map { worker ->
                val yStart = worker * rowsPerWorker
                val yEnd = min(h, yStart + rowsPerWorker)
                async(Dispatchers.Default) {
                    for (y in yStart until yEnd) {
                        val row = y * w
                        val uvRow = (y shr 1) * uvW
                        for (x in 0 until w) {
                            val yVal = mergedY[row + x]

                            var yMapped = perceptualToneLut[yVal.toInt().coerceIn(0, 255)]
                            if (boostShadowsForNight) {
                                // Black-level pedestal subtraction for deep obsidian shadows (zero milky fog)
                                if (yMapped < 28f) {
                                    val pedestal = (1f - yMapped / 28f) * 3.5f
                                    yMapped = (yMapped - pedestal).coerceAtLeast(0f)
                                } else if (yMapped < 120f) {
                                    val lift = (1f - (yMapped - 28f) / 92f) * 14f
                                    yMapped = (yMapped + lift).coerceAtMost(255f)
                                }
                                // ACES Filmic highlight shoulder roll-off on bright warm night lights
                                if (yMapped > 185f) {
                                    val xn = (yMapped / 255f).coerceIn(0f, 1.5f)
                                    val aces = ((xn * (2.51f * xn + 0.03f)) / (xn * (2.43f * xn + 0.59f) + 0.14f)).coerceIn(0f, 1f) * 255f
                                    val t = ((yMapped - 185f) / 70f).coerceIn(0f, 1f)
                                    yMapped = yMapped * (1f - t * 0.65f) + aces * (t * 0.65f)
                                }
                            }

                            val uvIdx = uvRow + (x shr 1)
                            // Chroma Black-Floor Lock: attenuate deep-shadow color noise below luma 24
                            val nightChromaFloor = if (boostShadowsForNight && yMapped < 24f) {
                                (yMapped / 24f).coerceIn(0.15f, 1.0f)
                            } else 1.0f
                            val u = (mergedU[uvIdx] - 128f) * chromaBoost * nightChromaFloor
                            val v = (mergedV[uvIdx] - 128f) * chromaBoost * nightChromaFloor

                            // ITU-R BT.601 full-range YUV -> RGB
                            val r = (yMapped + 1.402f * v).toInt().coerceIn(0, 255)
                            val g = (yMapped - 0.344136f * u - 0.714136f * v).toInt().coerceIn(0, 255)
                            val b = (yMapped + 1.772f * u).toInt().coerceIn(0, 255)
                            argb[row + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                        }
                    }
                }
            }.awaitAll()
        }
        onProgress(0.94f)

        val rawBitmap = Bitmap.createBitmap(argb, w, h, Bitmap.Config.ARGB_8888)
        val matrix = Matrix().apply {
            if (rotationDegrees % 360 != 0) postRotate(rotationDegrees.toFloat())
            if (mirrorHorizontal) postScale(-1f, 1f)
        }
        val finalBitmap = if (!matrix.isIdentity) {
            val transformed = Bitmap.createBitmap(rawBitmap, 0, 0, w, h, matrix, true)
            rawBitmap.recycle()
            transformed
        } else {
            rawBitmap
        }
        onProgress(1.0f)
        finalBitmap
    }

    private fun denoiseChroma3x3(plane: FloatArray, w: Int, h: Int) {
        if (w < 3 || h < 3) return
        val copy = plane.copyOf()
        for (y in 1 until h - 1) {
            val r0 = (y - 1) * w
            val r1 = y * w
            val r2 = (y + 1) * w
            for (x in 1 until w - 1) {
                plane[r1 + x] = (
                    copy[r0 + x - 1] + copy[r0 + x] * 2f + copy[r0 + x + 1] +
                    copy[r1 + x - 1] * 2f + copy[r1 + x] * 4f + copy[r1 + x + 1] * 2f +
                    copy[r2 + x - 1] + copy[r2 + x] * 2f + copy[r2 + x + 1]
                ) * 0.0625f
            }
        }
    }

    private fun computeSharpnessScore(frame: YuvFrameSnapshot, faceRectNorm: RectF? = null): Double {
        val w = frame.width
        val h = frame.height
        val y = frame.yPlane
        var weightedSum = 0.0
        var weightTotal = 0.0
        val hasFace = faceRectNorm != null && faceRectNorm.width() > 0.02f && faceRectNorm.height() > 0.02f
        val fLeft = if (hasFace) (faceRectNorm!!.left * w).toInt().coerceIn(2, w - 3) else -1
        val fRight = if (hasFace) (faceRectNorm!!.right * w).toInt().coerceIn(2, w - 3) else -1
        val fTop = if (hasFace) (faceRectNorm!!.top * h).toInt().coerceIn(2, h - 3) else -1
        val fBottom = if (hasFace) (faceRectNorm!!.bottom * h).toInt().coerceIn(2, h - 3) else -1

        var r = (h / 5).coerceAtLeast(2)
        val rEnd = ((h * 4) / 5).coerceAtMost(h - 3)
        val cStart = (w / 5).coerceAtLeast(2)
        val cEnd = ((w * 4) / 5).coerceAtMost(w - 3)
        while (r < rEnd) {
            val rowPrev = (r - 1) * w
            val row = r * w
            val rowNext = (r + 1) * w
            var c = cStart
            while (c < cEnd) {
                val tl = y[rowPrev + c - 1].toInt() and 0xFF
                val tc = y[rowPrev + c].toInt() and 0xFF
                val tr = y[rowPrev + c + 1].toInt() and 0xFF
                val ml = y[row + c - 1].toInt() and 0xFF
                val mr = y[row + c + 1].toInt() and 0xFF
                val bl = y[rowNext + c - 1].toInt() and 0xFF
                val bc = y[rowNext + c].toInt() and 0xFF
                val br = y[rowNext + c + 1].toInt() and 0xFF

                val gx = -tl - 2 * ml - bl + tr + 2 * mr + br
                val gy = -tl - 2 * tc - tr + bl + 2 * bc + br
                val tenengrad = (gx * gx + gy * gy).toDouble()
                val weight = if (hasFace && c in fLeft..fRight && r in fTop..fBottom) 4.0 else 1.0
                weightedSum += tenengrad * weight
                weightTotal += weight
                c += 6
            }
            r += 6
        }
        return if (weightTotal > 0.0) weightedSum / weightTotal else 0.0
    }

    private fun estimateGlobalShift(anchor: YuvFrameSnapshot, candidate: YuvFrameSnapshot): ShiftVector {
        val w = anchor.width
        val h = anchor.height
        val aY = anchor.yPlane
        val cY = candidate.yPlane
        val patchSize = 40
        val gridX = intArrayOf(w / 4, w / 2, (w * 3) / 4)
        val gridY = intArrayOf(h / 4, h / 2, (h * 3) / 4)

        var bestDx = 0
        var bestDy = 0
        var bestSad = Long.MAX_VALUE

        for (dy in -20..20 step 4) {
            for (dx in -20..20 step 4) {
                val sad = evaluatePatchGridSad(aY, cY, w, h, gridX, gridY, patchSize, 4, dx, dy)
                if (sad < bestSad) {
                    bestSad = sad
                    bestDx = dx
                    bestDy = dy
                }
            }
        }

        var fineDx = bestDx
        var fineDy = bestDy
        var fineSad = bestSad

        for (dy in (bestDy - 3)..(bestDy + 3)) {
            for (dx in (bestDx - 3)..(bestDx + 3)) {
                val sad = evaluatePatchGridSad(aY, cY, w, h, gridX, gridY, patchSize, 2, dx, dy)
                if (sad < fineSad) {
                    fineSad = sad
                    fineDx = dx
                    fineDy = dy
                }
            }
        }

        val samplesPerGrid = 9 * (patchSize / 2) * (patchSize / 2)
        val meanAbsDiff = fineSad.toFloat() / max(1, samplesPerGrid)
        val confidence = (1.0f - (meanAbsDiff / 45.0f)).coerceIn(0.25f, 1.0f)
        return ShiftVector(fineDx, fineDy, confidence)
    }

    private fun evaluatePatchGridSad(
        aY: ByteArray, cY: ByteArray, w: Int, h: Int,
        gridX: IntArray, gridY: IntArray, patchSize: Int, stride: Int, dx: Int, dy: Int
    ): Long {
        val half = patchSize / 2
        var totalSad = 0L

        for (cy in gridY) {
            for (cx in gridX) {
                var sumA = 0
                var sumC = 0
                var n = 0
                var py = -half
                while (py < half) {
                    val ay = cy + py
                    val by = ay + dy
                    if (ay in 0 until h && by in 0 until h) {
                        val aRow = ay * w
                        val cRow = by * w
                        var px = -half
                        while (px < half) {
                            val ax = cx + px
                            val bx = ax + dx
                            if (ax in 0 until w && bx in 0 until w) {
                                sumA += aY[aRow + ax].toInt() and 0xFF
                                sumC += cY[cRow + bx].toInt() and 0xFF
                                n++
                            }
                            px += stride
                        }
                    }
                    py += stride
                }
                if (n == 0) continue
                val meanDiff = (sumC - sumA) / n

                py = -half
                while (py < half) {
                    val ay = cy + py
                    val by = ay + dy
                    if (ay in 0 until h && by in 0 until h) {
                        val aRow = ay * w
                        val cRow = by * w
                        var px = -half
                        while (px < half) {
                            val ax = cx + px
                            val bx = ax + dx
                            if (ax in 0 until w && bx in 0 until w) {
                                val va = aY[aRow + ax].toInt() and 0xFF
                                val vc = (cY[cRow + bx].toInt() and 0xFF) - meanDiff
                                totalSad += abs(va - vc)
                            }
                            px += stride
                        }
                    }
                    py += stride
                }
            }
        }
        return totalSad
    }

    /**
     * Fast <450ms Multi-Core Hardware-ISP Night Sight Engine for Samsung Galaxy M51 (Snapdragon 730G).
     * Operates on the Qualcomm Spectra 350 hardware-denoised JPEG bitmap (capped <= 4032x3024):
     * 1) 1/4-res box illumination map for guided local shadow recovery without milky fog
     * 2) True Black-Floor pedestal lock (obsidian darks, zero gray/purple lift)
     * 3) Deep-shadow chroma noise wipe below luma 28
     * 4) ACES Filmic highlight shoulder roll-off on warm street lights
     * 5) Cooperative cancellation every 32 rows so watchdog timeouts are instantaneous.
     */
    suspend fun enhanceNightHardwareBitmap(
        source: Bitmap,
        sharpness: Float = 1.15f,
        chromaDenoise: Float = 1.25f,
        onProgress: (Float) -> Unit
    ): Bitmap = withContext(Dispatchers.Default) {
        val w = source.width
        val h = source.height
        if (w < 8 || h < 8) return@withContext source

        onProgress(0.15f)
        val n = w * h
        val pixels = IntArray(n)
        source.getPixels(pixels, 0, w, 0, 0, w, h)

        // 1. Build 1/4-resolution illumination map (~2ms)
        val sw = (w / 4).coerceAtLeast(2)
        val sh = (h / 4).coerceAtLeast(2)
        val illum = FloatArray(sw * sh)
        for (sy in 0 until sh) {
            val y0 = (sy * 4).coerceAtMost(h - 1)
            val rowOff = y0 * w
            val sRow = sy * sw
            for (sx in 0 until sw) {
                val x0 = (sx * 4).coerceAtMost(w - 1)
                val px = pixels[rowOff + x0]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                illum[sRow + sx] = 0.299f * r + 0.587f * g + 0.114f * b
            }
        }
        // Fast separable 5-tap box smooth on 1/4-res illumination map
        val illumTmp = FloatArray(sw * sh)
        for (sy in 0 until sh) {
            val rOff = sy * sw
            for (sx in 0 until sw) {
                var sum = 0f
                var cnt = 0
                for (dx in -2..2) {
                    val nx = sx + dx
                    if (nx in 0 until sw) { sum += illum[rOff + nx]; cnt++ }
                }
                illumTmp[rOff + sx] = sum / cnt
            }
        }
        for (sy in 0 until sh) {
            val rOff = sy * sw
            for (sx in 0 until sw) {
                var sum = 0f
                var cnt = 0
                for (dy in -2..2) {
                    val ny = sy + dy
                    if (ny in 0 until sh) { sum += illumTmp[ny * sw + sx]; cnt++ }
                }
                illum[rOff + sx] = sum / cnt
            }
        }

        onProgress(0.42f)
        val outPixels = IntArray(n)
        val workers = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)
        val detailGain = ((sharpness - 1.0f) * 0.35f).coerceIn(0.05f, 0.28f)
        val chromaScale = (1.06f - (chromaDenoise - 1.0f).coerceIn(0f, 0.5f) * 0.08f).coerceIn(0.95f, 1.08f)

        coroutineScope {
            val rowsPerWorker = (h + workers - 1) / workers
            (0 until workers).map { worker ->
                val yStart = worker * rowsPerWorker
                val yEnd = min(h, yStart + rowsPerWorker)
                async(Dispatchers.Default) {
                    for (y in yStart until yEnd) {
                        if ((y and 31) == 0) currentCoroutineContext().ensureActive()
                        val rowOff = y * w
                        val sy = (y ushr 2).coerceAtMost(sh - 1)
                        val sRow = sy * sw
                        for (x in 0 until w) {
                            val px = pixels[rowOff + x]
                            val rIn = ((px ushr 16) and 0xFF).toFloat()
                            val gIn = ((px ushr 8) and 0xFF).toFloat()
                            val bIn = (px and 0xFF).toFloat()

                            // Full-range BT.601 RGB -> YUV
                            var yVal = 0.299f * rIn + 0.587f * gIn + 0.114f * bIn
                            val uIn = -0.168736f * rIn - 0.331264f * gIn + 0.5f * bIn
                            val vIn = 0.5f * rIn - 0.418688f * gIn - 0.081312f * bIn

                            val localIllum = illum[sRow + (x ushr 2).coerceAtMost(sw - 1)]

                            // 1) True Black-Floor Pedestal Lock (zero milky gray/purple lift)
                            if (yVal < 28f) {
                                val pedestal = (1f - yVal / 28f) * 3.5f
                                yVal = (yVal - pedestal).coerceAtLeast(0f)
                            } else if (yVal < 135f) {
                                // 2) Guided Illumination Shadow Recovery
                                val shadowWeight = (1f - (yVal - 28f) / 107f)
                                val darkRegionBoost = ((110f - localIllum) / 110f).coerceIn(0.25f, 1.0f)
                                val lift = shadowWeight * darkRegionBoost * 16f
                                val microDetail = ((yVal - localIllum) * detailGain).coerceIn(-5f, 5f)
                                yVal = (yVal + lift + microDetail).coerceIn(0f, 255f)
                            }

                            // 3) ACES Filmic Highlight Shoulder Roll-Off on warm night lights
                            if (yVal > 185f) {
                                val xn = (yVal / 255f).coerceIn(0f, 1.5f)
                                val aces = ((xn * (2.51f * xn + 0.03f)) / (xn * (2.43f * xn + 0.59f) + 0.14f)).coerceIn(0f, 1f) * 255f
                                val t = ((yVal - 185f) / 70f).coerceIn(0f, 1f)
                                yVal = yVal * (1f - t * 0.65f) + aces * (t * 0.65f)
                            }

                            // 4) Chroma Black-Floor Noise Wipe below luma 28
                            val chromaFloor = if (yVal < 28f) {
                                (yVal / 28f).coerceIn(0.18f, 1.0f)
                            } else 1.0f
                            val uOut = uIn * chromaScale * chromaFloor
                            val vOut = vIn * chromaScale * chromaFloor

                            val rOut = (yVal + 1.402f * vOut).toInt().coerceIn(0, 255)
                            val gOut = (yVal - 0.344136f * uOut - 0.714136f * vOut).toInt().coerceIn(0, 255)
                            val bOut = (yVal + 1.772f * uOut).toInt().coerceIn(0, 255)
                            outPixels[rowOff + x] = (0xFF shl 24) or (rOut shl 16) or (gOut shl 8) or bOut
                        }
                    }
                }
            }.awaitAll()
        }

        onProgress(0.95f)
        val outBmp = Bitmap.createBitmap(outPixels, w, h, Bitmap.Config.ARGB_8888)
        onProgress(1.0f)
        outBmp
    }


    /**
     * AI Micro-Horizon Auto-Straighten (+-0.4 to +-3.0 deg Level Guard).
     * Rotates by -tiltDegrees and applies the exact largest inscribed aspect-preserving
     * rectangle crop so horizons and shelves save dead-level with zero black corners.
     */
    fun straightenMicroHorizon(source: Bitmap, tiltDegrees: Float): Bitmap {
        val absTilt = abs(tiltDegrees)
        if (absTilt < 0.4f || absTilt > 3.0f) return source
        val w = source.width
        val h = source.height
        if (w < 64 || h < 64) return source

        val rad = Math.toRadians(absTilt.toDouble())
        val cosA = cos(rad)
        val sinA = sin(rad)
        val aspect = w.toDouble() / h.toDouble()
        val scaleW = 1.0 / (cosA + sinA / aspect)
        val scaleH = 1.0 / (cosA + sinA * aspect)
        val zoom = (1.0 / min(scaleW, scaleH)).toFloat().coerceIn(1.0f, 1.12f)

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        val matrix = Matrix().apply {
            postTranslate(-w * 0.5f, -h * 0.5f)
            postRotate(-tiltDegrees)
            postScale(zoom, zoom)
            postTranslate(w * 0.5f, h * 0.5f)
        }
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(source, matrix, paint)
        return out
    }

    /**
     * v5.4.1 Fast 3-Level Coarse-to-Fine Luma Pyramid Aligner with Focus-Breathing Scale Match
     * (+-64px full-res translation, +-2.5% radial scale around frame center) and Safety Bailout Gate.
     */
    private class LumaPyramid(
        val fullW: Int,
        val fullH: Int,
        val l4W: Int, val l4H: Int, val l4: ByteArray,
        val l8W: Int, val l8H: Int, val l8: ByteArray,
        val l16W: Int, val l16H: Int, val l16: ByteArray
    )

    private data class AlignmentTransform(
        val dx: Float,
        val dy: Float,
        val scale: Float,
        val meanAbsError: Float,
        val accepted: Boolean
    )

    private object PyramidAligner {
        fun build(pixels: IntArray, width: Int, height: Int): LumaPyramid {
            val l4W = (width / 4).coerceAtLeast(32)
            val l4H = (height / 4).coerceAtLeast(32)
            val l4 = ByteArray(l4W * l4H)
            for (y in 0 until l4H) {
                val sy = (y * 4).coerceAtMost(height - 1)
                val sRow = sy * width
                val dRow = y * l4W
                for (x in 0 until l4W) {
                    val sx = (x * 4).coerceAtMost(width - 1)
                    val px = pixels[sRow + sx]
                    val yv = (77 * ((px ushr 16) and 0xFF) + 150 * ((px ushr 8) and 0xFF) + 29 * (px and 0xFF)) ushr 8
                    l4[dRow + x] = yv.toByte()
                }
            }
            val l8W = (l4W / 2).coerceAtLeast(16)
            val l8H = (l4H / 2).coerceAtLeast(16)
            val l8 = downsample2x(l4, l4W, l4H, l8W, l8H)
            val l16W = (l8W / 2).coerceAtLeast(8)
            val l16H = (l8H / 2).coerceAtLeast(8)
            val l16 = downsample2x(l8, l8W, l8H, l16W, l16H)
            return LumaPyramid(width, height, l4W, l4H, l4, l8W, l8H, l8, l16W, l16H, l16)
        }

        private fun downsample2x(src: ByteArray, sw: Int, sh: Int, dw: Int, dh: Int): ByteArray {
            val dst = ByteArray(dw * dh)
            for (y in 0 until dh) {
                val y0 = (y * 2).coerceAtMost(sh - 1)
                val y1 = (y0 + 1).coerceAtMost(sh - 1)
                val r0 = y0 * sw
                val r1 = y1 * sw
                val dRow = y * dw
                for (x in 0 until dw) {
                    val x0 = (x * 2).coerceAtMost(sw - 1)
                    val x1 = (x0 + 1).coerceAtMost(sw - 1)
                    val avg = ((src[r0 + x0].toInt() and 0xFF) +
                        (src[r0 + x1].toInt() and 0xFF) +
                        (src[r1 + x0].toInt() and 0xFF) +
                        (src[r1 + x1].toInt() and 0xFF)) ushr 2
                    dst[dRow + x] = avg.toByte()
                }
            }
            return dst
        }

        fun align(
            ref: LumaPyramid,
            cur: LumaPyramid,
            searchScale: Boolean,
            maxMeanAbsError: Float
        ): AlignmentTransform {
            // Level 2 (1/16 res): +-4 px -> +-64px full-res translation range
            var bestDx16 = 0
            var bestDy16 = 0
            var bestErr16 = Float.MAX_VALUE
            for (dy in -4..4) {
                for (dx in -4..4) {
                    val err = evalScaledSad(ref.l16, cur.l16, ref.l16W, ref.l16H, dx.toFloat(), dy.toFloat(), 1.0f, stride = 2)
                    if (err < bestErr16) {
                        bestErr16 = err
                        bestDx16 = dx
                        bestDy16 = dy
                    }
                }
            }

            // Level 1 (1/8 res): refine +-2 px AND search +-2.5% radial focus-breathing scale
            val scalesCoarse = if (searchScale) {
                floatArrayOf(0.975f, 0.9875f, 1.0f, 1.0125f, 1.025f)
            } else {
                floatArrayOf(1.0f)
            }
            var bestDx8 = bestDx16 * 2
            var bestDy8 = bestDy16 * 2
            var bestScale = 1.0f
            var bestErr8 = Float.MAX_VALUE
            val baseDx8 = bestDx16 * 2
            val baseDy8 = bestDy16 * 2
            for (s in scalesCoarse) {
                for (dy in (baseDy8 - 2)..(baseDy8 + 2)) {
                    for (dx in (baseDx8 - 2)..(baseDx8 + 2)) {
                        val err = evalScaledSad(ref.l8, cur.l8, ref.l8W, ref.l8H, dx.toFloat(), dy.toFloat(), s, stride = 3)
                        if (err < bestErr8) {
                            bestErr8 = err
                            bestDx8 = dx
                            bestDy8 = dy
                            bestScale = s
                        }
                    }
                }
            }

            // Level 0 (1/4 res): fine refine +-2 px and +-0.5% radial focus-breathing scale
            val scalesFine = if (searchScale) {
                floatArrayOf(
                    (bestScale - 0.005f).coerceIn(0.975f, 1.025f),
                    bestScale,
                    (bestScale + 0.005f).coerceIn(0.975f, 1.025f)
                )
            } else {
                floatArrayOf(1.0f)
            }
            var bestDx4 = bestDx8 * 2
            var bestDy4 = bestDy8 * 2
            var finalScale = bestScale
            var bestErr4 = Float.MAX_VALUE
            val baseDx4 = bestDx8 * 2
            val baseDy4 = bestDy8 * 2
            for (s in scalesFine) {
                for (dy in (baseDy4 - 2)..(baseDy4 + 2)) {
                    for (dx in (baseDx4 - 2)..(baseDx4 + 2)) {
                        val err = evalScaledSad(ref.l4, cur.l4, ref.l4W, ref.l4H, dx.toFloat(), dy.toFloat(), s, stride = 4)
                        if (err < bestErr4) {
                            bestErr4 = err
                            bestDx4 = dx
                            bestDy4 = dy
                            finalScale = s
                        }
                    }
                }
            }

            val fullDx = bestDx4 * 4f
            val fullDy = bestDy4 * 4f
            val accepted = bestErr4 <= maxMeanAbsError && abs(fullDx) <= 68f && abs(fullDy) <= 68f
            return AlignmentTransform(fullDx, fullDy, finalScale, bestErr4, accepted)
        }

        private fun evalScaledSad(
            ref: ByteArray,
            cur: ByteArray,
            w: Int,
            h: Int,
            dx: Float,
            dy: Float,
            scale: Float,
            stride: Int
        ): Float {
            val marginX = (w / 8).coerceAtLeast(4)
            val marginY = (h / 8).coerceAtLeast(4)
            val cx = w * 0.5f
            val cy = h * 0.5f

            // Pass 1: mean brightness offset (so minor exposure/flicker never fools registration)
            var sumDiff = 0L
            var count = 0
            var y = marginY
            while (y < h - marginY) {
                val rRow = y * w
                val wy = cy + (y - cy) * scale + dy
                val iy = wy.toInt()
                if (iy in 0 until h) {
                    val cRow = iy * w
                    var x = marginX
                    while (x < w - marginX) {
                        val wx = cx + (x - cx) * scale + dx
                        val ix = wx.toInt()
                        if (ix in 0 until w) {
                            sumDiff += (cur[cRow + ix].toInt() and 0xFF) - (ref[rRow + x].toInt() and 0xFF)
                            count++
                        }
                        x += stride
                    }
                }
                y += stride
            }
            if (count < 16) return 255f
            val meanBias = (sumDiff / count).toInt().coerceIn(-25, 25)

            // Pass 2: mean-compensated SAD
            var sad = 0L
            y = marginY
            while (y < h - marginY) {
                val rRow = y * w
                val wy = cy + (y - cy) * scale + dy
                val iy = wy.toInt()
                if (iy in 0 until h) {
                    val cRow = iy * w
                    var x = marginX
                    while (x < w - marginX) {
                        val wx = cx + (x - cx) * scale + dx
                        val ix = wx.toInt()
                        if (ix in 0 until w) {
                            val rv = ref[rRow + x].toInt() and 0xFF
                            val cv = (cur[cRow + ix].toInt() and 0xFF) - meanBias
                            sad += abs(rv - cv)
                        }
                        x += stride
                    }
                }
                y += stride
            }
            return sad.toFloat() / count.toFloat()
        }

        fun sampleBilinearArgb(
            pixels: IntArray,
            w: Int,
            h: Int,
            fx: Float,
            fy: Float
        ): Int {
            val x0 = fx.toInt().coerceIn(0, w - 1)
            val y0 = fy.toInt().coerceIn(0, h - 1)
            val x1 = (x0 + 1).coerceAtMost(w - 1)
            val y1 = (y0 + 1).coerceAtMost(h - 1)
            val ax = ((fx - x0).coerceIn(0f, 1f) * 256f).toInt()
            val ay = ((fy - y0).coerceIn(0f, 1f) * 256f).toInt()
            val iax = 256 - ax
            val iay = 256 - ay

            val p00 = pixels[y0 * w + x0]
            val p10 = pixels[y0 * w + x1]
            val p01 = pixels[y1 * w + x0]
            val p11 = pixels[y1 * w + x1]

            val w00 = iax * iay
            val w10 = ax * iay
            val w01 = iax * ay
            val w11 = ax * ay

            val r = ((((p00 ushr 16) and 0xFF) * w00 + ((p10 ushr 16) and 0xFF) * w10 +
                ((p01 ushr 16) and 0xFF) * w01 + ((p11 ushr 16) and 0xFF) * w11) ushr 16).coerceIn(0, 255)
            val g = ((((p00 ushr 8) and 0xFF) * w00 + ((p10 ushr 8) and 0xFF) * w10 +
                ((p01 ushr 8) and 0xFF) * w01 + ((p11 ushr 8) and 0xFF) * w11) ushr 16).coerceIn(0, 255)
            val b = (((p00 and 0xFF) * w00 + (p10 and 0xFF) * w10 +
                (p01 and 0xFF) * w01 + (p11 and 0xFF) * w11) ushr 16).coerceIn(0, 255)
            return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
    }

    /**
     * Streaming single-buffer Computational Long Exposure accumulator.
     * Never holds multiple full-res bitmaps in RAM: each incoming frame is aligned via
     * 3-level pyramid + safety bailout gate (when handheld) and accumulated into one reusable RGB float buffer.
     */
    class LongExposureAccumulator(
        val width: Int,
        val height: Int,
        private val style: LongExposureStyle,
        private val handheldAlign: Boolean
    ) {
        private val n = width * height
        private val accR = FloatArray(n)
        private val accG = FloatArray(n)
        private val accB = FloatArray(n)
        private var refPyramid: LumaPyramid? = null
        var frameCount: Int = 0
            private set

        fun accumulate(frame: Bitmap) {
            if (frame.width != width || frame.height != height) return
            val pixels = IntArray(n)
            frame.getPixels(pixels, 0, width, 0, 0, width, height)

            var transform = AlignmentTransform(0f, 0f, 1.0f, 0f, true)
            if (handheldAlign) {
                val curPyr = PyramidAligner.build(pixels, width, height)
                val refPyr = refPyramid
                if (refPyr == null) {
                    refPyramid = curPyr
                } else {
                    // Safety bailout gate: discard severely jerked handheld frames to prevent double-ghosting
                    val maxErr = if (style == LongExposureStyle.LIGHT_TRAILS) 18.0f else 12.5f
                    transform = PyramidAligner.align(refPyr, curPyr, searchScale = false, maxMeanAbsError = maxErr)
                    if (!transform.accepted) return
                }
            }

            if (frameCount == 0) {
                for (i in 0 until n) {
                    val px = pixels[i]
                    accR[i] = ((px ushr 16) and 0xFF).toFloat()
                    accG[i] = ((px ushr 8) and 0xFF).toFloat()
                    accB[i] = (px and 0xFF).toFloat()
                }
                frameCount = 1
                return
            }

            frameCount++
            val invN = 1.0f / frameCount.toFloat()
            val prevW = 1.0f - invN
            val dx = transform.dx.toInt()
            val dy = transform.dy.toInt()

            for (y in 0 until height) {
                val sy = (y + dy).coerceIn(0, height - 1)
                val dstRow = y * width
                val srcRow = sy * width
                for (x in 0 until width) {
                    val sx = (x + dx).coerceIn(0, width - 1)
                    val px = pixels[srcRow + sx]
                    val r = ((px ushr 16) and 0xFF).toFloat()
                    val g = ((px ushr 8) and 0xFF).toFloat()
                    val b = (px and 0xFF).toFloat()
                    val i = dstRow + x
                    when (style) {
                        LongExposureStyle.LIGHT_TRAILS -> {
                            val newL = 0.299f * r + 0.587f * g + 0.114f * b
                            val oldL = 0.299f * accR[i] + 0.587f * accG[i] + 0.114f * accB[i]
                            if (newL > oldL) {
                                accR[i] = max(accR[i], r)
                                accG[i] = max(accG[i], g)
                                accB[i] = max(accB[i], b)
                            } else {
                                accR[i] = accR[i] * 0.92f + r * 0.08f
                                accG[i] = accG[i] * 0.92f + g * 0.08f
                                accB[i] = accB[i] * 0.92f + b * 0.08f
                            }
                        }
                        LongExposureStyle.SILKY_WATER -> {
                            accR[i] = accR[i] * prevW + r * invN
                            accG[i] = accG[i] * prevW + g * invN
                            accB[i] = accB[i] * prevW + b * invN
                        }
                        LongExposureStyle.ASTRO -> {
                            val dr = (r - accR[i]).coerceIn(-28f, 42f)
                            val dg = (g - accG[i]).coerceIn(-28f, 42f)
                            val db = (b - accB[i]).coerceIn(-28f, 42f)
                            accR[i] = (accR[i] + dr * invN * 1.15f).coerceIn(0f, 255f)
                            accG[i] = (accG[i] + dg * invN * 1.15f).coerceIn(0f, 255f)
                            accB[i] = (accB[i] + db * invN * 1.15f).coerceIn(0f, 255f)
                        }
                    }
                }
            }
        }

        fun buildBitmap(): Bitmap {
            val outPixels = IntArray(n)
            for (i in 0 until n) {
                var r = accR[i]
                var g = accG[i]
                var b = accB[i]
                if (style == LongExposureStyle.ASTRO) {
                    val yL = 0.299f * r + 0.587f * g + 0.114f * b
                    if (yL < 14f) {
                        val floorScale = (yL / 14f).coerceIn(0.45f, 1.0f)
                        r *= floorScale; g *= floorScale; b *= floorScale
                    } else if (yL > 60f) {
                        r = (r * 1.08f).coerceAtMost(255f)
                        g = (g * 1.08f).coerceAtMost(255f)
                        b = (b * 1.10f).coerceAtMost(255f)
                    }
                }
                val ri = r.toInt().coerceIn(0, 255)
                val gi = g.toInt().coerceIn(0, 255)
                val bi = b.toInt().coerceIn(0, 255)
                outPixels[i] = (0xFF shl 24) or (ri shl 16) or (gi shl 8) or bi
            }
            return Bitmap.createBitmap(outPixels, width, height, Bitmap.Config.ARGB_8888)
        }
    }

    /**
     * v5.4.1 Ghost-Free & Grain-Free 3-Point Macro Focus Stack Accumulator (Near -> Mid -> Far).
     * 1) Aligns every incoming frame to Frame 0 via 3-level luma pyramid (+-64px shift + +-2.5% radial focus-breathing scale)
     *    with a Safety Bailout Gate that discards severely jerked frames instead of ghosting double objects.
     * 2) Computes Sobel Tenengrad energy blurred by a fast separable 9x9 box filter so coherent text/edges win as smooth regions.
     * 3) Applies an ISO-scaled flat-region noise gate so smooth white paper averages cleanly instead of salt-and-pepper speckle.
     */
    class FocusStackAccumulator(
        val width: Int,
        val height: Int,
        private val shotIso: Int = 100
    ) {
        private val n = width * height
        private val sumR = FloatArray(n)
        private val sumG = FloatArray(n)
        private val sumB = FloatArray(n)
        private val sumW = FloatArray(n)
        private var refPyramid: LumaPyramid? = null
        var frameCount: Int = 0
            private set

        fun accumulate(frame: Bitmap) {
            if (frame.width != width || frame.height != height) return
            val rawPixels = IntArray(n)
            frame.getPixels(rawPixels, 0, width, 0, 0, width, height)

            val curPyr = PyramidAligner.build(rawPixels, width, height)
            val refPyr = refPyramid
            val alignedPixels: IntArray
            if (refPyr == null) {
                refPyramid = curPyr
                alignedPixels = rawPixels
            } else {
                // Multi-scale pyramid alignment + +-2.5% radial focus-breathing scale match + bailout gate
                val tf = PyramidAligner.align(refPyr, curPyr, searchScale = true, maxMeanAbsError = 14.5f)
                if (!tf.accepted) {
                    // Discard severely misaligned frame cleanly rather than ghosting double glasses/text
                    return
                }
                val needsWarp = abs(tf.dx) > 0.5f || abs(tf.dy) > 0.5f || abs(tf.scale - 1.0f) > 0.001f
                if (needsWarp) {
                    alignedPixels = IntArray(n)
                    val cx = width * 0.5f
                    val cy = height * 0.5f
                    val s = tf.scale
                    val dx = tf.dx
                    val dy = tf.dy
                    for (y in 0 until height) {
                        val fy = cy + (y - cy) * s + dy
                        val rowOff = y * width
                        for (x in 0 until width) {
                            val fx = cx + (x - cx) * s + dx
                            alignedPixels[rowOff + x] = PyramidAligner.sampleBilinearArgb(rawPixels, width, height, fx, fy)
                        }
                    }
                } else {
                    alignedPixels = rawPixels
                }
            }

            // Compute aligned luma
            val luma = ByteArray(n)
            for (i in 0 until n) {
                val px = alignedPixels[i]
                luma[i] = ((77 * ((px ushr 16) and 0xFF) + 150 * ((px ushr 8) and 0xFF) + 29 * (px and 0xFF)) ushr 8).toByte()
            }

            // 1/2-res Sobel Tenengrad energy map
            val sw = (width / 2).coerceAtLeast(8)
            val sh = (height / 2).coerceAtLeast(8)
            val energy = FloatArray(sw * sh)
            for (sy in 1 until sh - 1) {
                val y = sy * 2
                val rPrev = (y - 1) * width
                val rCurr = y * width
                val rNext = (y + 1) * width
                val sRow = sy * sw
                for (sx in 1 until sw - 1) {
                    val x = sx * 2
                    val tl = luma[rPrev + x - 1].toInt() and 0xFF
                    val tc = luma[rPrev + x].toInt() and 0xFF
                    val tr = luma[rPrev + x + 1].toInt() and 0xFF
                    val ml = luma[rCurr + x - 1].toInt() and 0xFF
                    val mr = luma[rCurr + x + 1].toInt() and 0xFF
                    val bl = luma[rNext + x - 1].toInt() and 0xFF
                    val bc = luma[rNext + x].toInt() and 0xFF
                    val br = luma[rNext + x + 1].toInt() and 0xFF
                    val gx = -tl - 2 * ml - bl + tr + 2 * mr + br
                    val gy = -tl - 2 * tc - tr + bl + 2 * bc + br
                    energy[sRow + sx] = (gx * gx + gy * gy).toFloat()
                }
            }

            // Fast O(1) separable 9x9 box blur on Tenengrad energy map (eliminates 1px sensor noise spikes)
            val tempH = FloatArray(sw * sh)
            val radius = 4 // 2*4 + 1 = 9x9 kernel
            for (sy in 0 until sh) {
                val rowOff = sy * sw
                var runSum = 0f
                for (dx in -radius..radius) {
                    runSum += energy[rowOff + dx.coerceIn(0, sw - 1)]
                }
                for (sx in 0 until sw) {
                    tempH[rowOff + sx] = runSum / 9f
                    val removeX = (sx - radius).coerceIn(0, sw - 1)
                    val addX = (sx + radius + 1).coerceIn(0, sw - 1)
                    runSum += energy[rowOff + addX] - energy[rowOff + removeX]
                }
            }
            val smoothEnergy = FloatArray(sw * sh)
            for (sx in 0 until sw) {
                var runSum = 0f
                for (dy in -radius..radius) {
                    runSum += tempH[dy.coerceIn(0, sh - 1) * sw + sx]
                }
                for (sy in 0 until sh) {
                    smoothEnergy[sy * sw + sx] = runSum / 9f
                    val removeY = (sy - radius).coerceIn(0, sh - 1)
                    val addY = (sy + radius + 1).coerceIn(0, sh - 1)
                    runSum += tempH[addY * sw + sx] - tempH[removeY * sw + sx]
                }
            }

            // ISO-scaled flat-region noise gate: smooth white paper blends cleanly via equal averaging
            // instead of winner-take-all noise switching, while coherent text/edges win cleanly!
            val noiseFloor = 220f + shotIso.coerceIn(50, 3200) * 1.65f
            val weights = FloatArray(sw * sh)
            for (i in smoothEnergy.indices) {
                val e = smoothEnergy[i]
                if (e <= noiseFloor) {
                    weights[i] = 1.0f
                } else {
                    val excess = ((e - noiseFloor) / (noiseFloor * 1.4f)).coerceIn(0f, 12f)
                    weights[i] = 1.0f + excess * excess * 4.5f
                }
            }

            for (y in 0 until height) {
                val sy = (y ushr 1).coerceIn(0, sh - 1)
                val rowOff = y * width
                val sRow = sy * sw
                for (x in 0 until width) {
                    val sx = (x ushr 1).coerceIn(0, sw - 1)
                    val wVal = weights[sRow + sx]
                    val i = rowOff + x
                    val px = alignedPixels[i]
                    sumR[i] += ((px ushr 16) and 0xFF) * wVal
                    sumG[i] += ((px ushr 8) and 0xFF) * wVal
                    sumB[i] += (px and 0xFF) * wVal
                    sumW[i] += wVal
                }
            }
            frameCount++
        }

        fun buildBitmap(): Bitmap {
            val outPixels = IntArray(n)
            for (i in 0 until n) {
                val invW = 1.0f / sumW[i].coerceAtLeast(0.001f)
                val r = (sumR[i] * invW + 0.5f).toInt().coerceIn(0, 255)
                val g = (sumG[i] * invW + 0.5f).toInt().coerceIn(0, 255)
                val b = (sumB[i] * invW + 0.5f).toInt().coerceIn(0, 255)
                outPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
            return Bitmap.createBitmap(outPixels, width, height, Bitmap.Config.ARGB_8888)
        }
    }
}
