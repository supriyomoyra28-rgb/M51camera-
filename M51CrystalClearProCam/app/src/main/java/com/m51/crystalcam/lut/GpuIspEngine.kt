package com.m51.crystalcam.lut

import android.graphics.Bitmap
import android.graphics.RectF
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLUtils
import android.util.Log
import com.m51.crystalcam.camera.IspImageProcessor
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.pow

/**
 * 16-Bit Linear Half-Float (GL_RGBA16F) OpenGL ES 3.0/3.2 Offscreen FBO Engine
 * + Single-Pass Tiled OpenGL ES 3.0 GL_TEXTURE_3D Photo Baker (4 horizontal tiles,
 *   64px overlap, tone curve, 0.55px deconvolution, LUT, triangular dithering)
 * + Directional Lanczos-3 (6x6 anti-ringing) Tiled OpenGL ES 3.0 64MP/32MP Super-Res Upscaler
 * with automatic CPU fallback if headless EGL3 is unavailable.
 */
class GpuIspEngine {

    private var fboId = 0
    private var colorTexId = 0
    private var fboWidth = 0
    private var fboHeight = 0
    var is16BitFloatActive: Boolean = false
        private set

    fun ensureFbo(width: Int, height: Int): Boolean {
        val w = width.coerceAtLeast(1)
        val h = height.coerceAtLeast(1)
        if (fboId != 0 && colorTexId != 0 && fboWidth == w && fboHeight == h) {
            return true
        }
        release()

        val fbos = IntArray(1)
        val texs = IntArray(1)
        GLES30.glGenFramebuffers(1, fbos, 0)
        GLES30.glGenTextures(1, texs, 0)
        fboId = fbos[0]
        colorTexId = texs[0]
        fboWidth = w
        fboHeight = h

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, colorTexId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F,
            w, h, 0, GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, null
        )
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
        GLES30.glFramebufferTexture2D(
            GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
            GLES30.GL_TEXTURE_2D, colorTexId, 0
        )

        var status = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
        if (status == GLES30.GL_FRAMEBUFFER_COMPLETE) {
            is16BitFloatActive = true
        } else {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, colorTexId)
            GLES30.glTexImage2D(
                GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8,
                w, h, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null
            )
            GLES30.glFramebufferTexture2D(
                GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES30.GL_TEXTURE_2D, colorTexId, 0
            )
            status = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
            is16BitFloatActive = false
        }

        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)

        if (status != GLES30.GL_FRAMEBUFFER_COMPLETE) {
            release()
            return false
        }
        return true
    }

    fun bindForWrite() {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
        GLES30.glViewport(0, 0, fboWidth, fboHeight)
    }

    fun bindForRead(textureUnit: Int) {
        GLES30.glActiveTexture(textureUnit)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, colorTexId)
    }

    fun release() {
        if (fboId != 0) {
            GLES30.glDeleteFramebuffers(1, intArrayOf(fboId), 0)
            fboId = 0
        }
        if (colorTexId != 0) {
            GLES30.glDeleteTextures(1, intArrayOf(colorTexId), 0)
            colorTexId = 0
        }
        fboWidth = 0
        fboHeight = 0
        is16BitFloatActive = false
    }

    companion object {
        private const val TAG = "GpuIspEngine"
        private const val TILE_COUNT = 4
        private const val SEAM_PAD_PX = 64
        private const val READBACK_STRIP_ROWS = 128
        private const val EGL_OPENGL_ES3_BIT_KHR = 0x00000040

        private const val TILED_VERTEX_SHADER = """#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aTexCoord;
out vec2 vTexCoord;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vTexCoord = aTexCoord;
}
"""

        // Single-pass highp linear color + 0.55px halo-free deconvolution + tone curve + GL_TEXTURE_3D LUT + triangular dithering
        private const val TILED_FRAGMENT_SHADER = """#version 300 es
precision highp float;
precision highp sampler3D;

in vec2 vTexCoord;
out vec4 fragColor;

uniform sampler2D uSrcTex;
uniform sampler3D uLutTex;
uniform vec2 uTexelSize;
uniform float uWarmth;
uniform float uTone;
uniform float uHasStyle;
uniform float uLutIntensity;
uniform float uLutSize;
uniform float uHasLut;
uniform float uSharpenStrength;
uniform vec2 uToneCurve[8];
uniform float uHasToneCurve;
uniform float uFaceDetected;
uniform vec4 uFaceRect;
uniform vec2 uTileYRange;

vec3 srgbToLinear(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(2.2));
}

vec3 linearToSrgb(vec3 c) {
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}

float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float evalCurve(float x) {
    float cx = clamp(x, 0.0, 1.0);
    for (int i = 0; i < 7; i++) {
        if (cx <= uToneCurve[i + 1].x || i == 6) {
            float span = max(uToneCurve[i + 1].x - uToneCurve[i].x, 0.0001);
            float t = clamp((cx - uToneCurve[i].x) / span, 0.0, 1.0);
            return mix(uToneCurve[i].y, uToneCurve[i + 1].y, t);
        }
    }
    return cx;
}

float triangularDither(vec2 fragCoord) {
    vec2 p = floor(fragCoord);
    float h1 = fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
    float h2 = fract(sin(dot(p + vec2(37.0, 17.0), vec2(12.9898, 78.233))) * 43758.5453);
    return (h1 - h2) * (0.5 / 255.0);
}

void main() {
    vec3 srgb = texture(uSrcTex, vTexCoord).rgb;
    vec3 lin = srgbToLinear(srgb);

    // 1. Halo-free 0.55px luminance deconvolution sharpening in linear space
    if (uSharpenStrength > 0.001) {
        vec2 dx = vec2(uTexelSize.x * 0.55, 0.0);
        vec2 dy = vec2(0.0, uTexelSize.y * 0.55);
        float cL = luma(lin);
        float nL = luma(srgbToLinear(texture(uSrcTex, vTexCoord - dy).rgb));
        float sL = luma(srgbToLinear(texture(uSrcTex, vTexCoord + dy).rgb));
        float wL = luma(srgbToLinear(texture(uSrcTex, vTexCoord - dx).rgb));
        float eL = luma(srgbToLinear(texture(uSrcTex, vTexCoord + dx).rgb));
        float avgL = 0.25 * (nL + sL + wL + eL);
        float detail = clamp((cL - avgL) * uSharpenStrength, -0.045, 0.045);
        // v5.2.0 Shadow-zone local micro-contrast for crisp deep foliage separation without lifting black floor
        float shadowMask = smoothstep(0.015, 0.08, cL) * (1.0 - smoothstep(0.24, 0.45, cL));
        float shadowPop = clamp((cL - avgL) * 0.45 * shadowMask, -0.022, 0.028);
        lin = clamp(lin + vec3(detail + shadowPop), 0.0, 1.0);
    }

    // 2. Skin-tone luminance-protected Photographic Style (linear light)
    if (uHasStyle > 0.5) {
        float skinW = 0.0;
        if (srgb.r > srgb.g && srgb.g > srgb.b) {
            float w1 = clamp(1.0 - abs((srgb.r - srgb.g) - 0.16) * 3.8, 0.0, 1.0);
            float w2 = clamp(1.0 - abs((srgb.g - srgb.b) - 0.12) * 3.8, 0.0, 1.0);
            skinW = w1 * w2;
        }
        float toneEff = uTone * (1.0 - 0.55 * skinW);
        float gammaExp = clamp(1.0 - toneEff * 0.34, 0.62, 1.48);
        lin = pow(clamp(lin, 0.0, 1.0), vec3(gammaExp));

        float warmEff = uWarmth * (1.0 - 0.42 * skinW);
        lin.r = clamp(lin.r * (1.0 + warmEff * 0.18), 0.0, 1.0);
        lin.g = clamp(lin.g * (1.0 + warmEff * 0.03), 0.0, 1.0);
        lin.b = clamp(lin.b * (1.0 - warmEff * 0.18), 0.0, 1.0);
    }

    // 2b. v5.2.0 Foliage-safe neutral magenta damper (skin tones have r>g>b so magentaExcess=0)
    float maxC = max(lin.r, max(lin.g, lin.b));
    float minC = min(lin.r, min(lin.g, lin.b));
    float neutralMask = clamp(1.0 - (maxC - minC) * 3.5, 0.0, 1.0);
    float magentaExcess = max(0.0, min(lin.r, lin.b) - lin.g);
    lin.g = clamp(lin.g + magentaExcess * neutralMask * 0.42, 0.0, 1.0);

    // 2c. v5.2.0 Smooth C1 filmic highlight rolloff above linear 0.78 (no hard sky/wall clipping)
    float hiL = luma(lin);
    if (hiL > 0.78) {
        float over = hiL - 0.78;
        float rolledL = 0.78 + 0.22 * (over / (0.22 + over));
        lin = clamp(lin * (rolledL / max(hiL, 0.0001)), 0.0, 1.0);
    }

    vec3 outSrgb = linearToSrgb(lin);

    // 3. Optional XML Tone Curve in sRGB space (luminance-preserving chroma blend)
    if (uHasToneCurve > 0.5) {
        vec3 curved = vec3(evalCurve(outSrgb.r), evalCurve(outSrgb.g), evalCurve(outSrgb.b));
        outSrgb = mix(outSrgb, curved, 0.65);
    }

    // 3b. v5.4.0 AI Eyeglass Blue/Violet Specular Glare Suppressor (upper half of detected face)
    if (uFaceDetected > 0.5 && uFaceRect.z > uFaceRect.x && uFaceRect.w > uFaceRect.y) {
        float fullY = uTileYRange.x + vTexCoord.y * uTileYRange.y;
        float eyeBottom = mix(uFaceRect.y, uFaceRect.w, 0.58);
        float inX = smoothstep(uFaceRect.x - 0.02, uFaceRect.x + 0.02, vTexCoord.x) *
                    (1.0 - smoothstep(uFaceRect.z - 0.02, uFaceRect.z + 0.02, vTexCoord.x));
        float inY = smoothstep(uFaceRect.y - 0.02, uFaceRect.y + 0.02, fullY) *
                    (1.0 - smoothstep(eyeBottom - 0.02, eyeBottom + 0.02, fullY));
        float eyeZone = inX * inY;
        if (eyeZone > 0.01) {
            float yGlare = luma(outSrgb);
            float blueDom = outSrgb.b - outSrgb.g;
            if (yGlare > 0.76 && blueDom > 0.03 && outSrgb.b >= outSrgb.r * 0.90) {
                float glareW = eyeZone * smoothstep(0.76, 0.92, yGlare) * clamp(blueDom * 5.0, 0.0, 1.0);
                // Damp narrow-band blue/violet specular chroma by ~20% + soft highlight knee
                vec3 neutral = vec3(yGlare);
                vec3 damped = mix(outSrgb, neutral, 0.20 * glareW);
                float kneeL = 0.76 + (yGlare - 0.76) * (1.0 - 0.18 * glareW);
                outSrgb = clamp(damped * (kneeL / max(yGlare, 0.0001)), 0.0, 1.0);
            }
        }
    }

    // 4. Hardware trilinear GL_TEXTURE_3D .cube LUT lookup with 28% face skin-tone protection
    if (uHasLut > 0.5 && uLutIntensity > 0.005) {
        float scale = (uLutSize - 1.0) / uLutSize;
        float offset = 0.5 / uLutSize;
        vec3 lutCoord = clamp(outSrgb, 0.0, 1.0) * scale + offset;
        vec3 graded = texture(uLutTex, lutCoord).rgb;
        float effLut = clamp(uLutIntensity, 0.0, 1.0);
        if (uFaceDetected > 0.5 && outSrgb.r > outSrgb.g && outSrgb.g > outSrgb.b) {
            float sw1 = clamp(1.0 - abs((outSrgb.r - outSrgb.g) - 0.16) * 3.6, 0.0, 1.0);
            float sw2 = clamp(1.0 - abs((outSrgb.g - outSrgb.b) - 0.12) * 3.6, 0.0, 1.0);
            effLut = effLut * (1.0 - 0.28 * sw1 * sw2);
        }
        outSrgb = mix(outSrgb, graded, effLut);
    }

    // 5. Triangular dithering before 8-bit quantization
    outSrgb = clamp(outSrgb + vec3(triangularDither(gl_FragCoord.xy)), 0.0, 1.0);
    fragColor = vec4(outSrgb, 1.0);
}
"""

        // Directional Anti-Ringing Lanczos-3 (6x6) GLSL ES 3.00 Upscaler for true 64MP (9248x6936) & 32MP (6528x4896)
        private const val LANCZOS3_FRAGMENT_SHADER = """#version 300 es
precision highp float;

in vec2 vTexCoord;
out vec4 fragColor;

uniform sampler2D uSrcTex;
uniform vec2 uSrcSize;
uniform vec2 uOutRectUvY; // (vStart, vSpan) inside padded source tile

const float PI = 3.14159265359;

float lanczos3(float x) {
    float ax = abs(x);
    if (ax < 1e-5) return 1.0;
    if (ax >= 3.0) return 0.0;
    float px = PI * ax;
    return (sin(px) / px) * (sin(px / 3.0) / (px / 3.0));
}

float triangularDither(vec2 fragCoord) {
    vec2 p = floor(fragCoord);
    float h1 = fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
    float h2 = fract(sin(dot(p + vec2(37.0, 17.0), vec2(12.9898, 78.233))) * 43758.5453);
    return (h1 - h2) * (0.5 / 255.0);
}

void main() {
    vec2 uv = vec2(vTexCoord.x, uOutRectUvY.x + vTexCoord.y * uOutRectUvY.y);
    vec2 srcPos = uv * uSrcSize - vec2(0.5);
    vec2 base = floor(srcPos);
    vec2 frac = srcPos - base;

    vec3 sum = vec3(0.0);
    float wSum = 0.0;
    vec3 min2x2 = vec3(1.0);
    vec3 max2x2 = vec3(0.0);

    // 6x6 separable Lanczos-3 tap accumulation with local 2x2 anti-ringing envelope
    for (int j = -2; j <= 3; j++) {
        float wy = lanczos3(float(j) - frac.y);
        float sy = clamp((base.y + float(j) + 0.5) / uSrcSize.y, 0.0, 1.0);
        for (int i = -2; i <= 3; i++) {
            float wx = lanczos3(float(i) - frac.x);
            float w = wx * wy;
            float sx = clamp((base.x + float(i) + 0.5) / uSrcSize.x, 0.0, 1.0);
            vec3 c = texture(uSrcTex, vec2(sx, sy)).rgb;
            sum += c * w;
            wSum += w;
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                min2x2 = min(min2x2, c);
                max2x2 = max(max2x2, c);
            }
        }
    }

    vec3 lanczosColor = clamp(sum / max(wSum, 1e-5), 0.0, 1.0);
    // Directional anti-ringing clamp prevents dark/bright halos around high-contrast edges
    vec3 clamped = clamp(lanczosColor, min2x2, max2x2);
    vec3 outColor = mix(lanczosColor, clamped, 0.85);
    outColor = clamp(outColor + vec3(triangularDither(gl_FragCoord.xy)), 0.0, 1.0);
    fragColor = vec4(outColor, 1.0);
}
"""

        /**
         * Single-pass tiled OpenGL ES 3.0 GPU photo baker.
         * Processes up to 64MP (9248x6936) in 4 overlapping horizontal tiles (64px seam padding,
         * peak GPU tile RAM < 60MB) with hardware GL_TEXTURE_3D LUT lookup, XML tone curve,
         * linear photographic style, 0.55px halo-free sharpening, and triangular dithering.
         * Automatically falls back to CPU mirror if headless EGL3 is unavailable.
         */
        suspend fun bakeLookAndStyleTiledGpu(
            source: Bitmap,
            warmth: Float,
            tone: Float,
            lut: CubeLut3D?,
            lutIntensity: Float,
            sharpenStrength: Float = 0.22f,
            toneCurve: FloatArray? = null,
            faceDetected: Boolean = false,
            faceRectNorm: RectF? = null
        ): Bitmap = withContext(Dispatchers.Default) {
            val hasStyle = abs(warmth) > 0.02f || abs(tone) > 0.02f
            val hasLut = lut != null && !lut.isNeutralIdentity && lutIntensity > 0.01f
            val hasCurve = toneCurve != null && toneCurve.size >= 16
            val hasFaceGlareGuard = faceDetected && faceRectNorm != null
            if (!hasStyle && !hasLut && !hasCurve && !hasFaceGlareGuard) return@withContext source

            val gpuResult = try {
                renderTiledOnHeadlessGles3(
                    source = source,
                    warmth = warmth,
                    tone = tone,
                    hasStyle = hasStyle,
                    lut = if (hasLut) lut else null,
                    lutIntensity = lutIntensity.coerceIn(0f, 1f),
                    sharpenStrength = sharpenStrength,
                    toneCurve = if (hasCurve) toneCurve else null,
                    faceDetected = faceDetected,
                    faceRectNorm = faceRectNorm
                )
            } catch (ce: CancellationException) {
                throw ce
            } catch (err: Throwable) {
                Log.w(TAG, "Headless GLES3 tiled bake failed, falling back to CPU: ${err.message}")
                null
            }

            if (gpuResult != null) return@withContext gpuResult

            // Emergency CPU fallback if EGL/GLES3 context creation is unsupported
            var current = source
            if (hasStyle) {
                val styled = applyPhotographicStyleToBitmap(current, warmth, tone)
                if (styled !== current && current !== source) current.recycle()
                current = styled
            }
            if (hasLut && lut != null) {
                val graded = LutEngine.applyLutToBitmap(current, lut, lutIntensity)
                if (graded !== current && current !== source) current.recycle()
                current = graded
            }
            current
        }

        /**
         * Tiled OpenGL ES 3.0 Directional Lanczos-3 (6x6 anti-ringing) Super-Resolution upscaler
         * for reconstructing genuine 64MP (9248x6936) rear and 32MP (6528x4896) front frames
         * in 4 overlapping horizontal GPU tiles (< 60MB peak GPU tile RAM).
         * Falls back cleanly to CPU stripUpscale2xRemosaic if headless EGL3 is unavailable.
         */
        suspend fun upscaleLanczos3TiledGpu(
            source: Bitmap,
            targetW: Int,
            targetH: Int
        ): Bitmap = withContext(Dispatchers.Default) {
            if (source.width >= targetW && source.height >= targetH) return@withContext source

            val gpuResult = try {
                renderLanczos3TiledOnHeadlessGles3(source, targetW, targetH)
            } catch (ce: CancellationException) {
                throw ce
            } catch (err: Throwable) {
                Log.w(TAG, "Headless GLES3 Lanczos-3 failed, falling back to CPU strip remosaic: ${err.message}")
                null
            }

            gpuResult ?: IspImageProcessor.stripUpscale2xRemosaic(source, targetW, targetH)
        }

        private suspend fun renderLanczos3TiledOnHeadlessGles3(
            source: Bitmap,
            targetW: Int,
            targetH: Int
        ): Bitmap {
            val srcW = source.width
            val srcH = source.height
            val dst = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)

            var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
            var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
            var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE
            var program = 0
            var srcTexId = 0
            var fboId = 0
            var fboTexId = 0

            try {
                eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
                check(eglDisplay != EGL14.EGL_NO_DISPLAY) { "eglGetDisplay failed" }
                val version = IntArray(2)
                check(EGL14.eglInitialize(eglDisplay, version, 0, version, 1)) { "eglInitialize failed" }

                val configAttribs = intArrayOf(
                    EGL14.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
                    EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                    EGL14.EGL_RED_SIZE, 8,
                    EGL14.EGL_GREEN_SIZE, 8,
                    EGL14.EGL_BLUE_SIZE, 8,
                    EGL14.EGL_ALPHA_SIZE, 8,
                    EGL14.EGL_NONE
                )
                val configs = arrayOfNulls<EGLConfig>(1)
                val numConfigs = IntArray(1)
                check(
                    EGL14.eglChooseConfig(eglDisplay, configAttribs, 0, configs, 0, 1, numConfigs, 0) &&
                        numConfigs[0] > 0
                ) { "No GLES3 EGLConfig available" }
                val eglConfig = checkNotNull(configs[0]) { "No GLES3 EGLConfig available" }

                val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE)
                eglContext = EGL14.eglCreateContext(eglDisplay, eglConfig, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
                check(eglContext != EGL14.EGL_NO_CONTEXT) { "eglCreateContext failed" }

                val pbufferAttribs = intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE)
                eglSurface = EGL14.eglCreatePbufferSurface(eglDisplay, eglConfig, pbufferAttribs, 0)
                check(eglSurface != EGL14.EGL_NO_SURFACE) { "eglCreatePbufferSurface failed" }
                check(EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)) { "eglMakeCurrent failed" }

                val maxTexArr = IntArray(1)
                GLES30.glGetIntegerv(GLES30.GL_MAX_TEXTURE_SIZE, maxTexArr, 0)
                val maxTex = maxTexArr[0].coerceAtLeast(4096)
                check(targetW <= maxTex && srcW <= maxTex) { "Target width $targetW exceeds GL_MAX_TEXTURE_SIZE $maxTex" }

                program = compileProgram(TILED_VERTEX_SHADER, LANCZOS3_FRAGMENT_SHADER)
                GLES30.glUseProgram(program)

                val quadData = floatArrayOf(
                    -1f, -1f, 0f, 0f,
                     1f, -1f, 1f, 0f,
                    -1f,  1f, 0f, 1f,
                     1f,  1f, 1f, 1f
                )
                val quadBuf: FloatBuffer = ByteBuffer.allocateDirect(quadData.size * 4)
                    .order(ByteOrder.nativeOrder())
                    .asFloatBuffer()
                    .put(quadData)
                quadBuf.position(0)

                val texIds = IntArray(2)
                GLES30.glGenTextures(2, texIds, 0)
                srcTexId = texIds[0]
                fboTexId = texIds[1]

                val fbos = IntArray(1)
                GLES30.glGenFramebuffers(1, fbos, 0)
                fboId = fbos[0]

                GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTexId)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTexId)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

                GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uSrcTex"), 0)
                val uSrcSizeLoc = GLES30.glGetUniformLocation(program, "uSrcSize")
                val uOutRectUvYLoc = GLES30.glGetUniformLocation(program, "uOutRectUvY")

                GLES30.glEnableVertexAttribArray(0)
                quadBuf.position(0)
                GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, quadBuf)
                GLES30.glEnableVertexAttribArray(1)
                quadBuf.position(2)
                GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, quadBuf)

                // Process output in 4 horizontal tiles (or more if targetH is huge) to keep peak GPU RAM < 60MB
                val outTileMaxH = min(maxTex, (targetH + TILE_COUNT - 1) / TILE_COUNT)
                val numTiles = (targetH + outTileMaxH - 1) / outTileMaxH
                var allocatedFboH = 0
                val maxStripBytes = targetW * min(READBACK_STRIP_ROWS, targetH) * 4
                val readBuf = ByteBuffer.allocateDirect(maxStripBytes).order(ByteOrder.nativeOrder())
                val rawBytes = ByteArray(maxStripBytes)
                val rowPixels = IntArray(targetW * min(READBACK_STRIP_ROWS, targetH))
                val srcPadPx = 16 // >3px Lanczos-3 kernel radius

                for (tileIdx in 0 until numTiles) {
                    currentCoroutineContext().ensureActive()
                    val outY0 = tileIdx * outTileMaxH
                    val outY1 = min(targetH, outY0 + outTileMaxH)
                    val outH = outY1 - outY0
                    if (outH <= 0) continue

                    val exactSrcY0 = outY0.toFloat() * srcH.toFloat() / targetH.toFloat()
                    val exactSrcY1 = outY1.toFloat() * srcH.toFloat() / targetH.toFloat()
                    val srcY0 = (exactSrcY0.toInt() - srcPadPx).coerceAtLeast(0)
                    val srcY1 = (exactSrcY1.toInt() + 1 + srcPadPx).coerceAtMost(srcH)
                    val tileSrcH = (srcY1 - srcY0).coerceAtLeast(1)

                    val srcTileBmp = Bitmap.createBitmap(source, 0, srcY0, srcW, tileSrcH)
                    try {
                        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
                        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTexId)
                        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, srcTileBmp, 0)
                    } finally {
                        srcTileBmp.recycle()
                    }

                    if (outH != allocatedFboH) {
                        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTexId)
                        GLES30.glTexImage2D(
                            GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8,
                            targetW, outH, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null
                        )
                        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
                        GLES30.glFramebufferTexture2D(
                            GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                            GLES30.GL_TEXTURE_2D, fboTexId, 0
                        )
                        val fboStatus = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
                        check(fboStatus == GLES30.GL_FRAMEBUFFER_COMPLETE) { "Lanczos FBO incomplete: $fboStatus" }
                        allocatedFboH = outH
                    } else {
                        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
                    }

                    val vStart = (exactSrcY0 - srcY0.toFloat()) / tileSrcH.toFloat()
                    val vSpan = (exactSrcY1 - exactSrcY0) / tileSrcH.toFloat()

                    // Re-bind srcTexId to GL_TEXTURE0 after any FBO texture resize (prevents sampling fboTexId feedback loop)
                    GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTexId)
                    GLES30.glViewport(0, 0, targetW, outH)
                    GLES30.glUniform2f(uSrcSizeLoc, srcW.toFloat(), tileSrcH.toFloat())
                    GLES30.glUniform2f(uOutRectUvYLoc, vStart, vSpan)
                    GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

                    GLES30.glPixelStorei(GLES30.GL_PACK_ALIGNMENT, 4)
                    var stripY = 0
                    while (stripY < outH) {
                        currentCoroutineContext().ensureActive()
                        val rows = min(READBACK_STRIP_ROWS, outH - stripY)
                        val neededBytes = targetW * rows * 4
                        val pxCount = targetW * rows
                        readBuf.position(0)
                        GLES30.glReadPixels(0, stripY, targetW, rows, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, readBuf)
                        readBuf.position(0)
                        readBuf.get(rawBytes, 0, neededBytes)
                        var bi = 0
                        for (i in 0 until pxCount) {
                            val r = rawBytes[bi].toInt() and 0xFF
                            val g = rawBytes[bi + 1].toInt() and 0xFF
                            val b = rawBytes[bi + 2].toInt() and 0xFF
                            rowPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                            bi += 4
                        }
                        dst.setPixels(rowPixels, 0, targetW, 0, outY0 + stripY, targetW, rows)
                        stripY += rows
                    }
                }

                return dst
            } catch (t: Throwable) {
                dst.recycle()
                throw t
            } finally {
                if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                    if (fboId != 0) GLES30.glDeleteFramebuffers(1, intArrayOf(fboId), 0)
                    val delTex = intArrayOf(srcTexId, fboTexId).filter { it != 0 }.toIntArray()
                    if (delTex.isNotEmpty()) GLES30.glDeleteTextures(delTex.size, delTex, 0)
                    if (program != 0) GLES30.glDeleteProgram(program)
                    EGL14.eglMakeCurrent(eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                    if (eglSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, eglSurface)
                    if (eglContext != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(eglDisplay, eglContext)
                    EGL14.eglTerminate(eglDisplay)
                }
            }
        }

        private suspend fun renderTiledOnHeadlessGles3(
            source: Bitmap,
            warmth: Float,
            tone: Float,
            hasStyle: Boolean,
            lut: CubeLut3D?,
            lutIntensity: Float,
            sharpenStrength: Float,
            toneCurve: FloatArray?,
            faceDetected: Boolean = false,
            faceRectNorm: RectF? = null
        ): Bitmap {
            val fullW = source.width
            val fullH = source.height
            val dst = Bitmap.createBitmap(fullW, fullH, Bitmap.Config.ARGB_8888)

            var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
            var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
            var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE
            var program = 0
            var srcTexId = 0
            var lutTexId = 0
            var fboId = 0
            var fboTexId = 0

            try {
                eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
                check(eglDisplay != EGL14.EGL_NO_DISPLAY) { "eglGetDisplay failed" }
                val version = IntArray(2)
                check(EGL14.eglInitialize(eglDisplay, version, 0, version, 1)) { "eglInitialize failed" }

                val configAttribs = intArrayOf(
                    EGL14.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
                    EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                    EGL14.EGL_RED_SIZE, 8,
                    EGL14.EGL_GREEN_SIZE, 8,
                    EGL14.EGL_BLUE_SIZE, 8,
                    EGL14.EGL_ALPHA_SIZE, 8,
                    EGL14.EGL_NONE
                )
                val configs = arrayOfNulls<EGLConfig>(1)
                val numConfigs = IntArray(1)
                check(
                    EGL14.eglChooseConfig(eglDisplay, configAttribs, 0, configs, 0, 1, numConfigs, 0) &&
                        numConfigs[0] > 0
                ) { "No GLES3 EGLConfig available" }
                val eglConfig = checkNotNull(configs[0]) { "No GLES3 EGLConfig available" }

                val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE)
                eglContext = EGL14.eglCreateContext(eglDisplay, eglConfig, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
                check(eglContext != EGL14.EGL_NO_CONTEXT) { "eglCreateContext failed" }

                val pbufferAttribs = intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE)
                eglSurface = EGL14.eglCreatePbufferSurface(eglDisplay, eglConfig, pbufferAttribs, 0)
                check(eglSurface != EGL14.EGL_NO_SURFACE) { "eglCreatePbufferSurface failed" }
                check(EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)) { "eglMakeCurrent failed" }

                val maxTexArr = IntArray(1)
                GLES30.glGetIntegerv(GLES30.GL_MAX_TEXTURE_SIZE, maxTexArr, 0)
                val maxTex = maxTexArr[0].coerceAtLeast(4096)
                check(fullW <= maxTex) { "Image width $fullW exceeds GL_MAX_TEXTURE_SIZE $maxTex" }

                program = compileProgram(TILED_VERTEX_SHADER, TILED_FRAGMENT_SHADER)
                GLES30.glUseProgram(program)

                val quadData = floatArrayOf(
                    -1f, -1f, 0f, 0f,
                     1f, -1f, 1f, 0f,
                    -1f,  1f, 0f, 1f,
                     1f,  1f, 1f, 1f
                )
                val quadBuf: FloatBuffer = ByteBuffer.allocateDirect(quadData.size * 4)
                    .order(ByteOrder.nativeOrder())
                    .asFloatBuffer()
                    .put(quadData)
                quadBuf.position(0)

                val texIds = IntArray(3)
                GLES30.glGenTextures(3, texIds, 0)
                srcTexId = texIds[0]
                lutTexId = texIds[1]
                fboTexId = texIds[2]

                val fbos = IntArray(1)
                GLES30.glGenFramebuffers(1, fbos, 0)
                fboId = fbos[0]

                // Upload 3D LUT to GL_TEXTURE_3D once for all tiles
                GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
                GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexId)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_R, GLES30.GL_CLAMP_TO_EDGE)
                GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)

                val lutSize = lut?.size ?: 2
                if (lut != null) {
                    val expected = lut.size * lut.size * lut.size * 3
                    check(lut.rgbBytes.size >= expected) { "Invalid LUT byte buffer size" }
                    val lutBuf = ByteBuffer.allocateDirect(expected).order(ByteOrder.nativeOrder())
                    lutBuf.put(lut.rgbBytes, 0, expected)
                    lutBuf.position(0)
                    GLES30.glTexImage3D(
                        GLES30.GL_TEXTURE_3D, 0, GLES30.GL_RGB8,
                        lut.size, lut.size, lut.size,
                        0, GLES30.GL_RGB, GLES30.GL_UNSIGNED_BYTE, lutBuf
                    )
                } else {
                    val identity = ByteBuffer.allocateDirect(24).order(ByteOrder.nativeOrder())
                    for (b in 0..1) for (g in 0..1) for (r in 0..1) {
                        identity.put((r * 255).toByte())
                        identity.put((g * 255).toByte())
                        identity.put((b * 255).toByte())
                    }
                    identity.position(0)
                    GLES30.glTexImage3D(
                        GLES30.GL_TEXTURE_3D, 0, GLES30.GL_RGB8,
                        2, 2, 2, 0, GLES30.GL_RGB, GLES30.GL_UNSIGNED_BYTE, identity
                    )
                }

                GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTexId)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTexId)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

                GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uSrcTex"), 0)
                GLES30.glUniform1i(GLES30.glGetUniformLocation(program, "uLutTex"), 1)
                val uTexelSizeLoc = GLES30.glGetUniformLocation(program, "uTexelSize")
                GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uWarmth"), warmth)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uTone"), tone)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uHasStyle"), if (hasStyle) 1f else 0f)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uLutIntensity"), lutIntensity)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uLutSize"), lutSize.toFloat())
                GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uHasLut"), if (lut != null) 1f else 0f)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uSharpenStrength"), sharpenStrength)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(program, "uFaceDetected"), if (faceDetected) 1f else 0f)
                val uFaceRectLoc = GLES30.glGetUniformLocation(program, "uFaceRect")
                if (faceRectNorm != null) {
                    GLES30.glUniform4f(
                        uFaceRectLoc,
                        faceRectNorm.left.coerceIn(0f, 1f),
                        faceRectNorm.top.coerceIn(0f, 1f),
                        faceRectNorm.right.coerceIn(0f, 1f),
                        faceRectNorm.bottom.coerceIn(0f, 1f)
                    )
                } else {
                    GLES30.glUniform4f(uFaceRectLoc, 0f, 0f, 0f, 0f)
                }
                val uTileYRangeLoc = GLES30.glGetUniformLocation(program, "uTileYRange")

                val curveLoc = GLES30.glGetUniformLocation(program, "uToneCurve")
                val hasCurveLoc = GLES30.glGetUniformLocation(program, "uHasToneCurve")
                if (toneCurve != null && toneCurve.size >= 16) {
                    GLES30.glUniform2fv(curveLoc, 8, toneCurve, 0)
                    GLES30.glUniform1f(hasCurveLoc, 1f)
                } else {
                    val identityCurve = floatArrayOf(
                        0f, 0f, 0.14f, 0.14f, 0.28f, 0.28f, 0.43f, 0.43f,
                        0.57f, 0.57f, 0.71f, 0.71f, 0.86f, 0.86f, 1f, 1f
                    )
                    GLES30.glUniform2fv(curveLoc, 8, identityCurve, 0)
                    GLES30.glUniform1f(hasCurveLoc, 0f)
                }

                GLES30.glEnableVertexAttribArray(0)
                quadBuf.position(0)
                GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, quadBuf)
                GLES30.glEnableVertexAttribArray(1)
                quadBuf.position(2)
                GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, quadBuf)

                val maxTileH = min((maxTex - SEAM_PAD_PX * 2).coerceAtLeast(256), (fullH + TILE_COUNT - 1) / TILE_COUNT)
                val numTiles = (fullH + maxTileH - 1) / maxTileH
                val maxStripBytes = fullW * min(READBACK_STRIP_ROWS, fullH) * 4
                val readBuf = ByteBuffer.allocateDirect(maxStripBytes).order(ByteOrder.nativeOrder())
                val rawBytes = ByteArray(maxStripBytes)
                val rowPixels = IntArray(fullW * min(READBACK_STRIP_ROWS, fullH))
                var allocatedFboH = 0

                for (tileIdx in 0 until numTiles) {
                    currentCoroutineContext().ensureActive()
                    val yStart = tileIdx * maxTileH
                    val yEnd = min(fullH, yStart + maxTileH)
                    val outH = yEnd - yStart
                    if (outH <= 0) continue

                    val padTop = min(SEAM_PAD_PX, yStart)
                    val padBot = min(SEAM_PAD_PX, fullH - yEnd)
                    val srcY = yStart - padTop
                    val tileH = outH + padTop + padBot

                    val tileBmp = Bitmap.createBitmap(source, 0, srcY, fullW, tileH)
                    try {
                        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
                        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTexId)
                        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, tileBmp, 0)
                    } finally {
                        tileBmp.recycle()
                    }

                    if (tileH != allocatedFboH) {
                        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTexId)
                        GLES30.glTexImage2D(
                            GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8,
                            fullW, tileH, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null
                        )
                        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
                        GLES30.glFramebufferTexture2D(
                            GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                            GLES30.GL_TEXTURE_2D, fboTexId, 0
                        )
                        val fboStatus = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
                        check(fboStatus == GLES30.GL_FRAMEBUFFER_COMPLETE) { "Tiled FBO incomplete: $fboStatus" }
                        allocatedFboH = tileH
                    } else {
                        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
                    }

                    // Re-bind srcTexId to GL_TEXTURE0 & lutTexId to GL_TEXTURE1 after any FBO texture resize
                    // (otherwise glBindTexture(fboTexId) clobbers GL_TEXTURE0 and renders black tiles!)
                    GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, srcTexId)
                    GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTexId)
                    GLES30.glViewport(0, 0, fullW, tileH)
                    GLES30.glUniform2f(uTexelSizeLoc, 1f / fullW.toFloat(), 1f / tileH.toFloat())
                    GLES30.glUniform2f(uTileYRangeLoc, srcY.toFloat() / fullH.toFloat(), tileH.toFloat() / fullH.toFloat())
                    GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

                    GLES30.glPixelStorei(GLES30.GL_PACK_ALIGNMENT, 4)
                    var stripY = 0
                    while (stripY < outH) {
                        currentCoroutineContext().ensureActive()
                        val rows = min(READBACK_STRIP_ROWS, outH - stripY)
                        val neededBytes = fullW * rows * 4
                        val pxCount = fullW * rows
                        readBuf.position(0)
                        GLES30.glReadPixels(
                            0, padTop + stripY, fullW, rows,
                            GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, readBuf
                        )
                        readBuf.position(0)
                        readBuf.get(rawBytes, 0, neededBytes)
                        var bi = 0
                        for (i in 0 until pxCount) {
                            val r = rawBytes[bi].toInt() and 0xFF
                            val g = rawBytes[bi + 1].toInt() and 0xFF
                            val b = rawBytes[bi + 2].toInt() and 0xFF
                            rowPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                            bi += 4
                        }
                        dst.setPixels(rowPixels, 0, fullW, 0, yStart + stripY, fullW, rows)
                        stripY += rows
                    }
                }

                return dst
            } catch (t: Throwable) {
                dst.recycle()
                throw t
            } finally {
                if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                    if (fboId != 0) GLES30.glDeleteFramebuffers(1, intArrayOf(fboId), 0)
                    val delTex = intArrayOf(srcTexId, lutTexId, fboTexId).filter { it != 0 }.toIntArray()
                    if (delTex.isNotEmpty()) GLES30.glDeleteTextures(delTex.size, delTex, 0)
                    if (program != 0) GLES30.glDeleteProgram(program)
                    EGL14.eglMakeCurrent(eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                    if (eglSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(eglDisplay, eglSurface)
                    if (eglContext != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(eglDisplay, eglContext)
                    EGL14.eglTerminate(eglDisplay)
                }
            }
        }

        private fun compileProgram(vsSrc: String, fsSrc: String): Int {
            val vs = compileShader(GLES30.GL_VERTEX_SHADER, vsSrc)
            val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fsSrc)
            val prog = GLES30.glCreateProgram()
            GLES30.glAttachShader(prog, vs)
            GLES30.glAttachShader(prog, fs)
            GLES30.glLinkProgram(prog)
            GLES30.glDeleteShader(vs)
            GLES30.glDeleteShader(fs)
            val status = IntArray(1)
            GLES30.glGetProgramiv(prog, GLES30.GL_LINK_STATUS, status, 0)
            if (status[0] == 0) {
                val log = GLES30.glGetProgramInfoLog(prog)
                GLES30.glDeleteProgram(prog)
                error("GLSL link failed: $log")
            }
            return prog
        }

        private fun compileShader(type: Int, src: String): Int {
            val shader = GLES30.glCreateShader(type)
            GLES30.glShaderSource(shader, src)
            GLES30.glCompileShader(shader)
            val status = IntArray(1)
            GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
            if (status[0] == 0) {
                val log = GLES30.glGetShaderInfoLog(shader)
                GLES30.glDeleteShader(shader)
                error("GLSL compile failed: $log")
            }
            return shader
        }

        /**
         * CPU linear-light mirror of the Photographic Styles shader
         * with Skin-Tone Luminance Protection Matrix (emergency fallback).
         */
        suspend fun applyPhotographicStyleToBitmap(
            source: Bitmap,
            warmth: Float,
            tone: Float
        ): Bitmap = withContext(Dispatchers.Default) {
            if (abs(warmth) < 0.02f && abs(tone) < 0.02f) return@withContext source

            val w = source.width
            val h = source.height
            val target = if (source.isMutable && source.config == Bitmap.Config.ARGB_8888) {
                source
            } else {
                source.copy(Bitmap.Config.ARGB_8888, true)
            }
            val workers = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)
            val stripRows = 128
            val pixels = IntArray(w * min(stripRows, h))
            var yBase = 0
            while (yBase < h) {
                currentCoroutineContext().ensureActive()
                val rows = min(stripRows, h - yBase)
                val activeCount = w * rows
                target.getPixels(pixels, 0, w, 0, yBase, w, rows)
                val chunk = (activeCount + workers - 1) / workers

                coroutineScope {
                    (0 until workers).map { worker ->
                        val start = worker * chunk
                        val end = min(activeCount, start + chunk)
                        async(Dispatchers.Default) {
                            for (i in start until end) {
                                val px = pixels[i]
                                val r0 = ((px ushr 16) and 0xFF) / 255f
                                val g0 = ((px ushr 8) and 0xFF) / 255f
                                val b0 = (px and 0xFF) / 255f

                                var r = r0 * r0
                                var g = g0 * g0
                                var b = b0 * b0

                                val skinW = if (r0 > g0 && g0 > b0) {
                                    val w1 = (1f - abs((r0 - g0) - 0.16f) * 3.8f).coerceIn(0f, 1f)
                                    val w2 = (1f - abs((g0 - b0) - 0.12f) * 3.8f).coerceIn(0f, 1f)
                                    w1 * w2
                                } else 0f

                                val toneEff = tone * (1f - 0.55f * skinW)
                                val gammaExp = (1f - toneEff * 0.34f).coerceIn(0.62f, 1.48f)
                                r = r.coerceIn(0f, 1f).pow(gammaExp)
                                g = g.coerceIn(0f, 1f).pow(gammaExp)
                                b = b.coerceIn(0f, 1f).pow(gammaExp)

                                val warmEff = warmth * (1f - 0.42f * skinW)
                                r = (r * (1f + warmEff * 0.18f)).coerceIn(0f, 1f)
                                g = (g * (1f + warmEff * 0.03f)).coerceIn(0f, 1f)
                                b = (b * (1f - warmEff * 0.18f)).coerceIn(0f, 1f)

                                val outR = (kotlin.math.sqrt(r) * 255f + 0.5f).toInt().coerceIn(0, 255)
                                val outG = (kotlin.math.sqrt(g) * 255f + 0.5f).toInt().coerceIn(0, 255)
                                val outB = (kotlin.math.sqrt(b) * 255f + 0.5f).toInt().coerceIn(0, 255)
                                pixels[i] = (0xFF shl 24) or (outR shl 16) or (outG shl 8) or outB
                            }
                        }
                    }.awaitAll()
                }
                target.setPixels(pixels, 0, w, 0, yBase, w, rows)
                yBase += rows
            }
            target
        }
    }
}
