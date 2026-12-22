#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define M51_HAS_NEON 1
#else
#define M51_HAS_NEON 0
#endif

namespace {

constexpr const char* kLogTag = "M51BurstJNI";
constexpr int kTileSize = 16;
constexpr int kTileStep = 8; // 50% overlap
constexpr int kPyramidLevels = 4;
constexpr int kNumWorkers = 6; // Kryo 470 (6 efficiency + 2 performance cores)
constexpr int kMaxFrames = 12;
constexpr int kMaxDim = 10000;
constexpr float kPi = 3.14159265358979323846f;

struct MotionVec {
    float dx = 0.0f;
    float dy = 0.0f;
    float err = 0.0f;
};

struct PyrImage {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> data;
};

inline int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clampFloat(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

void throwIllegalArg(JNIEnv* env, const char* msg) {
    if (env->ExceptionCheck()) return;
    jclass exCls = env->FindClass("java/lang/IllegalArgumentException");
    if (exCls != nullptr) {
        env->ThrowNew(exCls, msg);
        env->DeleteLocalRef(exCls);
    }
}

void throwRuntimeEx(JNIEnv* env, const char* msg) {
    if (env->ExceptionCheck()) return;
    jclass exCls = env->FindClass("java/lang/RuntimeException");
    if (exCls != nullptr) {
        env->ThrowNew(exCls, msg);
        env->DeleteLocalRef(exCls);
    }
}

// 2D raised-cosine (Hann) window for 16x16 50%-overlapping tiles
struct HannWindow16 {
    float w[kTileSize][kTileSize];
    HannWindow16() {
        float w1[kTileSize];
        for (int i = 0; i < kTileSize; ++i) {
            w1[i] = 0.5f * (1.0f - std::cos(2.0f * kPi * (static_cast<float>(i) + 0.5f) / static_cast<float>(kTileSize)));
        }
        for (int y = 0; y < kTileSize; ++y) {
            for (int x = 0; x < kTileSize; ++x) {
                w[y][x] = w1[y] * w1[x];
            }
        }
    }
};

const HannWindow16& getHann16() {
    static const HannWindow16 kWin;
    return kWin;
}

// Fast 256-entry approximate inverse-gamma (sRGB -> linear) LUT for YUV Path B
struct GammaLuts {
    float toLinear[256];
    uint8_t toGamma[4096];
    GammaLuts() {
        for (int i = 0; i < 256; ++i) {
            float x = static_cast<float>(i) / 255.0f;
            toLinear[i] = std::pow(x, 2.2f);
        }
        for (int i = 0; i < 4096; ++i) {
            float lin = static_cast<float>(i) / 4095.0f;
            float g = std::pow(clampFloat(lin, 0.0f, 1.0f), 1.0f / 2.2f);
            toGamma[i] = static_cast<uint8_t>(clampInt(static_cast<int>(g * 255.0f + 0.5f), 0, 255));
        }
    }
};

const GammaLuts& getGammaLuts() {
    static const GammaLuts kLuts;
    return kLuts;
}

inline uint8_t linearToU8(float lin) {
    int idx = clampInt(static_cast<int>(lin * 4095.0f + 0.5f), 0, 4095);
    return getGammaLuts().toGamma[idx];
}

// Downsample 2x using 2x2 box-Gaussian average (NEON accelerated on arm64-v8a)
PyrImage downsample2x(const PyrImage& src) {
    PyrImage dst;
    dst.w = std::max(1, src.w / 2);
    dst.h = std::max(1, src.h / 2);
    dst.data.resize(static_cast<size_t>(dst.w) * static_cast<size_t>(dst.h));

    for (int y = 0; y < dst.h; ++y) {
        const int sy0 = clampInt(y * 2, 0, src.h - 1);
        const int sy1 = clampInt(y * 2 + 1, 0, src.h - 1);
        const uint8_t* r0 = src.data.data() + static_cast<size_t>(sy0) * src.w;
        const uint8_t* r1 = src.data.data() + static_cast<size_t>(sy1) * src.w;
        uint8_t* out = dst.data.data() + static_cast<size_t>(y) * dst.w;

        int x = 0;
#if M51_HAS_NEON
        const int simdLimit = (dst.w >= 16 && (src.w >= dst.w * 2)) ? (dst.w - 15) : 0;
        for (; x < simdLimit; x += 16) {
            uint8x16x2_t p0 = vld2q_u8(r0 + x * 2);
            uint8x16x2_t p1 = vld2q_u8(r1 + x * 2);
            uint8x16_t avg0 = vrhaddq_u8(p0.val[0], p0.val[1]);
            uint8x16_t avg1 = vrhaddq_u8(p1.val[0], p1.val[1]);
            uint8x16_t avg = vrhaddq_u8(avg0, avg1);
            vst1q_u8(out + x, avg);
        }
#endif
        for (; x < dst.w; ++x) {
            const int sx0 = clampInt(x * 2, 0, src.w - 1);
            const int sx1 = clampInt(x * 2 + 1, 0, src.w - 1);
            int sum = static_cast<int>(r0[sx0]) + static_cast<int>(r0[sx1]) +
                      static_cast<int>(r1[sx0]) + static_cast<int>(r1[sx1]);
            out[x] = static_cast<uint8_t>((sum + 2) >> 2);
        }
    }
    return dst;
}

std::vector<PyrImage> buildPyramid(PyrImage&& level0) {
    std::vector<PyrImage> pyr(kPyramidLevels);
    pyr[0] = std::move(level0);
    for (int lv = 1; lv < kPyramidLevels; ++lv) {
        pyr[lv] = downsample2x(pyr[lv - 1]);
    }
    return pyr;
}

// Tenengrad gradient energy sharpness score on center 60% crop
double computeTenengradScore(const PyrImage& img) {
    if (img.w < 8 || img.h < 8) return 0.0;
    const int x0 = img.w / 5;
    const int x1 = img.w - x0;
    const int y0 = img.h / 5;
    const int y1 = img.h - y0;
    const int step = std::max(1, img.w / 640);
    double energy = 0.0;
    int samples = 0;

    for (int y = y0 + 1; y < y1 - 1; y += step) {
        const uint8_t* up = img.data.data() + static_cast<size_t>(y - 1) * img.w;
        const uint8_t* mid = img.data.data() + static_cast<size_t>(y) * img.w;
        const uint8_t* dn = img.data.data() + static_cast<size_t>(y + 1) * img.w;
        for (int x = x0 + 1; x < x1 - 1; x += step) {
            int gx = -static_cast<int>(up[x - 1]) + static_cast<int>(up[x + 1])
                     - 2 * static_cast<int>(mid[x - 1]) + 2 * static_cast<int>(mid[x + 1])
                     - static_cast<int>(dn[x - 1]) + static_cast<int>(dn[x + 1]);
            int gy = -static_cast<int>(up[x - 1]) - 2 * static_cast<int>(up[x]) - static_cast<int>(up[x + 1])
                     + static_cast<int>(dn[x - 1]) + 2 * static_cast<int>(dn[x]) + static_cast<int>(dn[x + 1]);
            energy += static_cast<double>(gx) * gx + static_cast<double>(gy) * gy;
            ++samples;
        }
    }
    return samples > 0 ? energy / static_cast<double>(samples) : 0.0;
}

// Fast 16x16 L1 SAD with NEON interior path + safe boundary-clamped edge path
inline uint32_t tileSad16(
    const PyrImage& ref,
    const PyrImage& alt,
    int rx, int ry,
    int ax, int ay
) {
    if (rx >= 0 && ry >= 0 && rx + kTileSize <= ref.w && ry + kTileSize <= ref.h &&
        ax >= 0 && ay >= 0 && ax + kTileSize <= alt.w && ay + kTileSize <= alt.h) {
        uint32_t sad = 0;
#if M51_HAS_NEON
        uint32x4_t acc = vdupq_n_u32(0);
        for (int j = 0; j < kTileSize; ++j) {
            const uint8_t* rp = ref.data.data() + static_cast<size_t>(ry + j) * ref.w + rx;
            const uint8_t* ap = alt.data.data() + static_cast<size_t>(ay + j) * alt.w + ax;
            uint8x16_t rv = vld1q_u8(rp);
            uint8x16_t av = vld1q_u8(ap);
            uint8x16_t diff = vabdq_u8(rv, av);
            uint16x8_t sum16 = vpaddlq_u8(diff);
            acc = vpadalq_u16(acc, sum16);
        }
        sad = vaddvq_u32(acc);
#else
        for (int j = 0; j < kTileSize; ++j) {
            const uint8_t* rp = ref.data.data() + static_cast<size_t>(ry + j) * ref.w + rx;
            const uint8_t* ap = alt.data.data() + static_cast<size_t>(ay + j) * alt.w + ax;
            for (int i = 0; i < kTileSize; ++i) {
                int d = static_cast<int>(rp[i]) - static_cast<int>(ap[i]);
                sad += static_cast<uint32_t>(d < 0 ? -d : d);
            }
        }
#endif
        return sad;
    }

    // Clamped border path for non-multiples of 16 (e.g., 3468, 3000, 2448)
    uint32_t sad = 0;
    for (int j = 0; j < kTileSize; ++j) {
        const int rRow = clampInt(ry + j, 0, ref.h - 1);
        const int aRow = clampInt(ay + j, 0, alt.h - 1);
        const uint8_t* rp = ref.data.data() + static_cast<size_t>(rRow) * ref.w;
        const uint8_t* ap = alt.data.data() + static_cast<size_t>(aRow) * alt.w;
        for (int i = 0; i < kTileSize; ++i) {
            int d = static_cast<int>(rp[clampInt(rx + i, 0, ref.w - 1)]) -
                    static_cast<int>(ap[clampInt(ax + i, 0, alt.w - 1)]);
            sad += static_cast<uint32_t>(d < 0 ? -d : d);
        }
    }
    return sad;
}

inline float tileL2Err16(
    const PyrImage& ref,
    const PyrImage& alt,
    int rx, int ry,
    int ax, int ay
) {
    uint64_t ssd = 0;
    if (rx >= 0 && ry >= 0 && rx + kTileSize <= ref.w && ry + kTileSize <= ref.h &&
        ax >= 0 && ay >= 0 && ax + kTileSize <= alt.w && ay + kTileSize <= alt.h) {
        for (int j = 0; j < kTileSize; ++j) {
            const uint8_t* rp = ref.data.data() + static_cast<size_t>(ry + j) * ref.w + rx;
            const uint8_t* ap = alt.data.data() + static_cast<size_t>(ay + j) * alt.w + ax;
            for (int i = 0; i < kTileSize; ++i) {
                int d = static_cast<int>(rp[i]) - static_cast<int>(ap[i]);
                ssd += static_cast<uint64_t>(d * d);
            }
        }
    } else {
        for (int j = 0; j < kTileSize; ++j) {
            const int rRow = clampInt(ry + j, 0, ref.h - 1);
            const int aRow = clampInt(ay + j, 0, alt.h - 1);
            const uint8_t* rp = ref.data.data() + static_cast<size_t>(rRow) * ref.w;
            const uint8_t* ap = alt.data.data() + static_cast<size_t>(aRow) * alt.w;
            for (int i = 0; i < kTileSize; ++i) {
                int d = static_cast<int>(rp[clampInt(rx + i, 0, ref.w - 1)]) -
                        static_cast<int>(ap[clampInt(ax + i, 0, alt.w - 1)]);
                ssd += static_cast<uint64_t>(d * d);
            }
        }
    }
    return static_cast<float>(ssd) / static_cast<float>(kTileSize * kTileSize);
}

// 4-level hierarchical tile alignment (L1 SAD coarse + parabolic sub-pixel L2 refinement)
MotionVec alignTileHierarchical(
    const std::vector<PyrImage>& refPyr,
    const std::vector<PyrImage>& altPyr,
    int tx, int ty
) {
    int dx = 0;
    int dy = 0;
    for (int lv = kPyramidLevels - 1; lv >= 0; --lv) {
        const PyrImage& rImg = refPyr[lv];
        const PyrImage& aImg = altPyr[lv];
        const int rx = tx >> lv;
        const int ry = ty >> lv;
        const int radius = (lv == kPyramidLevels - 1) ? 4 : 2;

        uint32_t bestSad = std::numeric_limits<uint32_t>::max();
        int bestDx = dx;
        int bestDy = dy;
        for (int oy = -radius; oy <= radius; ++oy) {
            for (int ox = -radius; ox <= radius; ++ox) {
                const int cdx = dx + ox;
                const int cdy = dy + oy;
                uint32_t sad = tileSad16(rImg, aImg, rx, ry, rx + cdx, ry + cdy);
                if (sad < bestSad) {
                    bestSad = sad;
                    bestDx = cdx;
                    bestDy = cdy;
                }
            }
        }
        dx = bestDx;
        dy = bestDy;
        if (lv > 0) {
            dx *= 2;
            dy *= 2;
        }
    }

    // Sub-pixel L2 quadratic fit around (dx, dy) on Level 0
    const PyrImage& r0 = refPyr[0];
    const PyrImage& a0 = altPyr[0];
    const float c0 = tileL2Err16(r0, a0, tx, ty, tx + dx, ty + dy);
    const float cL = tileL2Err16(r0, a0, tx, ty, tx + dx - 1, ty + dy);
    const float cR = tileL2Err16(r0, a0, tx, ty, tx + dx + 1, ty + dy);
    const float cU = tileL2Err16(r0, a0, tx, ty, tx + dx, ty + dy - 1);
    const float cD = tileL2Err16(r0, a0, tx, ty, tx + dx, ty + dy + 1);

    float subX = 0.0f;
    float denomX = (cL + cR - 2.0f * c0);
    if (denomX > 1e-3f) {
        subX = clampFloat(0.5f * (cL - cR) / denomX, -0.5f, 0.5f);
    }
    float subY = 0.0f;
    float denomY = (cU + cD - 2.0f * c0);
    if (denomY > 1e-3f) {
        subY = clampFloat(0.5f * (cU - cD) / denomY, -0.5f, 0.5f);
    }

    return MotionVec{static_cast<float>(dx) + subX, static_cast<float>(dy) + subY, c0};
}

// Compute flat-patch noise variance proxy (median of lowest-variance 16x16 blocks) for SNR gain logging
float estimateFlatPatchNoiseVarU8(const uint8_t* data, int w, int h, int rowStride) {
    if (w < 64 || h < 64) return 1.0f;
    std::vector<float> patchVars;
    patchVars.reserve(128);
    const int stepX = std::max(32, w / 16);
    const int stepY = std::max(32, h / 12);
    for (int y = 16; y + 16 < h; y += stepY) {
        for (int x = 16; x + 16 < w; x += stepX) {
            double sum = 0.0;
            double sumSq = 0.0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t* row = data + static_cast<size_t>(y + j) * rowStride + x;
                for (int i = 0; i < 16; ++i) {
                    double v = static_cast<double>(row[i]);
                    sum += v;
                    sumSq += v * v;
                }
            }
            double mean = sum / 256.0;
            double var = std::max(0.0, (sumSq / 256.0) - mean * mean);
            patchVars.push_back(static_cast<float>(var));
        }
    }
    if (patchVars.empty()) return 1.0f;
    std::sort(patchVars.begin(), patchVars.end());
    size_t p15 = std::min(patchVars.size() - 1, patchVars.size() / 6);
    return std::max(0.05f, patchVars[p15]);
}

float estimateFlatPatchNoiseVarU16(const uint16_t* data, int w, int h, int stridePixels) {
    if (w < 64 || h < 64) return 1.0f;
    std::vector<float> patchVars;
    patchVars.reserve(128);
    const int stepX = std::max(32, (w / 16) & ~1);
    const int stepY = std::max(32, (h / 12) & ~1);
    for (int y = 16; y + 16 < h; y += stepY) {
        for (int x = 16; x + 16 < w; x += stepX) {
            double sum = 0.0;
            double sumSq = 0.0;
            int cnt = 0;
            for (int j = 0; j < 16; j += 2) {
                const uint16_t* row = data + static_cast<size_t>(y + j) * stridePixels + x;
                for (int i = 0; i < 16; i += 2) {
                    double v = static_cast<double>(row[i]);
                    sum += v;
                    sumSq += v * v;
                    ++cnt;
                }
            }
            double mean = sum / static_cast<double>(cnt);
            double var = std::max(0.0, (sumSq / static_cast<double>(cnt)) - mean * mean);
            patchVars.push_back(static_cast<float>(var));
        }
    }
    if (patchVars.empty()) return 1.0f;
    std::sort(patchVars.begin(), patchVars.end());
    size_t p15 = std::min(patchVars.size() - 1, patchVars.size() / 6);
    return std::max(0.05f, patchVars[p15]);
}

template <typename Fn>
void parallelForRows(int totalItems, Fn&& fn) {
    const int threads = std::min(kNumWorkers, std::max(1, totalItems));
    if (threads <= 1) {
        fn(0, totalItems);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    const int chunk = (totalItems + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        const int start = t * chunk;
        const int end = std::min(totalItems, start + chunk);
        if (start >= end) break;
        pool.emplace_back([start, end, &fn]() { fn(start, end); });
    }
    for (auto& th : pool) {
        if (th.joinable()) th.join();
    }
}

inline float sampleBilinearU8(const uint8_t* plane, int w, int h, int rowStride, float fx, float fy) {
    const float cx = clampFloat(fx, 0.0f, static_cast<float>(w - 1));
    const float cy = clampFloat(fy, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = std::min(w - 1, x0 + 1);
    const int y1 = std::min(h - 1, y0 + 1);
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);

    const uint8_t* r0 = plane + static_cast<size_t>(y0) * rowStride;
    const uint8_t* r1 = plane + static_cast<size_t>(y1) * rowStride;
    const float top = static_cast<float>(r0[x0]) * (1.0f - tx) + static_cast<float>(r0[x1]) * tx;
    const float bot = static_cast<float>(r1[x0]) * (1.0f - tx) + static_cast<float>(r1[x1]) * tx;
    return top * (1.0f - ty) + bot * ty;
}

inline float sampleBilinearUV(
    const uint8_t* plane,
    int uvW, int uvH,
    int rowStride, int pixelStride,
    float fx, float fy
) {
    const float cx = clampFloat(fx, 0.0f, static_cast<float>(uvW - 1));
    const float cy = clampFloat(fy, 0.0f, static_cast<float>(uvH - 1));
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = std::min(uvW - 1, x0 + 1);
    const int y1 = std::min(uvH - 1, y0 + 1);
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);

    const uint8_t* r0 = plane + static_cast<size_t>(y0) * rowStride;
    const uint8_t* r1 = plane + static_cast<size_t>(y1) * rowStride;
    const float p00 = static_cast<float>(r0[static_cast<size_t>(x0) * pixelStride]);
    const float p10 = static_cast<float>(r0[static_cast<size_t>(x1) * pixelStride]);
    const float p01 = static_cast<float>(r1[static_cast<size_t>(x0) * pixelStride]);
    const float p11 = static_cast<float>(r1[static_cast<size_t>(x1) * pixelStride]);
    const float top = p00 * (1.0f - tx) + p10 * tx;
    const float bot = p01 * (1.0f - tx) + p11 * tx;
    return top * (1.0f - ty) + bot * ty;
}

} // namespace

// ============================================================================
// PATH A: 10-bit RAW_SENSOR (RGGB on ID 0/1, GRBG on ID 2) Align + Robust Merge
// ============================================================================
extern "C"
JNIEXPORT jboolean JNICALL
Java_com_m51_crystalcam_camera_NativeBurstEngine_mergeRawBurstNative(
    JNIEnv* env,
    jclass /*clazz*/,
    jobjectArray rawBuffers,
    jint width,
    jint height,
    jint rowStrideBytes,
    jint cfaPattern,
    jint whiteLevel,
    jintArray blackLevelArr,
    jfloat noiseS,
    jfloat noiseO,
    jobject outRawBuffer,
    jfloatArray outMetrics
) {
    try {
        if (rawBuffers == nullptr || outRawBuffer == nullptr || outMetrics == nullptr) {
            throwIllegalArg(env, "Null buffer or metrics array");
            return JNI_FALSE;
        }
        const jsize numFrames = env->GetArrayLength(rawBuffers);
        if (numFrames < 2 || numFrames > kMaxFrames) {
            throwIllegalArg(env, "RAW burst frame count out of range [2..12]");
            return JNI_FALSE;
        }
        if (width < 64 || height < 64 || width > kMaxDim || height > kMaxDim ||
            (width & 1) != 0 || (height & 1) != 0) {
            throwIllegalArg(env, "RAW dimensions must be even and within [64..10000]");
            return JNI_FALSE;
        }
        const int minRowBytes = width * 2;
        if (rowStrideBytes < minRowBytes) {
            throwIllegalArg(env, "RAW rowStrideBytes smaller than width*2");
            return JNI_FALSE;
        }
        const size_t minBufBytes = static_cast<size_t>(height - 1) * static_cast<size_t>(rowStrideBytes) +
                                   static_cast<size_t>(minRowBytes);

        // Extract black levels safely via GetIntArrayRegion (no pinning)
        jint blackLevels[4] = {64, 64, 64, 64};
        if (blackLevelArr != nullptr && env->GetArrayLength(blackLevelArr) >= 4) {
            env->GetIntArrayRegion(blackLevelArr, 0, 4, blackLevels);
            if (env->ExceptionCheck()) return JNI_FALSE;
        }
        const float wLevel = static_cast<float>(std::max(255, static_cast<int>(whiteLevel)));
        const float invRange[4] = {
            1.0f / std::max(1.0f, wLevel - static_cast<float>(blackLevels[0])),
            1.0f / std::max(1.0f, wLevel - static_cast<float>(blackLevels[1])),
            1.0f / std::max(1.0f, wLevel - static_cast<float>(blackLevels[2])),
            1.0f / std::max(1.0f, wLevel - static_cast<float>(blackLevels[3]))
        };

        // Validate output DirectByteBuffer
        void* outPtrRaw = env->GetDirectBufferAddress(outRawBuffer);
        jlong outCap = env->GetDirectBufferCapacity(outRawBuffer);
        if (outPtrRaw == nullptr || outCap < static_cast<jlong>(minBufBytes)) {
            throwIllegalArg(env, "Output RAW DirectByteBuffer invalid or too small");
            return JNI_FALSE;
        }

        // Validate all input DirectByteBuffers (no JNIEnv* shared to worker threads)
        std::vector<const uint8_t*> framePtrs(static_cast<size_t>(numFrames), nullptr);
        for (jsize i = 0; i < numFrames; ++i) {
            jobject bufObj = env->GetObjectArrayElement(rawBuffers, i);
            if (env->ExceptionCheck() || bufObj == nullptr) {
                if (bufObj != nullptr) env->DeleteLocalRef(bufObj);
                throwIllegalArg(env, "Null RAW input frame buffer");
                return JNI_FALSE;
            }
            void* ptr = env->GetDirectBufferAddress(bufObj);
            jlong cap = env->GetDirectBufferCapacity(bufObj);
            env->DeleteLocalRef(bufObj);
            if (ptr == nullptr || cap < static_cast<jlong>(minBufBytes)) {
                throwIllegalArg(env, "Input RAW DirectByteBuffer invalid or undersized");
                return JNI_FALSE;
            }
            framePtrs[static_cast<size_t>(i)] = static_cast<const uint8_t*>(ptr);
        }

        const auto tStart = std::chrono::steady_clock::now();

        // Build half-res Bayer 2x2 luma proxy for each frame (works identically for RGGB cfa=0 and GRBG cfa=1)
        const int halfW = width / 2;
        const int halfH = height / 2;
        const int stridePixels = rowStrideBytes / 2;
        const float blkAvg = 0.25f * static_cast<float>(blackLevels[0] + blackLevels[1] + blackLevels[2] + blackLevels[3]);
        const float proxyScale = 255.0f / std::max(1.0f, wLevel - blkAvg);

        std::vector<std::vector<PyrImage>> pyramids(static_cast<size_t>(numFrames));
        for (jsize f = 0; f < numFrames; ++f) {
            PyrImage proxy;
            proxy.w = halfW;
            proxy.h = halfH;
            proxy.data.resize(static_cast<size_t>(halfW) * static_cast<size_t>(halfH));
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(framePtrs[static_cast<size_t>(f)]);

            parallelForRows(halfH, [&](int y0, int y1) {
                for (int hy = y0; hy < y1; ++hy) {
                    const uint16_t* r0 = src16 + static_cast<size_t>(hy * 2) * stridePixels;
                    const uint16_t* r1 = src16 + static_cast<size_t>(hy * 2 + 1) * stridePixels;
                    uint8_t* dst = proxy.data.data() + static_cast<size_t>(hy) * halfW;
                    for (int hx = 0; hx < halfW; ++hx) {
                        const int x2 = hx * 2;
                        // Green-weighted average across 2x2 Bayer quad (invariant to RGGB vs GRBG ordering)
                        float p00 = static_cast<float>(r0[x2]);
                        float p01 = static_cast<float>(r0[x2 + 1]);
                        float p10 = static_cast<float>(r1[x2]);
                        float p11 = static_cast<float>(r1[x2 + 1]);
                        float avg = (cfaPattern == 1)
                            ? (0.35f * p00 + 0.15f * p01 + 0.15f * p10 + 0.35f * p11) // GRBG: G at (0,0),(1,1)
                            : (0.15f * p00 + 0.35f * p01 + 0.35f * p10 + 0.15f * p11); // RGGB: G at (0,1),(1,0)
                        float norm = clampFloat((avg - blkAvg) * proxyScale, 0.0f, 255.0f);
                        dst[hx] = static_cast<uint8_t>(std::sqrt(norm / 255.0f) * 255.0f + 0.5f);
                    }
                }
            });
            pyramids[static_cast<size_t>(f)] = buildPyramid(std::move(proxy));
        }

        // Reference frame = highest Tenengrad sharpness among first 3 frames
        const int refCandidates = std::min(3, static_cast<int>(numFrames));
        int refIdx = 0;
        double bestSharp = -1.0;
        for (int i = 0; i < refCandidates; ++i) {
            double s = computeTenengradScore(pyramids[static_cast<size_t>(i)][0]);
            if (s > bestSharp) {
                bestSharp = s;
                refIdx = i;
            }
        }

        const uint16_t* refRaw = reinterpret_cast<const uint16_t*>(framePtrs[static_cast<size_t>(refIdx)]);
        const float preNoiseVar = estimateFlatPatchNoiseVarU16(refRaw, width, height, stridePixels);

        // Tile grid in half-res Bayer coordinates (16x16 tiles, 8px step -> exact 2x Bayer phase alignment)
        const int tilesX = std::max(1, (halfW - kTileSize + kTileStep - 1) / kTileStep + 1);
        const int tilesY = std::max(1, (halfH - kTileSize + kTileStep - 1) / kTileStep + 1);
        const int totalTiles = tilesX * tilesY;

        std::vector<std::vector<MotionVec>> flows(static_cast<size_t>(numFrames));
        for (jsize f = 0; f < numFrames; ++f) {
            if (f == refIdx) continue;
            flows[static_cast<size_t>(f)].resize(static_cast<size_t>(totalTiles));
            parallelForRows(tilesY, [&](int ty0, int ty1) {
                for (int tyIdx = ty0; tyIdx < ty1; ++tyIdx) {
                    const int ty = std::min(tyIdx * kTileStep, std::max(0, halfH - kTileSize));
                    for (int txIdx = 0; txIdx < tilesX; ++txIdx) {
                        const int tx = std::min(txIdx * kTileStep, std::max(0, halfW - kTileSize));
                        flows[static_cast<size_t>(f)][static_cast<size_t>(tyIdx) * tilesX + txIdx] =
                            alignTileHierarchical(pyramids[static_cast<size_t>(refIdx)], pyramids[static_cast<size_t>(f)], tx, ty);
                    }
                }
            });
        }

        // Accumulate merged 2x2 Bayer pixels with 2D Hann window & Wiener/shrinkage robustness
        const size_t fullPixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        std::vector<float> accumVal(fullPixels, 0.0f);
        std::vector<float> accumWin(fullPixels, 0.0f);
        const HannWindow16& hann = getHann16();
        const float safeS = std::max(1e-6f, static_cast<float>(noiseS));
        const float safeO = std::max(1e-7f, static_cast<float>(noiseO));

        // Process in 2 non-overlapping tile-row passes (even tyIdx, odd tyIdx) so parallel workers never race
        for (int parity = 0; parity < 2; ++parity) {
            const int numPassRows = (tilesY - parity + 1) / 2;
            parallelForRows(numPassRows, [&](int pStart, int pEnd) {
                for (int p = pStart; p < pEnd; ++p) {
                    const int tyIdx = p * 2 + parity;
                    if (tyIdx >= tilesY) continue;
                    const int ty = std::min(tyIdx * kTileStep, std::max(0, halfH - kTileSize));

                    for (int txIdx = 0; txIdx < tilesX; ++txIdx) {
                        const int tx = std::min(txIdx * kTileStep, std::max(0, halfW - kTileSize));

                        // Compute reference tile mean linear intensity for noise model sigma2 = S*mean + O
                        float refMeanLin = 0.0f;
                        int refCount = 0;
                        for (int j = 0; j < kTileSize; j += 2) {
                            const int hy = clampInt(ty + j, 0, halfH - 1);
                            const uint16_t* r0 = refRaw + static_cast<size_t>(hy * 2) * stridePixels;
                            for (int i = 0; i < kTileSize; i += 2) {
                                const int hx = clampInt(tx + i, 0, halfW - 1);
                                float lin = (static_cast<float>(r0[hx * 2]) - static_cast<float>(blackLevels[0])) * invRange[0];
                                refMeanLin += clampFloat(lin, 0.0f, 1.0f);
                                ++refCount;
                            }
                        }
                        refMeanLin /= static_cast<float>(std::max(1, refCount));
                        const float sigma2 = std::max(1e-6f, safeS * refMeanLin + safeO);

                        // Compute per-frame robust Wiener weight for this tile
                        float frameWeights[kMaxFrames];
                        int shiftX[kMaxFrames];
                        int shiftY[kMaxFrames];
                        for (jsize f = 0; f < numFrames; ++f) {
                            if (f == refIdx) {
                                frameWeights[f] = 1.0f;
                                shiftX[f] = 0;
                                shiftY[f] = 0;
                                continue;
                            }
                            const MotionVec& mv = flows[static_cast<size_t>(f)][static_cast<size_t>(tyIdx) * tilesX + txIdx];
                            const int sdx = static_cast<int>(std::lround(mv.dx));
                            const int sdy = static_cast<int>(std::lround(mv.dy));
                            shiftX[f] = sdx;
                            shiftY[f] = sdy;

                            const uint16_t* altRaw = reinterpret_cast<const uint16_t*>(framePtrs[static_cast<size_t>(f)]);
                            float sumD2 = 0.0f;
                            int cnt = 0;
                            for (int j = 0; j < kTileSize; j += 2) {
                                const int ry = clampInt(ty + j, 0, halfH - 1);
                                const int ay = clampInt(ty + j + sdy, 0, halfH - 1);
                                const uint16_t* rr0 = refRaw + static_cast<size_t>(ry * 2) * stridePixels;
                                const uint16_t* ar0 = altRaw + static_cast<size_t>(ay * 2) * stridePixels;
                                for (int i = 0; i < kTileSize; i += 2) {
                                    const int rx = clampInt(tx + i, 0, halfW - 1);
                                    const int ax = clampInt(tx + i + sdx, 0, halfW - 1);
                                    float rv = (static_cast<float>(rr0[rx * 2]) - static_cast<float>(blackLevels[0])) * invRange[0];
                                    float av = (static_cast<float>(ar0[ax * 2]) - static_cast<float>(blackLevels[0])) * invRange[0];
                                    float diff = rv - av;
                                    sumD2 += diff * diff;
                                    ++cnt;
                                }
                            }
                            const float d2 = sumD2 / static_cast<float>(std::max(1, cnt));
                            // Motion-robust Wiener/shrinkage weight + hard fallback to reference tile on ghosting
                            if (d2 > 8.0f * sigma2) {
                                frameWeights[f] = 0.0f;
                            } else {
                                const float excess = std::max(0.0f, d2 - 2.0f * sigma2);
                                frameWeights[f] = 1.0f / (1.0f + excess / (1.5f * sigma2));
                            }
                        }

                        // Blend all 4 Bayer sub-pixels per 2x2 quad preserving RGGB/GRBG CFA phase
                        for (int j = 0; j < kTileSize; ++j) {
                            const int hy = ty + j;
                            if (hy >= halfH) continue;
                            for (int i = 0; i < kTileSize; ++i) {
                                const int hx = tx + i;
                                if (hx >= halfW) continue;
                                const float win = hann.w[j][i];

                                float accQuad[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                float wSum = 0.0f;
                                for (jsize f = 0; f < numFrames; ++f) {
                                    const float fw = frameWeights[f];
                                    if (fw <= 1e-4f) continue;
                                    const int ahy = clampInt(hy + shiftY[f], 0, halfH - 1);
                                    const int ahx = clampInt(hx + shiftX[f], 0, halfW - 1);
                                    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(framePtrs[static_cast<size_t>(f)]);
                                    const uint16_t* sr0 = src16 + static_cast<size_t>(ahy * 2) * stridePixels + ahx * 2;
                                    const uint16_t* sr1 = src16 + static_cast<size_t>(ahy * 2 + 1) * stridePixels + ahx * 2;
                                    accQuad[0] += fw * static_cast<float>(sr0[0]);
                                    accQuad[1] += fw * static_cast<float>(sr0[1]);
                                    accQuad[2] += fw * static_cast<float>(sr1[0]);
                                    accQuad[3] += fw * static_cast<float>(sr1[1]);
                                    wSum += fw;
                                }
                                const float invW = 1.0f / std::max(1e-5f, wSum);
                                const size_t idx00 = static_cast<size_t>(hy * 2) * width + hx * 2;
                                const size_t idx01 = idx00 + 1;
                                const size_t idx10 = static_cast<size_t>(hy * 2 + 1) * width + hx * 2;
                                const size_t idx11 = idx10 + 1;

                                accumVal[idx00] += win * (accQuad[0] * invW);
                                accumWin[idx00] += win;
                                accumVal[idx01] += win * (accQuad[1] * invW);
                                accumWin[idx01] += win;
                                accumVal[idx10] += win * (accQuad[2] * invW);
                                accumWin[idx10] += win;
                                accumVal[idx11] += win * (accQuad[3] * invW);
                                accumWin[idx11] += win;
                            }
                        }
                    }
                }
            });
        }

        // Write normalized merged 10-bit RAW back to outRawBuffer
        uint16_t* out16 = reinterpret_cast<uint16_t*>(outPtrRaw);
        const int maxVal = std::max(255, static_cast<int>(whiteLevel));
        parallelForRows(height, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const uint16_t* refRow = refRaw + static_cast<size_t>(y) * stridePixels;
                uint16_t* dstRow = out16 + static_cast<size_t>(y) * stridePixels;
                const size_t base = static_cast<size_t>(y) * width;
                for (int x = 0; x < width; ++x) {
                    const float w = accumWin[base + x];
                    if (w > 1e-5f) {
                        int v = static_cast<int>(accumVal[base + x] / w + 0.5f);
                        dstRow[x] = static_cast<uint16_t>(clampInt(v, 0, maxVal));
                    } else {
                        dstRow[x] = refRow[x];
                    }
                }
            }
        });

        const float postNoiseVar = estimateFlatPatchNoiseVarU16(out16, width, height, stridePixels);
        const float snrGainDb = 10.0f * std::log10(std::max(1e-3f, preNoiseVar / std::max(1e-3f, postNoiseVar)));
        const auto tEnd = std::chrono::steady_clock::now();
        const float elapsedMs = std::chrono::duration<float, std::milli>(tEnd - tStart).count();

        jfloat metrics[3] = {static_cast<jfloat>(refIdx), elapsedMs, snrGainDb};
        if (env->GetArrayLength(outMetrics) >= 3) {
            env->SetFloatArrayRegion(outMetrics, 0, 3, metrics);
        }
        __android_log_print(
            ANDROID_LOG_INFO, kLogTag,
            "RAW merge OK (%dx%d, %dF, ref=%d, cfa=%d): %.1fms, SNR gain=+%.2fdB",
            width, height, numFrames, refIdx, cfaPattern, elapsedMs, snrGainDb
        );
        return JNI_TRUE;
    } catch (const std::exception& e) {
        throwRuntimeEx(env, e.what());
        return JNI_FALSE;
    } catch (...) {
        throwRuntimeEx(env, "Unknown native exception in mergeRawBurstNative");
        return JNI_FALSE;
    }
}

// ============================================================================
// PATH B: YUV_420_888 Shared Align + Robust Merge (Y first, then U/V half-res)
// ============================================================================
extern "C"
JNIEXPORT jboolean JNICALL
Java_com_m51_crystalcam_camera_NativeBurstEngine_mergeYuvBurstNative(
    JNIEnv* env,
    jclass /*clazz*/,
    jobjectArray yBuffers,
    jobjectArray uBuffers,
    jobjectArray vBuffers,
    jint width,
    jint height,
    jint yRowStride,
    jint uvRowStride,
    jint uvPixelStride,
    jint iso,
    jfloat noiseS,
    jfloat noiseO,
    jobject outYBuffer,
    jobject outUBuffer,
    jobject outVBuffer,
    jfloatArray outMetrics
) {
    try {
        if (yBuffers == nullptr || uBuffers == nullptr || vBuffers == nullptr ||
            outYBuffer == nullptr || outUBuffer == nullptr || outVBuffer == nullptr ||
            outMetrics == nullptr) {
            throwIllegalArg(env, "Null YUV buffer or metrics array");
            return JNI_FALSE;
        }
        const jsize numFrames = env->GetArrayLength(yBuffers);
        if (numFrames < 2 || numFrames > kMaxFrames ||
            env->GetArrayLength(uBuffers) != numFrames ||
            env->GetArrayLength(vBuffers) != numFrames) {
            throwIllegalArg(env, "YUV burst frame count mismatch or out of range [2..12]");
            return JNI_FALSE;
        }
        if (width < 64 || height < 64 || width > kMaxDim || height > kMaxDim) {
            throwIllegalArg(env, "YUV dimensions out of range [64..10000]");
            return JNI_FALSE;
        }
        const int uvW = (width + 1) / 2;
        const int uvH = (height + 1) / 2;
        if (yRowStride < width || uvRowStride < 1 || uvPixelStride < 1 || uvPixelStride > 4) {
            throwIllegalArg(env, "Invalid YUV stride parameters");
            return JNI_FALSE;
        }

        const size_t minYBytes = static_cast<size_t>(height - 1) * static_cast<size_t>(yRowStride) + static_cast<size_t>(width);
        const size_t minUvBytes = static_cast<size_t>(uvH - 1) * static_cast<size_t>(uvRowStride) +
                                  static_cast<size_t>(uvW - 1) * static_cast<size_t>(uvPixelStride) + 1;
        const size_t outYReq = static_cast<size_t>(width) * static_cast<size_t>(height);
        const size_t outUvReq = static_cast<size_t>(uvW) * static_cast<size_t>(uvH);

        uint8_t* outY = static_cast<uint8_t*>(env->GetDirectBufferAddress(outYBuffer));
        uint8_t* outU = static_cast<uint8_t*>(env->GetDirectBufferAddress(outUBuffer));
        uint8_t* outV = static_cast<uint8_t*>(env->GetDirectBufferAddress(outVBuffer));
        if (outY == nullptr || outU == nullptr || outV == nullptr ||
            env->GetDirectBufferCapacity(outYBuffer) < static_cast<jlong>(outYReq) ||
            env->GetDirectBufferCapacity(outUBuffer) < static_cast<jlong>(outUvReq) ||
            env->GetDirectBufferCapacity(outVBuffer) < static_cast<jlong>(outUvReq)) {
            throwIllegalArg(env, "Output YUV DirectByteBuffers invalid or undersized");
            return JNI_FALSE;
        }

        std::vector<const uint8_t*> yPtrs(static_cast<size_t>(numFrames), nullptr);
        std::vector<const uint8_t*> uPtrs(static_cast<size_t>(numFrames), nullptr);
        std::vector<const uint8_t*> vPtrs(static_cast<size_t>(numFrames), nullptr);

        for (jsize i = 0; i < numFrames; ++i) {
            jobject yb = env->GetObjectArrayElement(yBuffers, i);
            jobject ub = env->GetObjectArrayElement(uBuffers, i);
            jobject vb = env->GetObjectArrayElement(vBuffers, i);
            if (env->ExceptionCheck() || yb == nullptr || ub == nullptr || vb == nullptr) {
                if (yb != nullptr) env->DeleteLocalRef(yb);
                if (ub != nullptr) env->DeleteLocalRef(ub);
                if (vb != nullptr) env->DeleteLocalRef(vb);
                throwIllegalArg(env, "Null YUV input plane buffer");
                return JNI_FALSE;
            }
            const void* yp = env->GetDirectBufferAddress(yb);
            const jlong yCap = env->GetDirectBufferCapacity(yb);
            const void* up = env->GetDirectBufferAddress(ub);
            const jlong uCap = env->GetDirectBufferCapacity(ub);
            const void* vp = env->GetDirectBufferAddress(vb);
            const jlong vCap = env->GetDirectBufferCapacity(vb);
            env->DeleteLocalRef(yb);
            env->DeleteLocalRef(ub);
            env->DeleteLocalRef(vb);

            if (yp == nullptr || up == nullptr || vp == nullptr ||
                yCap < static_cast<jlong>(minYBytes) ||
                uCap < static_cast<jlong>(minUvBytes) ||
                vCap < static_cast<jlong>(minUvBytes)) {
                throwIllegalArg(env, "Input YUV DirectByteBuffer invalid or undersized");
                return JNI_FALSE;
            }
            yPtrs[static_cast<size_t>(i)] = static_cast<const uint8_t*>(yp);
            uPtrs[static_cast<size_t>(i)] = static_cast<const uint8_t*>(up);
            vPtrs[static_cast<size_t>(i)] = static_cast<const uint8_t*>(vp);
        }

        const auto tStart = std::chrono::steady_clock::now();

        // Copy contiguous Y planes into Level-0 pyramids
        std::vector<std::vector<PyrImage>> pyramids(static_cast<size_t>(numFrames));
        for (jsize f = 0; f < numFrames; ++f) {
            PyrImage l0;
            l0.w = width;
            l0.h = height;
            l0.data.resize(outYReq);
            const uint8_t* srcY = yPtrs[static_cast<size_t>(f)];
            parallelForRows(height, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    std::memcpy(
                        l0.data.data() + static_cast<size_t>(y) * width,
                        srcY + static_cast<size_t>(y) * yRowStride,
                        static_cast<size_t>(width)
                    );
                }
            });
            pyramids[static_cast<size_t>(f)] = buildPyramid(std::move(l0));
        }

        // Reference frame = highest Tenengrad sharpness among first 3 frames
        const int refCandidates = std::min(3, static_cast<int>(numFrames));
        int refIdx = 0;
        double bestSharp = -1.0;
        for (int i = 0; i < refCandidates; ++i) {
            double s = computeTenengradScore(pyramids[static_cast<size_t>(i)][0]);
            if (s > bestSharp) {
                bestSharp = s;
                refIdx = i;
            }
        }

        const float preNoiseVar = estimateFlatPatchNoiseVarU8(yPtrs[static_cast<size_t>(refIdx)], width, height, yRowStride);

        // Tile grid (16x16 with 8px step, safe boundary clamping for 3468/3000/2448)
        const int tilesX = std::max(1, (width - kTileSize + kTileStep - 1) / kTileStep + 1);
        const int tilesY = std::max(1, (height - kTileSize + kTileStep - 1) / kTileStep + 1);
        const int totalTiles = tilesX * tilesY;

        std::vector<std::vector<MotionVec>> flows(static_cast<size_t>(numFrames));
        for (jsize f = 0; f < numFrames; ++f) {
            if (f == refIdx) continue;
            flows[static_cast<size_t>(f)].resize(static_cast<size_t>(totalTiles));
            parallelForRows(tilesY, [&](int ty0, int ty1) {
                for (int tyIdx = ty0; tyIdx < ty1; ++tyIdx) {
                    const int ty = std::min(tyIdx * kTileStep, std::max(0, height - kTileSize));
                    for (int txIdx = 0; txIdx < tilesX; ++txIdx) {
                        const int tx = std::min(txIdx * kTileStep, std::max(0, width - kTileSize));
                        flows[static_cast<size_t>(f)][static_cast<size_t>(tyIdx) * tilesX + txIdx] =
                            alignTileHierarchical(pyramids[static_cast<size_t>(refIdx)], pyramids[static_cast<size_t>(f)], tx, ty);
                    }
                }
            });
        }

        // Calibrated per-ISO (S, O) in linear luma domain (or dynamic SENSOR_NOISE_PROFILE when passed)
        const float isoClamped = static_cast<float>(clampInt(static_cast<int>(iso), 40, 12800));
        const float effS = (noiseS > 1e-7f) ? static_cast<float>(noiseS) : (isoClamped * 1.4e-5f);
        const float effO = (noiseO > 1e-8f) ? static_cast<float>(noiseO)
                                            : (2.5e-5f + (isoClamped / 1000.0f) * (isoClamped / 1000.0f) * 1.8e-4f);

        const GammaLuts& gLuts = getGammaLuts();
        const HannWindow16& hann = getHann16();

        std::vector<float> accY(outYReq, 0.0f);
        std::vector<float> winY(outYReq, 0.0f);
        // Save robust tile weights so U/V merge reuses exact motion-rejection decisions
        std::vector<float> tileFrameWeights(static_cast<size_t>(totalTiles) * static_cast<size_t>(numFrames), 0.0f);

        for (int parity = 0; parity < 2; ++parity) {
            const int numPassRows = (tilesY - parity + 1) / 2;
            parallelForRows(numPassRows, [&](int pStart, int pEnd) {
                for (int p = pStart; p < pEnd; ++p) {
                    const int tyIdx = p * 2 + parity;
                    if (tyIdx >= tilesY) continue;
                    const int ty = std::min(tyIdx * kTileStep, std::max(0, height - kTileSize));

                    for (int txIdx = 0; txIdx < tilesX; ++txIdx) {
                        const int tx = std::min(txIdx * kTileStep, std::max(0, width - kTileSize));
                        const size_t tileIdx = static_cast<size_t>(tyIdx) * tilesX + txIdx;

                        // Mean linear luma of reference tile
                        const uint8_t* refY = yPtrs[static_cast<size_t>(refIdx)];
                        float meanLin = 0.0f;
                        int cnt = 0;
                        for (int j = 0; j < kTileSize; j += 2) {
                            const int ry = clampInt(ty + j, 0, height - 1);
                            const uint8_t* row = refY + static_cast<size_t>(ry) * yRowStride;
                            for (int i = 0; i < kTileSize; i += 2) {
                                meanLin += gLuts.toLinear[row[clampInt(tx + i, 0, width - 1)]];
                                ++cnt;
                            }
                        }
                        meanLin /= static_cast<float>(std::max(1, cnt));
                        const float sigma2 = std::max(1e-6f, effS * meanLin + effO);

                        float* wRow = tileFrameWeights.data() + tileIdx * static_cast<size_t>(numFrames);
                        for (jsize f = 0; f < numFrames; ++f) {
                            if (f == refIdx) {
                                wRow[f] = 1.0f;
                                continue;
                            }
                            const MotionVec& mv = flows[static_cast<size_t>(f)][tileIdx];
                            const uint8_t* altY = yPtrs[static_cast<size_t>(f)];
                            float sumD2 = 0.0f;
                            int dCnt = 0;
                            for (int j = 0; j < kTileSize; j += 2) {
                                const int ry = clampInt(ty + j, 0, height - 1);
                                const uint8_t* rRow = refY + static_cast<size_t>(ry) * yRowStride;
                                for (int i = 0; i < kTileSize; i += 2) {
                                    const int rx = clampInt(tx + i, 0, width - 1);
                                    float rLin = gLuts.toLinear[rRow[rx]];
                                    float aVal = sampleBilinearU8(altY, width, height, yRowStride, static_cast<float>(rx) + mv.dx, static_cast<float>(ry) + mv.dy);
                                    float aLin = gLuts.toLinear[clampInt(static_cast<int>(aVal + 0.5f), 0, 255)];
                                    float diff = rLin - aLin;
                                    sumD2 += diff * diff;
                                    ++dCnt;
                                }
                            }
                            const float d2 = sumD2 / static_cast<float>(std::max(1, dCnt));
                            if (d2 > 8.0f * sigma2) {
                                wRow[f] = 0.0f;
                            } else {
                                const float excess = std::max(0.0f, d2 - 2.0f * sigma2);
                                wRow[f] = 1.0f / (1.0f + excess / (1.5f * sigma2));
                            }
                        }

                        // Merge Y tile in linear luma space with 2D Hann window
                        for (int j = 0; j < kTileSize; ++j) {
                            const int py = ty + j;
                            if (py >= height) continue;
                            const size_t rowBase = static_cast<size_t>(py) * width;
                            for (int i = 0; i < kTileSize; ++i) {
                                const int px = tx + i;
                                if (px >= width) continue;
                                const float win = hann.w[j][i];
                                float linSum = 0.0f;
                                float wSum = 0.0f;
                                for (jsize f = 0; f < numFrames; ++f) {
                                    const float fw = wRow[f];
                                    if (fw <= 1e-4f) continue;
                                    float yVal;
                                    if (f == refIdx) {
                                        yVal = static_cast<float>(refY[static_cast<size_t>(py) * yRowStride + px]);
                                    } else {
                                        const MotionVec& mv = flows[static_cast<size_t>(f)][tileIdx];
                                        yVal = sampleBilinearU8(
                                            yPtrs[static_cast<size_t>(f)], width, height, yRowStride,
                                            static_cast<float>(px) + mv.dx, static_cast<float>(py) + mv.dy
                                        );
                                    }
                                    linSum += fw * gLuts.toLinear[clampInt(static_cast<int>(yVal + 0.5f), 0, 255)];
                                    wSum += fw;
                                }
                                accY[rowBase + px] += win * (linSum / std::max(1e-5f, wSum));
                                winY[rowBase + px] += win;
                            }
                        }
                    }
                }
            });
        }

        // Write final merged Y plane (linear -> gamma)
        const uint8_t* refYPlane = yPtrs[static_cast<size_t>(refIdx)];
        parallelForRows(height, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const size_t rowBase = static_cast<size_t>(y) * width;
                const uint8_t* refRow = refYPlane + static_cast<size_t>(y) * yRowStride;
                uint8_t* dstRow = outY + rowBase;
                for (int x = 0; x < width; ++x) {
                    const float w = winY[rowBase + x];
                    dstRow[x] = (w > 1e-5f) ? linearToU8(accY[rowBase + x] / w) : refRow[x];
                }
            }
        });

        // Merge U and V planes using half-res motion vectors (dx*0.5, dy*0.5) and exact tile weights
        parallelForRows(uvH, [&](int y0, int y1) {
            for (int cy = y0; cy < y1; ++cy) {
                const int tyIdx = clampInt((cy * 2) / kTileStep, 0, tilesY - 1);
                const size_t outRow = static_cast<size_t>(cy) * uvW;
                for (int cx = 0; cx < uvW; ++cx) {
                    const int txIdx = clampInt((cx * 2) / kTileStep, 0, tilesX - 1);
                    const size_t tileIdx = static_cast<size_t>(tyIdx) * tilesX + txIdx;
                    const float* wRow = tileFrameWeights.data() + tileIdx * static_cast<size_t>(numFrames);

                    float uSum = 0.0f;
                    float vSum = 0.0f;
                    float wSum = 0.0f;
                    for (jsize f = 0; f < numFrames; ++f) {
                        const float fw = wRow[f];
                        if (fw <= 1e-4f) continue;
                        float fx = static_cast<float>(cx);
                        float fy = static_cast<float>(cy);
                        if (f != refIdx) {
                            const MotionVec& mv = flows[static_cast<size_t>(f)][tileIdx];
                            fx += mv.dx * 0.5f;
                            fy += mv.dy * 0.5f;
                        }
                        uSum += fw * sampleBilinearUV(uPtrs[static_cast<size_t>(f)], uvW, uvH, uvRowStride, uvPixelStride, fx, fy);
                        vSum += fw * sampleBilinearUV(vPtrs[static_cast<size_t>(f)], uvW, uvH, uvRowStride, uvPixelStride, fx, fy);
                        wSum += fw;
                    }
                    const float invW = 1.0f / std::max(1e-5f, wSum);
                    outU[outRow + cx] = static_cast<uint8_t>(clampInt(static_cast<int>(uSum * invW + 0.5f), 0, 255));
                    outV[outRow + cx] = static_cast<uint8_t>(clampInt(static_cast<int>(vSum * invW + 0.5f), 0, 255));
                }
            }
        });

        const float postNoiseVar = estimateFlatPatchNoiseVarU8(outY, width, height, width);
        const float snrGainDb = 10.0f * std::log10(std::max(1e-3f, preNoiseVar / std::max(1e-3f, postNoiseVar)));
        const auto tEnd = std::chrono::steady_clock::now();
        const float elapsedMs = std::chrono::duration<float, std::milli>(tEnd - tStart).count();

        jfloat metrics[3] = {static_cast<jfloat>(refIdx), elapsedMs, snrGainDb};
        if (env->GetArrayLength(outMetrics) >= 3) {
            env->SetFloatArrayRegion(outMetrics, 0, 3, metrics);
        }
        __android_log_print(
            ANDROID_LOG_INFO, kLogTag,
            "YUV merge OK (%dx%d, %dF, ref=%d, ISO=%d): %.1fms, SNR gain=+%.2fdB",
            width, height, numFrames, refIdx, iso, elapsedMs, snrGainDb
        );
        return JNI_TRUE;
    } catch (const std::exception& e) {
        throwRuntimeEx(env, e.what());
        return JNI_FALSE;
    } catch (...) {
        throwRuntimeEx(env, "Unknown native exception in mergeYuvBurstNative");
        return JNI_FALSE;
    }
}
