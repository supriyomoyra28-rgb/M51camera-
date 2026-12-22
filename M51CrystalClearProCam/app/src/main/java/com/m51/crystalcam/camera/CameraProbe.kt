package com.m51.crystalcam.camera

import android.content.Context
import android.content.Intent
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.params.StreamConfigurationMap
import android.os.Build
import android.util.Log
import android.util.Size
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.ln

data class CameraProbeResult(
    val file: File,
    val cameraCount: Int,
    val previewSummary: String
)

/**
 * Runtime Camera2 Hardware Capability Probe (Phase 1 Foundation).
 * Enumerates all logical and physical camera IDs safely across API 26–35+,
 * dumps exact HAL characteristics to `getExternalFilesDir(null)/camera_probe.txt`,
 * and provides a FileProvider-backed share intent for effortless copy/paste.
 */
object CameraProbe {

    private const val TAG = "M51CameraProbe"
    private const val PROBE_FILE_NAME = "camera_probe.txt"

    suspend fun runProbe(context: Context): CameraProbeResult = withContext(Dispatchers.IO) {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val sb = StringBuilder(16 * 1024)
        val stamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss Z", Locale.US).format(Date())

        sb.appendLine("======================================================================")
        sb.appendLine("M51 CRYSTALCLEAR PRO — RUNTIME CAMERA2 HARDWARE PROBE")
        sb.appendLine("Timestamp     : $stamp")
        sb.appendLine("Device        : ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE} / ${Build.HARDWARE})")
        sb.appendLine("Android       : ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
        sb.appendLine("Package       : ${context.packageName}")
        sb.appendLine("======================================================================")
        sb.appendLine()

        val logicalIds = runCatching { manager.cameraIdList.toList() }.getOrDefault(emptyList())
        sb.appendLine("cameraIdList (${logicalIds.size}): ${logicalIds.joinToString(", ")}")

        val allIds = LinkedHashSet<String>(logicalIds)
        val physicalMap = LinkedHashMap<String, Set<String>>()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            for (id in logicalIds) {
                runCatching {
                    val chars = manager.getCameraCharacteristics(id)
                    val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
                    val isLogicalMulti = caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)
                    val physIds = chars.physicalCameraIds
                    if (isLogicalMulti || physIds.isNotEmpty()) {
                        physicalMap[id] = physIds
                        allIds.addAll(physIds)
                    }
                }
            }
        }
        if (physicalMap.isNotEmpty()) {
            sb.appendLine("Logical -> Physical IDs:")
            physicalMap.forEach { (lid, pids) ->
                sb.appendLine("  Logical $lid -> [${pids.joinToString(", ")}]")
            }
        }
        sb.appendLine("Total Unique Camera IDs Probed: ${allIds.size} (${allIds.joinToString(", ")})")
        sb.appendLine()

        var probedCount = 0
        for (id in allIds) {
            runCatching {
                val chars = manager.getCameraCharacteristics(id)
                dumpCameraCharacteristics(sb, id, chars, logicalIds.contains(id))
                probedCount++
            }.onFailure { err ->
                sb.appendLine("--- CAMERA ID: $id (ERROR: ${err.javaClass.simpleName}: ${err.message}) ---")
                sb.appendLine()
            }
        }

        val outDir = context.getExternalFilesDir(null) ?: context.filesDir
        if (!outDir.exists()) outDir.mkdirs()
        val outFile = File(outDir, PROBE_FILE_NAME)
        outFile.writeText(sb.toString(), Charsets.UTF_8)
        Log.i(TAG, "Saved camera probe ($probedCount cameras) -> ${outFile.absolutePath}")

        CameraProbeResult(
            file = outFile,
            cameraCount = probedCount,
            previewSummary = "Probed $probedCount cameras → ${outFile.absolutePath}"
        )
    }

    fun launchShareIntent(context: Context, file: File): Boolean = runCatching {
        val uri = FileProvider.getUriForFile(
            context,
            "${context.packageName}.fileprovider",
            file
        )
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "M51 Camera2 Hardware Probe (${Build.MODEL})")
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val chooser = Intent.createChooser(shareIntent, "Share camera_probe.txt").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(chooser)
        true
    }.getOrDefault(false)

    private fun dumpCameraCharacteristics(
        sb: StringBuilder,
        cameraId: String,
        chars: CameraCharacteristics,
        inCameraIdList: Boolean
    ) {
        val facing = chars.get(CameraCharacteristics.LENS_FACING)
        val hwLevel = chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
        val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)

        sb.appendLine("----------------------------------------------------------------------")
        sb.appendLine("CAMERA ID: $cameraId (inCameraIdList=$inCameraIdList)")
        sb.appendLine("  LENS_FACING                    : ${facingName(facing)} ($facing)")
        sb.appendLine("  INFO_SUPPORTED_HARDWARE_LEVEL  : ${hwLevelName(hwLevel)} ($hwLevel)")
        sb.appendLine("  REQUEST_AVAILABLE_CAPABILITIES : ${caps.joinToString(", ") { capabilityName(it) }}")

        // API 31+ Ultra High Resolution Sensor guard (prevents NoSuchFieldError on Android 10/11)
        var hasUltraHighRes = false
        var maxResMap: StreamConfigurationMap? = null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            hasUltraHighRes = caps.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR)
            maxResMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
            sb.appendLine("  ULTRA_HIGH_RESOLUTION_SENSOR   : $hasUltraHighRes (API 31+)")
            sb.appendLine("  MAX_RESOLUTION_STREAM_MAP      : ${if (maxResMap != null) "PRESENT" else "null"}")
        } else {
            sb.appendLine("  ULTRA_HIGH_RESOLUTION_SENSOR   : N/A (requires API 31+, current API ${Build.VERSION.SDK_INT})")
        }

        // Sensor Geometry & RAW Bit Depth
        val activeArr = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val pixelArr = chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val whiteLevel = chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
        val rawBits = if (whiteLevel != null && whiteLevel > 0) {
            ceil(ln((whiteLevel + 1).toDouble()) / ln(2.0)).toInt()
        } else 0
        val blackLevel = chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
        val blackStr = if (blackLevel != null) {
            val vals = IntArray(4)
            blackLevel.copyTo(vals, 0)
            vals.joinToString(", ", "[", "]")
        } else "null"
        val cfa = chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        val orientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION)

        sb.appendLine("  SENSOR_ORIENTATION             : $orientation deg")
        sb.appendLine("  SENSOR_INFO_ACTIVE_ARRAY_SIZE  : $activeArr")
        sb.appendLine("  SENSOR_INFO_PIXEL_ARRAY_SIZE   : $pixelArr")
        sb.appendLine("  SENSOR_INFO_WHITE_LEVEL        : $whiteLevel (computed RAW bit depth = ${if (rawBits > 0) "$rawBits-bit" else "N/A"})")
        sb.appendLine("  SENSOR_BLACK_LEVEL_PATTERN     : $blackStr")
        sb.appendLine("  SENSOR_COLOR_FILTER_ARRANGEMENT: ${cfaName(cfa)} ($cfa)")

        // Exposure, ISO & Noise Profile
        val expRange = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val expSecStr = if (expRange != null) {
            String.format(
                Locale.US,
                "%dns..%dns (%.6fs..%.3fs)",
                expRange.lower, expRange.upper,
                expRange.lower / 1_000_000_000.0, expRange.upper / 1_000_000_000.0
            )
        } else "null"
        val isoRange = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        val maxAnalogIso = chars.get(CameraCharacteristics.SENSOR_MAX_ANALOG_SENSITIVITY)
        sb.appendLine("  SENSOR_EXPOSURE_TIME_RANGE     : $expSecStr")
        sb.appendLine("  SENSOR_SENSITIVITY_RANGE (ISO) : $isoRange")
        sb.appendLine("  SENSOR_MAX_ANALOG_SENSITIVITY  : $maxAnalogIso")
        sb.appendLine("  SENSOR_NOISE_PROFILE           : dynamic per-frame CaptureResult key (not static characteristics)")

        // Optics & Stabilization
        val focals = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.joinToString(", ") {
            String.format(Locale.US, "%.2fmm", it)
        } ?: "null"
        val apertures = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)?.joinToString(", ") {
            String.format(Locale.US, "f/%.2f", it)
        } ?: "null"
        val minFocus = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE)
        val oisModes = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.joinToString(", ") {
            if (it == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) "ON" else "OFF"
        } ?: "null"
        sb.appendLine("  LENS_AVAILABLE_FOCAL_LENGTHS   : [$focals]")
        sb.appendLine("  LENS_AVAILABLE_APERTURES       : [$apertures]")
        sb.appendLine("  LENS_MINIMUM_FOCUS_DISTANCE    : $minFocus diopters")
        sb.appendLine("  LENS_OPTICAL_STABILIZATION     : [$oisModes]")

        // ISP Modes & Control Regions
        val nrModes = chars.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES)?.joinToString(", ")
        val edgeModes = chars.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES)?.joinToString(", ")
        val toneModes = chars.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES)?.joinToString(", ")
        val abModes = chars.get(CameraCharacteristics.COLOR_CORRECTION_AVAILABLE_ABERRATION_MODES)?.joinToString(", ")
        val maxAe = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE)
        val maxAf = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF)
        val maxAwb = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AWB)
        sb.appendLine("  NOISE_REDUCTION_MODES          : [$nrModes]")
        sb.appendLine("  EDGE_MODES                     : [$edgeModes]")
        sb.appendLine("  TONEMAP_MODES                  : [$toneModes]")
        sb.appendLine("  COLOR_ABERRATION_MODES         : [$abModes]")
        sb.appendLine("  CONTROL_MAX_REGIONS (AE/AF/AWB): AE=$maxAe, AF=$maxAf, AWB=$maxAwb")

        // Stream Configuration Map (Default)
        val defaultMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        if (defaultMap != null) {
            dumpStreamMap(sb, "DEFAULT SCALER_STREAM_CONFIGURATION_MAP", defaultMap)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && maxResMap != null) {
            dumpStreamMap(sb, "MAXIMUM_RESOLUTION SCALER_STREAM_CONFIGURATION_MAP (API 31+)", maxResMap)
        }
        sb.appendLine()
    }

    private fun dumpStreamMap(sb: StringBuilder, title: String, map: StreamConfigurationMap) {
        sb.appendLine("  [$title]")
        val formats = listOf(
            ImageFormat.JPEG to "JPEG",
            ImageFormat.YUV_420_888 to "YUV_420_888",
            ImageFormat.RAW_SENSOR to "RAW_SENSOR"
        )
        for ((fmt, name) in formats) {
            val std = map.getOutputSizes(fmt)?.toList().orEmpty()
            val hi = map.getHighResolutionOutputSizes(fmt)?.toList().orEmpty()
            val combined = (std + hi).distinct().sortedByDescending { it.width.toLong() * it.height.toLong() }
            if (combined.isEmpty()) {
                sb.appendLine("    $name: NONE")
                continue
            }
            sb.appendLine("    $name (${combined.size} sizes, highRes=${hi.size}):")
            combined.take(10).forEach { sz ->
                val minDurNs = runCatching { map.getOutputMinFrameDuration(fmt, sz) }.getOrDefault(0L)
                val fps = if (minDurNs > 0L) String.format(Locale.US, "%.1ffps", 1_000_000_000.0 / minDurNs) else "N/A"
                val mp = (sz.width.toLong() * sz.height.toLong()) / 1_000_000.0
                val tag = if (sz in hi) " [HI-RES]" else ""
                sb.appendLine(String.format(Locale.US, "      %dx%d (%.2fMP) minDur=%dns (%s)%s", sz.width, sz.height, mp, minDurNs, fps, tag))
            }
            if (combined.size > 10) {
                sb.appendLine("      ... +${combined.size - 10} smaller sizes")
            }
        }
    }

    private fun facingName(facing: Int?): String = when (facing) {
        CameraCharacteristics.LENS_FACING_BACK -> "BACK"
        CameraCharacteristics.LENS_FACING_FRONT -> "FRONT"
        CameraCharacteristics.LENS_FACING_EXTERNAL -> "EXTERNAL"
        else -> "UNKNOWN"
    }

    private fun hwLevelName(level: Int?): String = when (level) {
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
        CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
        else -> "UNKNOWN"
    }

    private fun cfaName(cfa: Int?): String = when (cfa) {
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB -> "RGGB"
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG -> "GRBG"
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG -> "GBRG"
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR -> "BGGR"
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGB -> "RGB"
        else -> "OTHER"
    }

    private fun capabilityName(cap: Int): String {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            cap == CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR
        ) {
            return "ULTRA_HIGH_RESOLUTION_SENSOR"
        }
        return when (cap) {
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_BACKWARD_COMPATIBLE -> "BACKWARD_COMPATIBLE"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR -> "MANUAL_SENSOR"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING -> "MANUAL_POST_PROCESSING"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_RAW -> "RAW"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_PRIVATE_REPROCESSING -> "PRIVATE_REPROCESSING"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_READ_SENSOR_SETTINGS -> "READ_SENSOR_SETTINGS"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_BURST_CAPTURE -> "BURST_CAPTURE"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_YUV_REPROCESSING -> "YUV_REPROCESSING"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_DEPTH_OUTPUT -> "DEPTH_OUTPUT"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_CONSTRAINED_HIGH_SPEED_VIDEO -> "HIGH_SPEED_VIDEO"
            CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA -> "LOGICAL_MULTI_CAMERA"
            else -> "CAP_$cap"
        }
    }
}
