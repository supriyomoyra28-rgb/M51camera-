package com.m51.crystalcam.camera

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.PowerManager

data class M51HealthSnapshot(
    val freeRamMb: Long,
    val freeHeapMb: Long,
    val thermalLevel: Int,
    val isThrottled: Boolean,
    val reason: String?
)

/**
 * Samsung Galaxy M51 Thermal & Real-Time JVM Heap Watchdog.
 * Monitors PowerManager thermal status, system RAM, and live ART free heap before heavy
 * multi-frame bursts, dynamically scaling frame count (6 -> 3 -> 1) when free heap < 180 MB.
 */
object M51HealthGuard {

    private const val MIN_SAFE_RAM_MB = 450L
    private const val MIN_SAFE_HEAP_MB = 180L
    private const val CRITICAL_HEAP_MB = 110L

    fun inspect(context: Context): M51HealthSnapshot {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        val freeRamMb = if (am != null) {
            am.getMemoryInfo(memInfo)
            memInfo.availMem / (1024L * 1024L)
        } else {
            1024L
        }

        val rt = Runtime.getRuntime()
        val usedHeap = rt.totalMemory() - rt.freeMemory()
        val freeHeapMb = ((rt.maxMemory() - usedHeap).coerceAtLeast(0L)) / (1024L * 1024L)

        val thermalStatus = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
            pm?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE
        } else {
            0
        }

        val hot = Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q &&
            thermalStatus >= PowerManager.THERMAL_STATUS_MODERATE
        val lowRam = freeRamMb < MIN_SAFE_RAM_MB || memInfo.lowMemory || freeHeapMb < MIN_SAFE_HEAP_MB

        val reason = when {
            hot && lowRam -> "Thermal + Low Heap (${freeHeapMb}MB)"
            hot -> "Thermal Guard Active"
            freeHeapMb < MIN_SAFE_HEAP_MB -> "Heap Guard (${freeHeapMb}MB)"
            lowRam -> "Low RAM Guard (${freeRamMb}MB)"
            else -> null
        }

        return M51HealthSnapshot(
            freeRamMb = freeRamMb,
            freeHeapMb = freeHeapMb,
            thermalLevel = thermalStatus,
            isThrottled = hot || lowRam,
            reason = reason
        )
    }

    /**
     * Scales burst frame count safely under thermal or heap pressure (6 -> 3 -> 1) so M51 never OOMs.
     */
    fun safeBurstFrameCount(context: Context, requestedFrames: Int, minFrames: Int = 1): Int {
        val snap = inspect(context)
        return when {
            snap.freeHeapMb < CRITICAL_HEAP_MB -> 1
            snap.freeHeapMb < MIN_SAFE_HEAP_MB -> requestedFrames.coerceAtMost(3).coerceAtLeast(minFrames.coerceAtMost(3))
            snap.isThrottled -> requestedFrames.coerceAtMost(3).coerceAtLeast(minFrames.coerceAtMost(3))
            else -> requestedFrames.coerceIn(minFrames, 12)
        }
    }
}
