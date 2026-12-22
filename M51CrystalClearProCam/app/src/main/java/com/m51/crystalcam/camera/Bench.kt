package com.m51.crystalcam.camera

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Phase 1 Baseline Telemetry Harness (`M51Bench`).
 * Measures wall-clock duration, Java heap, native heap, and battery temperature,
 * logging to Logcat (`M51Bench`) and appending to `getExternalFilesDir(null)/bench_baseline.txt`.
 */
object Bench {

    private const val TAG = "M51Bench"
    private const val LOG_FILE_NAME = "bench_baseline.txt"
    private val fileLock = Any()

    inline fun <T> time(tag: String, context: Context? = null, block: () -> T): T {
        val startMs = SystemClock.elapsedRealtime()
        var failed = false
        try {
            return block()
        } catch (t: Throwable) {
            failed = true
            throw t
        } finally {
            val elapsedMs = SystemClock.elapsedRealtime() - startMs
            recordSample(tag, elapsedMs, failed, context)
        }
    }

    fun recordSample(tag: String, elapsedMs: Long, failed: Boolean, context: Context?) {
        val rt = Runtime.getRuntime()
        val javaHeapMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
        val nativeHeapMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
        val tempC = readBatteryTempC(context)
        val stamp = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(Date())
        val status = if (failed) "ERR" else "OK"
        val line = String.format(
            Locale.US,
            "%s | %-28s | %s | %5dms | javaHeap=%6.1fMB | nativeHeap=%6.1fMB | battTemp=%4.1fC",
            stamp, tag, status, elapsedMs, javaHeapMb, nativeHeapMb, tempC
        )
        Log.i(TAG, line)
        if (context != null) {
            runCatching {
                val outDir = context.getExternalFilesDir(null) ?: context.filesDir
                if (!outDir.exists()) outDir.mkdirs()
                val file = File(outDir, LOG_FILE_NAME)
                synchronized(fileLock) {
                    file.appendText(line + "\n", Charsets.UTF_8)
                }
            }
        }
    }

    private fun readBatteryTempC(context: Context?): Float {
        if (context == null) return -1.0f
        return runCatching {
            val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val tenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -10) ?: -10
            tenths / 10.0f
        }.getOrDefault(-1.0f)
    }
}
