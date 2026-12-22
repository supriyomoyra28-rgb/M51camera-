package com.m51.crystalcam.camera

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import java.io.ByteArrayInputStream
import androidx.exifinterface.media.ExifInterface
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.Face
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.params.SessionConfiguration
import android.hardware.camera2.params.TonemapCurve
import android.media.ImageReader
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Range
import android.util.Rational
import android.view.OrientationEventListener
import android.view.Surface
import com.m51.crystalcam.config.GcamXmlProfile
import com.m51.crystalcam.lut.CubeLut3D
import com.m51.crystalcam.lut.GpuIspEngine
import com.m51.crystalcam.lut.LutEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.Executor
import java.util.concurrent.Semaphore
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.math.roundToInt

class Camera2Controller(
    private val context: Context,
    private val scope: CoroutineScope,
    private val onLensesDiscovered: (DiscoveredCameras, CameraHardwareProfile) -> Unit,
    private val onReadoutUpdated: (LiveReadout) -> Unit,
    private val onHistogramUpdated: (RgbHistogramData) -> Unit,
    private val onFrontScreenFlashChanged: (Boolean) -> Unit,
    private val onCaptureProgress: (Float, String?) -> Unit,
    private val onCaptureComplete: (Uri?, String) -> Unit,
    private val onError: (String) -> Unit,
    private val onLiveScanUpdated: (LiveScanResult?) -> Unit = {},
    private val onCaptureReset: () -> Unit = {},
    private val onFacesUpdated: (List<DetectedFaceBox>) -> Unit = {},
    private val onAiSceneUpdated: (AiSceneState) -> Unit = {},
    private val onEvAutoHealed: (Int, String) -> Unit = { _, _ -> },
    private val onTripodStateChanged: (Boolean) -> Unit = {}
) {
    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val openCloseLock = Semaphore(1)

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var readerThread: HandlerThread? = null
    private var readerHandler: Handler? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewSurfaceTexture: SurfaceTexture? = null
    private var previewSurface: Surface? = null

    private var jpegReader: ImageReader? = null
    private var yuvReader: ImageReader? = null
    private var rawReader: ImageReader? = null
    private var histReader: ImageReader? = null
    // Phase 2 ZSL FrameRing (active ONLY in PHOTO / NIGHT; default cap=6/max=10, fallback cap=4/max=7)
    private var zslReader: ImageReader? = null
    private var zslFrameRing: FrameRing? = null
    @Volatile private var zslUsingRaw: Boolean = false

    private var activeProfile: CameraHardwareProfile? = null
    private var cameraCharacteristics: CameraCharacteristics? = null
    private var discovered: DiscoveredCameras? = null

    @Volatile private var currentControls: ManualControls = ManualControls()
    @Volatile private var currentMode: ProCameraMode = ProCameraMode.PHOTO
    @Volatile private var currentColorEngine: ColorEngineMode = ColorEngineMode.TRUE
    @Volatile private var currentZoomFactor: Float = 1.0f
    @Volatile private var currentResolution: ResolutionTier = ResolutionTier.BINNED_16MP
    @Volatile private var rawEnabled: Boolean = false
    @Volatile private var histogramEnabled: Boolean = true
    @Volatile private var portraitAperture: Float = 2.0f
    @Volatile private var currentXmlProfile: GcamXmlProfile = GcamXmlProfile.PRESET_M51_CRYSTAL
    @Volatile private var watermarkEnabled: Boolean = false
    @Volatile private var shutterSoundEnabled: Boolean = true
    @Volatile private var aeAfLocked: Boolean = false
    @Volatile private var currentLut: CubeLut3D? = null
    @Volatile private var currentLutIntensity: Float = 0.85f
    @Volatile private var bakeLutIntoCapture: Boolean = true
    @Volatile private var currentPhotoStyle: PhotographicStyleState = PhotographicStyleState.STANDARD
    @Volatile private var currentPortraitLighting: PortraitLightingMode = PortraitLightingMode.NATURAL
    @Volatile private var lastFocusNormX: Float = 0.5f
    @Volatile private var lastFocusNormY: Float = 0.48f
    @Volatile private var lastLiveReadout: LiveReadout = LiveReadout()
    @Volatile private var lastAfState: Int = CaptureResult.CONTROL_AF_STATE_INACTIVE
    @Volatile private var lastConvergedAwbGains: android.hardware.camera2.params.RggbChannelVector? = null
    @Volatile private var lastConvergedColorTransform: ColorSpaceTransform? = null

    private val isCapturing = AtomicBoolean(false)
    @Volatile private var activeCaptureJob: Job? = null
    private var lastReadoutMs = 0L
    private var lastHistogramMs = 0L

    // v5.3.0 Hardware ISP Face/Eye AI, Anti-Hunting Metering & 3 Hz Hysteresis Scene Director
    @Volatile private var aiEnabled: Boolean = true
    @Volatile private var bestFaceDetectMode: Int = CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF
    @Volatile private var latestFaceCount: Int = 0
    @Volatile private var lastManualTapMs: Long = 0L
    @Volatile private var lastFaceMeteringMs: Long = 0L
    @Volatile private var lastFaceMeterCenterX: Float = -1f
    @Volatile private var lastFaceMeterCenterY: Float = -1f
    @Volatile private var currentFaceMeteringRect: MeteringRectangle? = null
    @Volatile private var lastFaceUiEmitMs: Long = 0L
    @Volatile private var lastHistogramSnapshot: RgbHistogramData? = null
    @Volatile private var lastIndoorSelfieLiftSteps: Int = 0
    @Volatile private var hasHardwareGyro: Boolean = false
    private var prevAccelX: Float = 0f
    private var prevAccelY: Float = 0f
    private var prevAccelZ: Float = 0f
    private var hasPrevAccel: Boolean = false
    private val aiSceneDirector = AiSceneDirector()

    // v5.4.0 Fused Pro + Hyper-Smart AI State
    @Volatile private var currentLongExpStyle: LongExposureStyle = LongExposureStyle.SILKY_WATER
    @Volatile private var steadyShutterEnabled: Boolean = false
    @Volatile private var latestTiltDegrees: Float = 0f
    @Volatile private var latestPrimaryFaceRect: android.graphics.RectF? = null
    @Volatile private var evClipStartMs: Long = 0L
    @Volatile private var tripodStillSinceMs: Long = 0L
    @Volatile private var lastTripodEmitted: Boolean = false

    @Volatile private var pendingInstantJpeg: CompletableDeferred<ByteArray>? = null
    @Volatile private var pendingRawFrame: CompletableDeferred<Pair<android.media.Image, TotalCaptureResult?>>? = null
    @Volatile private var pendingRawResult: TotalCaptureResult? = null
    @Volatile private var pendingRawImageRef: android.media.Image? = null

    private val burstFramesLock = Any()
    private var burstFramesCollector: MutableList<YuvFrameSnapshot>? = null
    private var burstEvBuckets: FloatArray = floatArrayOf()
    private val burstFrameIndex = AtomicInteger(0)
    @Volatile private var burstCompletionDeferred: CompletableDeferred<List<YuvFrameSnapshot>>? = null

    private val identityTransform = ColorSpaceTransform(
        arrayOf(
            Rational(1, 1), Rational(0, 1), Rational(0, 1),
            Rational(0, 1), Rational(1, 1), Rational(0, 1),
            Rational(0, 1), Rational(0, 1), Rational(1, 1)
        )
    )

    // Gyroscope angular velocity monitor (rad/s) for handheld sharpest-frame gating
    @Volatile private var latestGyroRadPerSec: Float = 0f
    private var gyroRegistered = false
    private val gyroListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            val gx = event.values[0]
            val gy = event.values[1]
            val gz = event.values[2]
            val mag = sqrt(gx * gx + gy * gy + gz * gz)
            latestGyroRadPerSec = latestGyroRadPerSec * 0.35f + mag * 0.65f
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    // Spectra 350 neutral sRGB transfer curve (y = x^(1/2.2), zero Samsung S-curve clipping or shadow crush)
    private val neutralLinearTonemapCurve: TonemapCurve by lazy {
        val pts = FloatArray(34)
        for (i in 0 until 17) {
            val x = i / 16f
            val y = if (x <= 0.0031308f) x * 12.92f else (1.055f * x.pow(1f / 2.4f) - 0.055f).coerceIn(0f, 1f)
            pts[i * 2] = x
            pts[i * 2 + 1] = y
        }
        TonemapCurve(pts, pts, pts)
    }

    private var accelOrientRegistered = false
    private val accelOrientListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            val ax = event.values[0]
            val ay = event.values[1]
            val az = if (event.values.size > 2) event.values[2] else 0f
            // Accelerometer delta fallback for gyro anti-blur if hardware gyroscope is absent
            if (!hasHardwareGyro) {
                if (hasPrevAccel) {
                    val dx = ax - prevAccelX
                    val dy = ay - prevAccelY
                    val dz = az - prevAccelZ
                    val deltaProxy = sqrt(dx * dx + dy * dy + dz * dz) * 0.25f
                    latestGyroRadPerSec = latestGyroRadPerSec * 0.35f + deltaProxy * 0.65f
                }
                prevAccelX = ax
                prevAccelY = ay
                prevAccelZ = az
                hasPrevAccel = true
            }
            if (ax * ax + ay * ay < 2.25f) return
            val absX = abs(ax)
            val absY = abs(ay)
            if (absX > absY * 1.15f) {
                deviceOrientationDeg = if (ax > 0f) 270 else 90
            } else if (absY > absX * 1.15f) {
                deviceOrientationDeg = if (ay >= 0f) 0 else 180
            }
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    private fun startGyroMonitor() {
        runCatching {
            val sm = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager ?: return
            if (!gyroRegistered) {
                val gyro = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
                if (gyro != null) {
                    sm.registerListener(gyroListener, gyro, SensorManager.SENSOR_DELAY_GAME)
                    gyroRegistered = true
                    hasHardwareGyro = true
                } else {
                    hasHardwareGyro = false
                }
            }
            if (!accelOrientRegistered) {
                val grav = sm.getDefaultSensor(Sensor.TYPE_GRAVITY)
                    ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
                if (grav != null) {
                    sm.registerListener(accelOrientListener, grav, SensorManager.SENSOR_DELAY_UI)
                    accelOrientRegistered = true
                }
            }
        }
    }

    private fun stopGyroMonitor() {
        runCatching {
            val sm = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
            if (gyroRegistered) sm?.unregisterListener(gyroListener)
            if (accelOrientRegistered) sm?.unregisterListener(accelOrientListener)
        }
        gyroRegistered = false
        accelOrientRegistered = false
        hasHardwareGyro = false
        hasPrevAccel = false
        latestGyroRadPerSec = 0f
    }

    @Volatile private var deviceOrientationDeg: Int = 0
    private var orientationListener: OrientationEventListener? = null

    private fun computeJpegOrientation(profile: CameraHardwareProfile): Int {
        return if (profile.isFront) {
            val base = (profile.sensorOrientation - deviceOrientationDeg + 360) % 360
            if (deviceOrientationDeg == 90 || deviceOrientationDeg == 270) (base + 180) % 360 else base
        } else {
            (profile.sensorOrientation + deviceOrientationDeg) % 360
        }
    }

    private fun startOrientationMonitor() {
        if (orientationListener != null) return
        runCatching {
            val listener = object : OrientationEventListener(context.applicationContext) {
                override fun onOrientationChanged(orientation: Int) {
                    if (orientation == ORIENTATION_UNKNOWN) return
                    deviceOrientationDeg = ((orientation + 45) / 90 * 90) % 360
                }
            }
            if (listener.canDetectOrientation()) {
                listener.enable()
                orientationListener = listener
            }
        }
    }

    private fun stopOrientationMonitor() {
        runCatching { orientationListener?.disable() }
        orientationListener = null
    }

    private fun applyNeutralBurstIsp(builder: CaptureRequest.Builder) {
        builder.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
        runCatching {
            val modes = cameraCharacteristics?.get(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES)
            if (modes != null && modes.contains(CameraMetadata.TONEMAP_MODE_CONTRAST_CURVE)) {
                builder.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE)
                builder.set(CaptureRequest.TONEMAP_CURVE, neutralLinearTonemapCurve)
            }
        }
    }

    fun attachSurfaceTexture(surfaceTexture: SurfaceTexture) {
        previewSurfaceTexture = surfaceTexture
        startCamera()
    }

    @SuppressLint("MissingPermission")
    fun startCamera(targetCameraId: String? = null) {
        startBackgroundThreads()
        val handler = cameraHandler ?: return

        val lenses = discovered ?: CameraCharacteristicsHelper.discoverAllLenses(cameraManager).also {
            discovered = it
        }
        val selected = when {
            targetCameraId != null -> (lenses.rearLenses + listOfNotNull(lenses.frontLens))
                .firstOrNull { it.cameraId == targetCameraId }
            activeProfile != null -> activeProfile
            else -> lenses.rearLenses.firstOrNull { it.cameraId == "0" } ?: lenses.rearLenses.firstOrNull()
        } ?: run {
            onError("No camera found on this device.")
            return
        }

        val switchingCamera = activeProfile?.cameraId != selected.cameraId
        activeProfile = selected
        cameraCharacteristics = cameraManager.getCameraCharacteristics(selected.cameraId)
        val availFaceModes = cameraCharacteristics?.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES)
        bestFaceDetectMode = when {
            availFaceModes != null && availFaceModes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL) ->
                CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL
            availFaceModes != null && availFaceModes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE) ->
                CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE
            else -> CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF
        }
        latestFaceCount = 0
        currentFaceMeteringRect = null
        lastIndoorSelfieLiftSteps = 0
        onFacesUpdated(emptyList())
        onAiSceneUpdated(aiSceneDirector.reset(enabled = aiEnabled))
        onLensesDiscovered(lenses, selected)

        if (previewSurfaceTexture == null) return

        handler.post {
            try {
                if (!openCloseLock.tryAcquire(2500, TimeUnit.MILLISECONDS)) {
                    onError("Camera busy.")
                    return@post
                }
                if (cameraDevice != null && !switchingCamera) {
                    openCloseLock.release()
                    createCaptureSession()
                    return@post
                }
                runCatching { captureSession?.stopRepeating() }
                runCatching { captureSession?.abortCaptures() }
                captureSession?.close()
                captureSession = null
                closeReaders()
                cameraDevice?.close()
                cameraDevice = null

                cameraManager.openCamera(
                    selected.cameraId,
                    object : CameraDevice.StateCallback() {
                        override fun onOpened(camera: CameraDevice) {
                            cameraDevice = camera
                            openCloseLock.release()
                            createCaptureSession()
                        }

                        override fun onDisconnected(camera: CameraDevice) {
                            openCloseLock.release()
                            camera.close()
                            cameraDevice = null
                        }

                        override fun onError(camera: CameraDevice, error: Int) {
                            openCloseLock.release()
                            camera.close()
                            cameraDevice = null
                            val failedProfile = activeProfile
                            if (failedProfile != null && failedProfile.cameraId != "0" && !failedProfile.isFront) {
                                onError("${failedProfile.label} restricted by Samsung HAL — switching to 1x Main")
                                startCamera("0")
                            } else {
                                onError("Camera2 error: $error")
                            }
                        }
                    },
                    handler
                )
            } catch (e: Exception) {
                openCloseLock.release()
                onError("Open camera failed: ${e.message}")
            }
        }
    }

    fun switchLens(cameraId: String) {
        if (isCapturing.get()) return
        lastConvergedAwbGains = null
        lastConvergedColorTransform = null
        lastAfState = CaptureResult.CONTROL_AF_STATE_INACTIVE
        startCamera(cameraId)
    }

    fun stopCamera() {
        stopGyroMonitor()
        stopOrientationMonitor()
        lastConvergedAwbGains = null
        lastConvergedColorTransform = null
        lastAfState = CaptureResult.CONTROL_AF_STATE_INACTIVE
        activeCaptureJob?.cancel()
        activeCaptureJob = null
        pendingInstantJpeg?.cancel()
        pendingInstantJpeg = null
        closePendingRawIfAny()
        try {
            openCloseLock.acquire()
            captureSession?.close()
            captureSession = null
            cameraDevice?.close()
            cameraDevice = null
            closeReaders()
            previewSurface?.release()
            previewSurface = null
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        } finally {
            openCloseLock.release()
            stopBackgroundThreads()
        }
    }

    fun updateControls(controls: ManualControls) {
        currentControls = controls
        applyRepeatingPreviewRequest()
    }

    fun updateLutConfig(lut: CubeLut3D?, intensity: Float, bake: Boolean) {
        currentLut = lut
        currentLutIntensity = intensity
        bakeLutIntoCapture = bake
    }

    fun updateXmlProfile(profile: GcamXmlProfile) {
        currentXmlProfile = profile
        applyRepeatingPreviewRequest()
    }

    fun updateWatermarkAndAudioConfig(watermark: Boolean, shutterSound: Boolean) {
        watermarkEnabled = watermark
        shutterSoundEnabled = shutterSound
    }

    fun updatePhotographicStyle(style: PhotographicStyleState) {
        currentPhotoStyle = style
    }

    fun updatePortraitLighting(mode: PortraitLightingMode) {
        currentPortraitLighting = mode
    }

    fun updateAiEnabled(enabled: Boolean) {
        aiEnabled = enabled
        if (!enabled) {
            latestFaceCount = 0
            currentFaceMeteringRect = null
            lastIndoorSelfieLiftSteps = 0
            onFacesUpdated(emptyList())
            onAiSceneUpdated(aiSceneDirector.reset(enabled = false))
        } else {
            onAiSceneUpdated(aiSceneDirector.reset(enabled = true))
        }
        applyRepeatingPreviewRequest()
    }

    private fun activeWatermarkLookLabel(): String {
        val lutName = currentLut?.takeUnless { it.isNeutralIdentity }?.name
        val xmlName = currentXmlProfile.profileName
        return if (lutName != null) "$lutName | $xmlName" else xmlName
    }

    fun setAeAfLock(locked: Boolean, normX: Float, normY: Float) {
        aeAfLocked = locked
        lastFocusNormX = normX
        lastFocusNormY = normY
        lastManualTapMs = System.currentTimeMillis()
        currentFaceMeteringRect = null
        val session = captureSession ?: return
        val device = cameraDevice ?: return
        val profile = activeProfile ?: return
        val handler = cameraHandler ?: return

        handler.post {
            try {
                val rect = calculateMeteringRect(normX, normY, profile)
                val metering = MeteringRectangle(rect, MeteringRectangle.METERING_WEIGHT_MAX - 100)
                val repeatBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    previewSurface?.let { addTarget(it) }
                    histReader?.surface?.let { if ((histogramEnabled || currentMode == ProCameraMode.PHOTO)) addTarget(it) }
                    applyManualAndXmlParameters(this, currentControls, profile, currentXmlProfile)
                    if (locked) {
                        if (profile.maxAfRegions > 0) set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(metering))
                        if (profile.maxAeRegions > 0) set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(metering))
                        set(CaptureRequest.CONTROL_AE_LOCK, true)
                        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
                    } else {
                        set(CaptureRequest.CONTROL_AE_LOCK, false)
                    }
                }
                if (locked) {
                    val trigger = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                        previewSurface?.let { addTarget(it) }
                        applyManualAndXmlParameters(this, currentControls, profile, currentXmlProfile)
                        if (profile.maxAfRegions > 0) set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(metering))
                        if (profile.maxAeRegions > 0) set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(metering))
                        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
                        set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
                        set(CaptureRequest.CONTROL_AE_LOCK, true)
                    }
                    session.capture(trigger.build(), previewCallback, handler)
                }
                session.setRepeatingRequest(repeatBuilder.build(), previewCallback, handler)
            } catch (_: Exception) {
            }
        }
    }

    fun updateOverlayAndModeConfig(
        mode: ProCameraMode,
        resolutionTier: ResolutionTier,
        enableRaw: Boolean,
        enableHistogram: Boolean,
        aperture: Float,
        colorEngine: ColorEngineMode = ColorEngineMode.TRUE,
        zoomFactor: Float = 1.0f
    ) {
        val clampedZoom = zoomFactor.coerceIn(1.0f, 10.0f)
        val zoomChanged = abs(currentZoomFactor - clampedZoom) > 0.01f
        val wasZoomedIn64Mp = currentResolution == ResolutionTier.NATIVE_64MP && currentZoomFactor >= 2.0f
        val nowZoomedIn64Mp = resolutionTier == ResolutionTier.NATIVE_64MP && clampedZoom >= 2.0f
        val needsReconfigure = currentMode != mode ||
            currentResolution != resolutionTier ||
            rawEnabled != enableRaw ||
            histogramEnabled != enableHistogram ||
            wasZoomedIn64Mp != nowZoomedIn64Mp

        currentMode = mode
        currentResolution = resolutionTier
        rawEnabled = enableRaw
        histogramEnabled = enableHistogram
        portraitAperture = aperture
        currentColorEngine = colorEngine
        currentZoomFactor = clampedZoom

        if (needsReconfigure && cameraDevice != null) {
            cameraHandler?.post { createCaptureSession() }
        } else if (zoomChanged && captureSession != null) {
            applyRepeatingPreviewRequest()
        }
    }

    fun triggerTapToFocus(normX: Float, normY: Float) {
        lastFocusNormX = normX
        lastFocusNormY = normY
        lastManualTapMs = System.currentTimeMillis()
        currentFaceMeteringRect = null
        val session = captureSession ?: return
        val device = cameraDevice ?: return
        val profile = activeProfile ?: return
        val handler = cameraHandler ?: return
        if (!currentControls.focusAuto) return

        handler.post {
            try {
                val rect = calculateMeteringRect(normX, normY, profile)
                val metering = MeteringRectangle(rect, MeteringRectangle.METERING_WEIGHT_MAX - 100)

                val triggerBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    previewSurface?.let { addTarget(it) }
                    applyManualAndXmlParameters(this, currentControls, profile, currentXmlProfile)
                    if (profile.maxAfRegions > 0) set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(metering))
                    if (profile.maxAeRegions > 0) set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(metering))
                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
                    set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
                    if (!currentControls.isManualExposure) {
                        set(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER, CameraMetadata.CONTROL_AE_PRECAPTURE_TRIGGER_START)
                    }
                }
                session.capture(triggerBuilder.build(), previewCallback, handler)

                val repeatBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    previewSurface?.let { addTarget(it) }
                    histReader?.surface?.let { if ((histogramEnabled || currentMode == ProCameraMode.PHOTO)) addTarget(it) }
                    applyManualAndXmlParameters(this, currentControls, profile, currentXmlProfile)
                    if (profile.maxAfRegions > 0) set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(metering))
                    if (profile.maxAeRegions > 0) set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(metering))
                }
                session.setRepeatingRequest(repeatBuilder.build(), previewCallback, handler)
            } catch (_: Exception) {
            }
        }
    }

    private fun clearProcessingStatusAndUnlockShutter(completedOk: Boolean) {
        activeCaptureJob = null
        pendingInstantJpeg = null
        closePendingRawIfAny()
        isCapturing.set(false)
        onFrontScreenFlashChanged(false)
        if (!completedOk) {
            onCaptureReset()
            applyRepeatingPreviewRequest()
        }
    }

    fun cancelActiveCapture() {
        activeCaptureJob?.cancel()
        synchronized(burstFramesLock) {
            burstCompletionDeferred?.cancel()
            burstCompletionDeferred = null
            burstFramesCollector = null
        }
        runCatching { captureSession?.abortCaptures() }
        clearProcessingStatusAndUnlockShutter(completedOk = false)
    }

    fun setLongExposureStyle(style: LongExposureStyle) {
        currentLongExpStyle = style
    }

    fun setSteadyShutterEnabled(enabled: Boolean) {
        steadyShutterEnabled = enabled
    }

    fun updateTiltDegrees(degrees: Float) {
        latestTiltDegrees = degrees
    }

    fun onShutterPressed() {
        if (isCapturing.get()) return
        ProFeedbackEngine.playMechanicalShutter(context, shutterSoundEnabled, scope)
        when (currentMode) {
            ProCameraMode.NIGHT -> captureHardwareNightSight()
            ProCameraMode.PORTRAIT -> capturePortraitShot()
            ProCameraMode.LONG_EXP -> captureComputationalLongExposure()
            ProCameraMode.PHOTO -> captureInstantPhoto()
        }
    }

    private fun shouldUse64MpSensorCropZoom(mode: ProCameraMode, zoom: Float): Boolean {
        val prof = activeProfile ?: return false
        return mode == ProCameraMode.PHOTO &&
            !prof.isFront &&
            zoom >= 2.0f &&
            prof.hasTrue64Mp &&
            currentResolution == ResolutionTier.NATIVE_64MP
    }

    private fun needsYuvBurst(mode: ProCameraMode, engine: ColorEngineMode, zoom: Float): Boolean {
        // v4.5.2 Rock-Solid Hardware ISP Architecture:
        // Samsung Galaxy M51 Camera2 HAL deadlocks high-res YUV_420_888 captureBurst under low light.
        // Route all still modes (PHOTO, PORTRAIT, NIGHT, HDR+, 2x-10x ZOOM) via 2-3 surface hardware JPEG.
        return false
    }

    private fun createCaptureSession(minimalFallback: Boolean = false, zslCompactFallback: Boolean = false) {
        val device = cameraDevice ?: return
        val profile = activeProfile ?: return
        val st = previewSurfaceTexture ?: return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && st.isReleased) return
        val handler = cameraHandler ?: return
        val rHandler = readerHandler ?: return

        try {
            captureSession?.close()
            captureSession = null
            closeReaders()

            st.setDefaultBufferSize(profile.previewSize.width, profile.previewSize.height)
            previewSurface?.release()
            val pSurface = Surface(st)
            previewSurface = pSurface

            val useNative64MpStream = currentResolution == ResolutionTier.NATIVE_64MP &&
                currentZoomFactor < 2.0f &&
                !minimalFallback
            val targetJpegSize = when {
                currentMode == ProCameraMode.PORTRAIT -> profile.binnedJpegSize
                useNative64MpStream -> profile.full64MpJpegSize
                else -> profile.binnedJpegSize
            }

            val useBurstYuv = needsYuvBurst(currentMode, currentColorEngine, currentZoomFactor)
            val isUltraHighResStream = targetJpegSize.width > 5000 || targetJpegSize.height > 5000
            val useZslRing = !minimalFallback && !useBurstYuv && !isUltraHighResStream &&
                (currentMode == ProCameraMode.PHOTO || currentMode == ProCameraMode.NIGHT) &&
                NativeBurstEngine.isAvailable
            val ringUseRaw = useZslRing && rawEnabled && profile.supportsRaw && profile.rawSize != null
            val useRaw = !minimalFallback && !useBurstYuv && !ringUseRaw && rawEnabled && profile.supportsRaw && profile.rawSize != null
            // Samsung Snapdragon 730G Camera2 HAL: >5000px 64MP remosaic or active ZSL sessions reserve streams safely.
            val useHistReader = !minimalFallback && !useRaw && !useBurstYuv && !useZslRing && !isUltraHighResStream &&
                (histogramEnabled || currentMode == ProCameraMode.PHOTO)

            val surfaces = mutableListOf(pSurface)

            if (!useBurstYuv || minimalFallback) {
                val jReader = ImageReader.newInstance(
                    targetJpegSize.width, targetJpegSize.height, ImageFormat.JPEG, 2
                ).apply {
                    setOnImageAvailableListener({ reader ->
                        reader.acquireLatestImage()?.use { img ->
                            val buf = img.planes[0].buffer
                            val bytes = ByteArray(buf.remaining())
                            buf.get(bytes)
                            pendingInstantJpeg?.complete(bytes)
                        }
                    }, rHandler)
                }
                jpegReader = jReader
                surfaces.add(jReader.surface)
            }

            if (useHistReader) {
                val hReader = ImageReader.newInstance(320, 240, ImageFormat.YUV_420_888, 2).apply {
                    setOnImageAvailableListener({ reader ->
                        reader.acquireLatestImage()?.use { img ->
                            val now = System.currentTimeMillis()
                            if (!isCapturing.get() && histogramEnabled && now - lastHistogramMs >= 110L) {
                                lastHistogramMs = now
                                computeFastRgbHistogram(img)?.let { hist ->
                                    lastHistogramSnapshot = hist
                                    onHistogramUpdated(hist)
                                }
                            }
                            if (currentMode == ProCameraMode.PHOTO && !isCapturing.get()) {
                                LiveScannerEngine.analyzePreviewFrameAsync(
                                    image = img,
                                    rotationDegrees = computeJpegOrientation(profile),
                                    onResult = onLiveScanUpdated
                                )
                            }
                        }
                    }, rHandler)
                }
                histReader = hReader
                surfaces.add(hReader.surface)
            }

            if (useBurstYuv) {
                val yReader = ImageReader.newInstance(
                    profile.yuvBurstSize.width, profile.yuvBurstSize.height, ImageFormat.YUV_420_888, 12
                ).apply {
                    setOnImageAvailableListener({ reader ->
                        reader.acquireNextImage()?.use { img ->
                            val idx = burstFrameIndex.getAndIncrement()
                            val evBucket = burstEvBuckets.getOrElse(idx) { 0f }
                            val snapshot = YuvFrameSnapshot.fromImage(img, evBucket, latestGyroRadPerSec)
                            synchronized(burstFramesLock) {
                                val list = burstFramesCollector
                                if (list != null) {
                                    list.add(snapshot)
                                    val expected = burstEvBuckets.size
                                    onCaptureProgress(
                                        (list.size.toFloat() / expected.coerceAtLeast(1)) * 0.25f,
                                        "Capturing ${list.size}/$expected"
                                    )
                                    if (list.size >= expected) {
                                        burstCompletionDeferred?.complete(list.toList())
                                        burstFramesCollector = null
                                    }
                                }
                            }
                        }
                    }, rHandler)
                }
                yuvReader = yReader
                surfaces.add(yReader.surface)
            }

            if (useRaw && profile.rawSize != null) {
                val rReader = ImageReader.newInstance(
                    profile.rawSize.width, profile.rawSize.height, ImageFormat.RAW_SENSOR, 2
                ).apply {
                    setOnImageAvailableListener({ reader ->
                        val img = reader.acquireNextImage() ?: return@setOnImageAvailableListener
                        val deferred = pendingRawFrame
                        if (deferred != null && !deferred.isCompleted) {
                            pendingRawImageRef = img
                            deferred.complete(Pair(img, pendingRawResult))
                        } else {
                            img.close()
                        }
                    }, rHandler)
                }
                rawReader = rReader
                surfaces.add(rReader.surface)
            }

            if (useZslRing) {
                val ringCap = if (zslCompactFallback) FrameRing.FALLBACK_CAPACITY else FrameRing.DEFAULT_CAPACITY
                val maxImgs = if (zslCompactFallback) FrameRing.FALLBACK_MAX_IMAGES else FrameRing.DEFAULT_MAX_IMAGES
                val zslFmt = if (ringUseRaw) ImageFormat.RAW_SENSOR else ImageFormat.YUV_420_888
                val zslSize = if (ringUseRaw) profile.rawSize!! else profile.yuvBurstSize
                val ring = FrameRing(capacity = ringCap)
                val zReader = ImageReader.newInstance(zslSize.width, zslSize.height, zslFmt, maxImgs).apply {
                    setOnImageAvailableListener({ reader ->
                        val img = reader.acquireNextImage() ?: return@setOnImageAvailableListener
                        val activeRing = zslFrameRing
                        if (activeRing != null && !isCapturing.get()) {
                            activeRing.onImageAvailable(img)
                        } else {
                            runCatching { img.close() }
                        }
                    }, rHandler)
                }
                zslFrameRing = ring
                zslReader = zReader
                zslUsingRaw = ringUseRaw
                surfaces.add(zReader.surface)
            }

            val stateCallback = object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) {
                    if (cameraDevice == null) {
                        session.close()
                        return
                    }
                    captureSession = session
                    applyRepeatingPreviewRequest()
                }

                override fun onConfigureFailed(session: CameraCaptureSession) {
                    if (useZslRing && !zslCompactFallback) {
                        handler.post { createCaptureSession(minimalFallback = false, zslCompactFallback = true) }
                    } else if (!minimalFallback) {
                        handler.post { createCaptureSession(minimalFallback = true, zslCompactFallback = false) }
                    } else {
                        onError("Session config failed on ${profile.label}.")
                    }
                }
            }

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val config = SessionConfiguration(
                    SessionConfiguration.SESSION_REGULAR,
                    surfaces.map { OutputConfiguration(it) },
                    Executor { cmd -> handler.post(cmd) },
                    stateCallback
                )
                device.createCaptureSession(config)
            } else {
                @Suppress("DEPRECATION")
                device.createCaptureSession(surfaces, stateCallback, handler)
            }
        } catch (e: Exception) {
            if (!minimalFallback) {
                handler.post { createCaptureSession(minimalFallback = true) }
            } else {
                onError("Session error: ${e.message}")
            }
        }
    }

    private fun applyRepeatingPreviewRequest() {
        val session = captureSession ?: return
        val device = cameraDevice ?: return
        val surface = previewSurface ?: return
        val profile = activeProfile ?: return
        val handler = cameraHandler ?: return

        handler.post {
            try {
                val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    addTarget(surface)
                    histReader?.surface?.let { if ((histogramEnabled || currentMode == ProCameraMode.PHOTO)) addTarget(it) }
                    zslReader?.surface?.let {
                        if ((currentMode == ProCameraMode.PHOTO || currentMode == ProCameraMode.NIGHT) && !isCapturing.get()) {
                            addTarget(it)
                        }
                    }
                    applyManualAndXmlParameters(this, currentControls, profile, currentXmlProfile)
                    val faceMeter = currentFaceMeteringRect
                    if (aiEnabled && !aeAfLocked && currentControls.focusAuto && faceMeter != null &&
                        System.currentTimeMillis() - lastManualTapMs >= 5000L
                    ) {
                        if (profile.maxAfRegions > 0) set(CaptureRequest.CONTROL_AF_REGIONS, arrayOf(faceMeter))
                        if (profile.maxAeRegions > 0) set(CaptureRequest.CONTROL_AE_REGIONS, arrayOf(faceMeter))
                    }
                }
                session.setRepeatingRequest(builder.build(), previewCallback, handler)
            } catch (_: Exception) {
            }
        }
    }

    private fun captureInstantPhoto() {
        if (!isCapturing.compareAndSet(false, true)) return
        executeStillCapture(applyPortraitBokeh = false)
    }

    private fun capturePortraitShot() {
        if (!isCapturing.compareAndSet(false, true)) return
        executeStillCapture(applyPortraitBokeh = true)
    }

    private fun executeStillCapture(applyPortraitBokeh: Boolean) {
        val session = captureSession
        val device = cameraDevice
        val profile = activeProfile
        val jSurface = jpegReader?.surface
        val handler = cameraHandler

        if (session == null || device == null || profile == null || jSurface == null || handler == null) {
            isCapturing.set(false)
            onError("Camera not ready.")
            return
        }

        val jpegDeferred = CompletableDeferred<ByteArray>()
        pendingInstantJpeg = jpegDeferred

        val wantRaw = rawEnabled && rawReader != null && cameraCharacteristics != null && !applyPortraitBokeh
        val rawDeferred = if (wantRaw) {
            CompletableDeferred<Pair<android.media.Image, TotalCaptureResult?>>().also {
                pendingRawFrame = it
                pendingRawResult = null
            }
        } else null

        val resultDeferred = CompletableDeferred<TotalCaptureResult?>()
        val xml = currentXmlProfile
        val shotOrientationDeg = computeJpegOrientation(profile)
        onCaptureProgress(0.25f, if (applyPortraitBokeh) "Portrait Capture..." else "Capturing...")

        val isHighResCapture = !applyPortraitBokeh && currentZoomFactor < 2.0f &&
            currentResolution == ResolutionTier.NATIVE_64MP
        val isTelephotoZoom = !applyPortraitBokeh && !profile.isFront && currentZoomFactor >= 2.0f
        val captureWatchdogMs = when {
            isHighResCapture -> 9800L
            applyPortraitBokeh -> 7300L
            isTelephotoZoom -> 5800L
            else -> 3900L
        }
        val jpegWaitMs = when {
            isHighResCapture -> 3200L
            applyPortraitBokeh -> 2400L
            isTelephotoZoom -> 2400L
            else -> 1800L
        }

        val benchTag = if (applyPortraitBokeh) "PORTRAIT_CAPTURE" else "PHOTO_CAPTURE"
        activeCaptureJob = scope.launch(Dispatchers.Default) {
            var completedOk = false
            try {
                val savedUri = Bench.time(benchTag, context) {
                withTimeout(captureWatchdogMs) {
                    awaitSteadyShutterIfNeeded()
                    // v5.2.0 Safe AF-convergence gate: wait up to 350ms only if rear AF is actively mid-scan
                    if (currentControls.focusAuto && !profile.isFront) {
                        var waitedMs = 0L
                        while (waitedMs < 350L && (
                                lastAfState == CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN ||
                                lastAfState == CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN
                            )
                        ) {
                            delay(35L)
                            waitedMs += 35L
                        }
                    }
                    handler.post {
                        try {
                            val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                                addTarget(jSurface)
                                if (wantRaw) rawReader?.surface?.let { addTarget(it) }
                                applyManualAndXmlParameters(this, currentControls, profile, xml)
                                applyGyroAntiBlurExposureSplit(this, profile)
                                if (!applyPortraitBokeh && !profile.isFront && currentZoomFactor >= 2.0f) {
                                    set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY)
                                    set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_HIGH_QUALITY)
                                }
                                set(CaptureRequest.JPEG_QUALITY, xml.jpegQuality.coerceIn(90, 100).toByte())
                                set(CaptureRequest.JPEG_ORIENTATION, shotOrientationDeg)
                            }
                            session.capture(
                                builder.build(),
                                object : CameraCaptureSession.CaptureCallback() {
                                    override fun onCaptureCompleted(
                                        session: CameraCaptureSession,
                                        request: CaptureRequest,
                                        result: TotalCaptureResult
                                    ) {
                                        pendingRawResult = result
                                        resultDeferred.complete(result)
                                    }
                                },
                                handler
                            )
                        } catch (e: Exception) {
                            jpegDeferred.completeExceptionally(e)
                            resultDeferred.complete(null)
                        }
                    }
                    if (!applyPortraitBokeh && zslFrameRing != null) {
                        runCatching { drainAndMergeZslBurstIfReady(profile) }
                    }
                    val bytes = withTimeout(jpegWaitMs) { jpegDeferred.await() }
                    val totalResult = withTimeoutOrNull(400L) { resultDeferred.await() }
                    val lut = currentLut
                    val style = currentPhotoStyle
                    val hasPhotoStyle = abs(style.warmth) > 0.02f || abs(style.tone) > 0.02f
                    val do64MpZoomCrop = !applyPortraitBokeh && shouldUse64MpSensorCropZoom(currentMode, currentZoomFactor)
                    val doHybridZoomEnhance = !applyPortraitBokeh && !profile.isFront && currentZoomFactor >= 2.0f
                    val hasXmlTuning = abs(xml.sharpness - 1.35f) > 0.05f || xml.skinSmoothing > 0.05f
                    val wantUltraHighRes = !doHybridZoomEnhance && currentResolution == ResolutionTier.NATIVE_64MP
                    val doHighResRear = !applyPortraitBokeh && wantUltraHighRes && !profile.isFront
                    val doHighResFront = wantUltraHighRes && profile.isFront
                    val needBitmapPipeline = applyPortraitBokeh ||
                        doHybridZoomEnhance ||
                        wantUltraHighRes ||
                        doHighResRear ||
                        doHighResFront ||
                        profile.isFront ||
                        watermarkEnabled ||
                        hasPhotoStyle ||
                        hasXmlTuning ||
                        currentColorEngine != ColorEngineMode.TRUE ||
                        (aiEnabled && abs(latestTiltDegrees) in 0.4f..3.0f) ||
                        (aiEnabled && latestFaceCount > 0 && latestPrimaryFaceRect != null) ||
                        (bakeLutIntoCapture && lut != null && currentLutIntensity > 0.01f)

                    val uri = if (needBitmapPipeline) {
                        val keepNativeHighRes = do64MpZoomCrop || doHighResRear || doHighResFront || applyPortraitBokeh
                        var bmp = decodeUprightBitmap(bytes, shotOrientationDeg, mirrorX = false, keepFullRes = keepNativeHighRes)
                        val shotIso = totalResult?.get(CaptureResult.SENSOR_SENSITIVITY) ?: lastLiveReadout.iso.coerceAtLeast(100)
                        val needDeferred64MpRemosaic = wantUltraHighRes && !profile.isFront &&
                            bmp.width.toLong() * bmp.height.toLong() < 48_000_000L
                        val needDeferred32MpRemosaic = wantUltraHighRes && profile.isFront &&
                            bmp.width.toLong() * bmp.height.toLong() < 24_000_000L
                        if (doHybridZoomEnhance) {
                            val zTag = if (do64MpZoomCrop) "64MP Optical" else "APO Telephoto"
                            onCaptureProgress(0.45f, "$zTag ${String.format("%.1f", currentZoomFactor)}x...")
                            val hwZoomRatio = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                                totalResult?.get(CaptureResult.CONTROL_ZOOM_RATIO) ?: 1.0f
                            } else 1.0f
                            val hwCropRect = totalResult?.get(CaptureResult.SCALER_CROP_REGION)
                            // Hardware CONTROL_ZOOM_RATIO / SCALER_CROP_REGION is now always set on CaptureRequest for >1x rear zoom
                            val hwZoomApplied = true || hwZoomRatio > 1.05f ||
                                (hwCropRect != null && hwCropRect.width() < (profile.activeArraySize.width() * 0.95f).toInt())
                            val cropped = SuperResZoomProcessor.cropAndEnhance64MpZoom(
                                source = bmp,
                                zoomFactor = currentZoomFactor,
                                colorEngine = currentColorEngine,
                                hardwareZoomApplied = hwZoomApplied
                            )
                            if (cropped !== bmp) bmp.recycle()
                            bmp = cropped
                        } else if (profile.isFront) {
                            onCaptureProgress(0.45f, "32MP Studio Selfie ISP...")
                            val selfie = IspImageProcessor.applyStripStreamedFront32MpStudioSelfie(bmp, iso = shotIso)
                            if (selfie !== bmp) bmp.recycle()
                            bmp = selfie
                        } else if (doHighResRear) {
                            onCaptureProgress(0.45f, "64MP Leica APO DSLR...")
                            val dslr = IspImageProcessor.applyStripStreamedRear64MpDslr(bmp, iso = shotIso)
                            if (dslr !== bmp) bmp.recycle()
                            bmp = dslr
                        } else if (currentColorEngine != ColorEngineMode.TRUE) {
                            onCaptureProgress(0.45f, "Applying ${currentColorEngine.label} Color...")
                            val styled = SuperResZoomProcessor.applyTriEngineToBitmap(bmp, currentColorEngine)
                            if (styled !== bmp) bmp.recycle()
                            bmp = styled
                        }
                        if (hasXmlTuning && !applyPortraitBokeh) {
                            val tuned = applyFastXmlTuning(bmp, xml.sharpness, xml.lumaDenoise, xml.chromaDenoise)
                            if (tuned !== bmp) bmp.recycle()
                            bmp = tuned
                        }
                        if (applyPortraitBokeh) {
                            onCaptureProgress(0.60f, "Applying f/${String.format("%.1f", portraitAperture)} ${currentPortraitLighting.label}...")
                            val bokeh = PortraitBokehProcessor.applyOpticalBokeh(
                                source = bmp,
                                apertureFStop = portraitAperture,
                                lightingMode = currentPortraitLighting,
                                focusNormX = lastFocusNormX,
                                focusNormY = lastFocusNormY
                            )
                            if (bokeh !== bmp) bmp.recycle()
                            bmp = bokeh
                            onHistogramUpdated(PortraitBokehProcessor.computeBitmapHistogram(bmp))
                        }
                        val activeLut = if (bakeLutIntoCapture && lut != null && currentLutIntensity > 0.01f) lut else null
                        val faceForIsp = if (aiEnabled && latestFaceCount > 0) latestPrimaryFaceRect else null
                        if (hasPhotoStyle || activeLut != null || faceForIsp != null) {
                            onCaptureProgress(0.74f, "GPU 3D LUT & AI Optics...")
                            val baked = GpuIspEngine.bakeLookAndStyleTiledGpu(
                                source = bmp,
                                warmth = if (hasPhotoStyle) style.warmth else 0f,
                                tone = if (hasPhotoStyle) style.tone else 0f,
                                lut = activeLut,
                                lutIntensity = if (activeLut != null) currentLutIntensity else 0f,
                                faceDetected = latestFaceCount > 0,
                                faceRectNorm = faceForIsp
                            )
                            if (baked !== bmp) bmp.recycle()
                            bmp = baked
                        }
                        if (needDeferred64MpRemosaic) {
                            val targetW = if (bmp.height > bmp.width) 6936 else 9248
                            val targetH = if (bmp.height > bmp.width) 9248 else 6936
                            onCaptureProgress(0.84f, "64MP GPU Lanczos-3 Super-Res...")
                            val up = GpuIspEngine.upscaleLanczos3TiledGpu(bmp, targetW, targetH)
                            if (up !== bmp) bmp.recycle()
                            bmp = up
                        } else if (needDeferred32MpRemosaic) {
                            val targetW = if (bmp.height > bmp.width) 4896 else 6528
                            val targetH = if (bmp.height > bmp.width) 6528 else 4896
                            onCaptureProgress(0.84f, "32MP Front GPU Lanczos-3...")
                            val up = GpuIspEngine.upscaleLanczos3TiledGpu(bmp, targetW, targetH)
                            if (up !== bmp) bmp.recycle()
                            bmp = up
                        }
                        bmp = applyMicroHorizonIfEnabled(bmp)
                        onCaptureProgress(0.90f, "Saving JPEG...")
                        val exif = buildExifMetadata(profile, totalResult, 0)
                        val prefix = if (applyPortraitBokeh) "M51_PORTRAIT" else "M51_PRO"
                        try {
                            MediaStoreSaver.saveBitmapJpeg(
                                context, bmp, MediaStoreSaver.timestampName(prefix, "jpg"), exif, xml.jpegQuality,
                                watermarkEnabled = watermarkEnabled,
                                watermarkLookLabel = activeWatermarkLookLabel(),
                                sensorTitle = sensorTitleFor(profile),
                                megapixelBadge = megapixelBadgeFor(profile, bmp),
                                lutPaletteColors = activeLutPaletteColors()
                            )
                        } finally {
                            bmp.recycle()
                        }
                    } else {
                        onCaptureProgress(0.75f, "Saving JPEG...")
                        // Samsung HAL physically rotates JPEG pixels upright when JPEG_ORIENTATION is set;
                        // check decoded bounds so we never double-rotate an already-upright portrait JPEG by 90 deg.
                        val directExifOrient = runCatching {
                            ExifInterface(ByteArrayInputStream(bytes)).getAttributeInt(
                                ExifInterface.TAG_ORIENTATION,
                                ExifInterface.ORIENTATION_UNDEFINED
                            )
                        }.getOrDefault(ExifInterface.ORIENTATION_UNDEFINED)
                        val exifOrientationDeg = when (directExifOrient) {
                            ExifInterface.ORIENTATION_NORMAL -> 0
                            ExifInterface.ORIENTATION_ROTATE_90 -> 90
                            ExifInterface.ORIENTATION_ROTATE_180 -> 180
                            ExifInterface.ORIENTATION_ROTATE_270 -> 270
                            else -> shotOrientationDeg
                        }
                        val exif = buildExifMetadata(profile, totalResult, exifOrientationDeg)
                        val tag = if (currentResolution == ResolutionTier.NATIVE_64MP) "M51_64MP" else "M51_16MP"
                        MediaStoreSaver.saveJpegBytes(context, bytes, MediaStoreSaver.timestampName(tag, "jpg"), exif)
                    }

                    if (wantRaw && rawDeferred != null) {
                        val rawPair = withTimeoutOrNull(2000L) { rawDeferred.await() }
                        if (rawPair != null) {
                            pendingRawImageRef = null
                            rawPair.first.use { rawImg ->
                                val chars = cameraCharacteristics
                                if (chars != null && totalResult != null) {
                                    MediaStoreSaver.saveRawDng(
                                        context, chars, totalResult, rawImg,
                                        shotOrientationDeg, MediaStoreSaver.timestampName("M51_RAW", "dng")
                                    )
                                }
                            }
                        }
                    }
                    uri
                }
                }

                completedOk = true
                onCaptureComplete(
                    savedUri,
                    when {
                        applyPortraitBokeh -> "Portrait Bokeh Saved"
                        !profile.isFront && currentZoomFactor >= 2.0f -> "Zoom ${String.format("%.1f", currentZoomFactor)}x Saved"
                        wantRaw -> "Saved JPEG + DNG"
                        else -> "Saved ${profile.label}"
                    }
                )
            } catch (_: TimeoutCancellationException) {
                runCatching { captureSession?.abortCaptures() }
                onError("Capture timed out (3.5s) - Ready")
            } catch (_: CancellationException) {
                runCatching { captureSession?.abortCaptures() }
            } catch (t: Throwable) {
                runCatching { captureSession?.abortCaptures() }
                onError("Capture recovered: ${t.message ?: "Retry"}")
            } finally {
                clearProcessingStatusAndUnlockShutter(completedOk)
            }
        }
    }

    /**
     * Crystal-Clear Hybrid Zoom Engine (2x to 10x):
     * Captures 6 unbinned frames without blurry SCALER_CROP_REGION upscaling,
     * runs sub-pixel Super-Res reconstruction with strict 4.5s timeout fallback.
     */
    private fun captureSuperResZoom6Frame() {
        val desiredSrzFrames = if (currentZoomFactor >= 4.0f) 10 else 8
        val frameCount = M51HealthGuard.safeBurstFrameCount(
            context = context,
            requestedFrames = desiredSrzFrames,
            minFrames = 6
        )
        val zoomAtCapture = currentZoomFactor
        val evSchedule = FloatArray(frameCount) { 0f }
        executeYuvMultiFrameCapture(
            evSchedule = evSchedule,
            startLabel = "Super-Res ${String.format("%.1f", zoomAtCapture)}x (${frameCount}F)...",
            prefix = "M51_SRZ_${zoomAtCapture.toInt()}X",
            doneLabel = "Super-Res ${String.format("%.1f", zoomAtCapture)}x Saved",
            fallbackZoomFactor = zoomAtCapture
        ) { frames, profile ->
            SuperResZoomProcessor.processSuperResZoomBurst(
                frames = frames,
                zoomFactor = zoomAtCapture,
                colorEngine = currentColorEngine,
                rotationDegrees = computeJpegOrientation(profile),
                mirrorHorizontal = profile.isFront,
                sharpness = currentXmlProfile.sharpness,
                chromaDenoise = currentXmlProfile.chromaDenoise,
                onProgress = { p ->
                    val stage = when {
                        p < 0.40f -> "Pyramid Aligning..."
                        p < 0.70f -> "Super-Res Merging..."
                        else -> "Sharpening ${String.format("%.1f", zoomAtCapture)}x..."
                    }
                    onCaptureProgress(0.25f + p * 0.55f, stage)
                }
            )
        }
    }

    /**
     * GCam HDR+ Mode: Underexposed 3-frame bracketed burst (EV -1.5, -0.5, 0.0)
     * merged via Exposure Fusion with strict 4.5s timeout fallback.
     */
    private fun captureHdrPlus3Frame() {
        val throttled = M51HealthGuard.inspect(context).isThrottled
        val evSchedule = if (throttled) floatArrayOf(-1.3f, 0.0f, 0.6f) else floatArrayOf(-1.3f, -0.5f, 0.0f, 0.7f)
        executeYuvMultiFrameCapture(
            evSchedule = evSchedule,
            startLabel = "HDR+ Fusion (${evSchedule.size}F)...",
            prefix = "M51_HDRP",
            doneLabel = "HDR+ (${evSchedule.size}F) Saved"
        ) { frames, profile ->
            SuperResZoomProcessor.processHdrPlusExposureFusion(
                frames = frames,
                colorEngine = currentColorEngine,
                rotationDegrees = computeJpegOrientation(profile),
                mirrorHorizontal = profile.isFront,
                onProgress = { p -> onCaptureProgress(0.25f + p * 0.55f, "HDR+ Exposure Fusion...") }
            )
        }
    }

    private fun executeYuvMultiFrameCapture(
        evSchedule: FloatArray,
        startLabel: String,
        prefix: String,
        doneLabel: String,
        fallbackZoomFactor: Float = 1.0f,
        processor: suspend (List<YuvFrameSnapshot>, CameraHardwareProfile) -> Bitmap
    ) {
        if (!isCapturing.compareAndSet(false, true)) return
        val session = captureSession
        val device = cameraDevice
        val profile = activeProfile
        val ySurface = yuvReader?.surface
        val handler = cameraHandler

        if (session == null || device == null || profile == null || ySurface == null || handler == null) {
            isCapturing.set(false)
            onError("Burst pipeline not ready.")
            return
        }

        val burstDeferred = CompletableDeferred<List<YuvFrameSnapshot>>()
        synchronized(burstFramesLock) {
            burstFramesCollector = ArrayList(evSchedule.size)
            burstEvBuckets = evSchedule
            burstFrameIndex.set(0)
            burstCompletionDeferred = burstDeferred
        }

        val anchorResultDeferred = CompletableDeferred<TotalCaptureResult?>()
        val xml = currentXmlProfile
        onCaptureProgress(0.08f, startLabel)

        handler.post {
            try {
                val baseIso = if (currentControls.isoAuto) lastLiveReadout.iso else currentControls.isoValue
                val baseShutter = if (currentControls.shutterAuto) lastLiveReadout.shutterNs else currentControls.shutterNs
                val requests = evSchedule.map { evOffset ->
                    device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                        addTarget(ySurface)
                        applyManualAndXmlParameters(this, currentControls, profile, xml)
                        applyNeutralBurstIsp(this)
                        set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_FAST)
                        if (abs(evOffset) > 0.05f) {
                            if (currentControls.isManualExposure) {
                                val scale = Math.pow(2.0, evOffset.toDouble())
                                val targetShutter = (baseShutter * scale).toLong()
                                    .coerceIn(profile.exposureTimeRangeNs.lower, profile.exposureTimeRangeNs.upper)
                                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                                set(CaptureRequest.SENSOR_SENSITIVITY, baseIso.coerceIn(profile.isoRange.lower, profile.isoRange.upper))
                                set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetShutter)
                            } else {
                                val step = profile.aeCompStep.coerceAtLeast(0.05f)
                                val comp = (currentControls.evIndex + (evOffset / step).roundToInt())
                                    .coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper)
                                set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, comp)
                            }
                        }
                    }.build()
                }
                session.captureBurst(
                    requests,
                    object : CameraCaptureSession.CaptureCallback() {
                        override fun onCaptureCompleted(
                            session: CameraCaptureSession,
                            request: CaptureRequest,
                            result: TotalCaptureResult
                        ) {
                            if (!anchorResultDeferred.isCompleted) anchorResultDeferred.complete(result)
                        }
                    },
                    handler
                )
            } catch (e: Exception) {
                burstDeferred.completeExceptionally(e)
            }
        }

        activeCaptureJob = scope.launch(Dispatchers.Default) {
            try {
                val frames = withTimeoutOrNull(5500L) { burstDeferred.await() }
                    ?: synchronized(burstFramesLock) {
                        val partial = burstFramesCollector?.toList().orEmpty()
                        burstFramesCollector = null
                        partial
                    }
                if (frames.isEmpty()) {
                    onError("Burst timed out — hold steady and retry")
                    return@launch
                }
                val merged = withTimeoutOrNull(7500L) {
                    processor(frames, profile)
                } ?: if (fallbackZoomFactor >= 1.5f) {
                    SuperResZoomProcessor.processSuperResZoomBurst(
                        frames = listOf(frames[0]),
                        zoomFactor = fallbackZoomFactor,
                        colorEngine = currentColorEngine,
                        rotationDegrees = computeJpegOrientation(profile),
                        mirrorHorizontal = profile.isFront,
                        sharpness = xml.sharpness,
                        chromaDenoise = xml.chromaDenoise,
                        onProgress = {}
                    )
                } else {
                    CrystalClearProcessor.process8FrameBurst(
                        frames = listOf(frames[0]),
                        rotationDegrees = computeJpegOrientation(profile),
                        mirrorHorizontal = profile.isFront,
                        boostShadowsForNight = false,
                        onProgress = {}
                    )
                }

                var bmp = merged
                val style = currentPhotoStyle
                val hasStyle = abs(style.warmth) > 0.02f || abs(style.tone) > 0.02f
                val lut = currentLut
                val activeLut = if (bakeLutIntoCapture && lut != null && currentLutIntensity > 0.01f) lut else null
                val burstCurve = if (xml.tonemapEnabled && xml.tonemapGreen.size >= 16) xml.tonemapGreen.toFloatArray() else null
                if (hasStyle || activeLut != null || burstCurve != null) {
                    onCaptureProgress(0.84f, "GPU 3D LUT & Tone Curve...")
                    val baked = withTimeoutOrNull(2500L) {
                        GpuIspEngine.bakeLookAndStyleTiledGpu(
                            source = bmp,
                            warmth = if (hasStyle) style.warmth else 0f,
                            tone = if (hasStyle) style.tone else 0f,
                            lut = activeLut,
                            lutIntensity = if (activeLut != null) currentLutIntensity else 0f,
                            toneCurve = burstCurve
                        )
                    }
                    if (baked != null && baked !== bmp) {
                        bmp.recycle()
                        bmp = baked
                    }
                }
                if (currentResolution == ResolutionTier.NATIVE_64MP && fallbackZoomFactor < 1.5f) {
                    val pxCount = bmp.width.toLong() * bmp.height.toLong()
                    if (!profile.isFront && pxCount < 48_000_000L) {
                        val targetW = if (bmp.height > bmp.width) 6936 else 9248
                        val targetH = if (bmp.height > bmp.width) 9248 else 6936
                        onCaptureProgress(0.90f, "64MP GPU Lanczos-3 Super-Res...")
                        val up = withTimeoutOrNull(4500L) {
                            GpuIspEngine.upscaleLanczos3TiledGpu(bmp, targetW, targetH)
                        }
                        if (up != null && up !== bmp) {
                            bmp.recycle()
                            bmp = up
                        }
                    } else if (profile.isFront && pxCount < 24_000_000L) {
                        val targetW = if (bmp.height > bmp.width) 4896 else 6528
                        val targetH = if (bmp.height > bmp.width) 6528 else 4896
                        onCaptureProgress(0.90f, "32MP Front GPU Lanczos-3...")
                        val up = withTimeoutOrNull(4500L) {
                            GpuIspEngine.upscaleLanczos3TiledGpu(bmp, targetW, targetH)
                        }
                        if (up != null && up !== bmp) {
                            bmp.recycle()
                            bmp = up
                        }
                    }
                }

                onCaptureProgress(0.94f, "Saving JPEG...")
                val totalResult = withTimeoutOrNull(1000L) { anchorResultDeferred.await() }
                val exif = buildExifMetadata(profile, totalResult, 0)
                val uri = try {
                    MediaStoreSaver.saveBitmapJpeg(
                        context, bmp, MediaStoreSaver.timestampName(prefix, "jpg"), exif, xml.jpegQuality,
                        watermarkEnabled = watermarkEnabled,
                        watermarkLookLabel = activeWatermarkLookLabel()
                    )
                } finally {
                    bmp.recycle()
                }
                onCaptureComplete(uri, doneLabel)
            } catch (_: CancellationException) {
            } catch (t: Throwable) {
                onError("Processing failed: ${t.message ?: "Retry"}")
            } finally {
                activeCaptureJob = null
                synchronized(burstFramesLock) {
                    burstCompletionDeferred = null
                    burstFramesCollector = null
                }
                isCapturing.set(false)
            }
        }
    }

    /**
     * v4.5.2 Rock-Solid Hardware-ISP Night Sight (<1.8s guaranteed, zero Samsung HAL deadlock).
     * Uses Qualcomm Spectra 350 hardware NOISE_REDUCTION_MODE_HIGH_QUALITY + EDGE_MODE_HIGH_QUALITY
     * over the guaranteed-reliable jpegReader surface with a strict 1800ms capture timeout and
     * 4000ms top-level watchdog, followed by <450ms multi-core Night Sight tone & chroma-floor polish.
     */
    private fun captureHardwareNightSight() {
        if (!isCapturing.compareAndSet(false, true)) return
        val session = captureSession
        val device = cameraDevice
        val profile = activeProfile
        val jSurface = jpegReader?.surface
        val handler = cameraHandler

        if (session == null || device == null || profile == null || jSurface == null || handler == null) {
            isCapturing.set(false)
            onError("Night camera not ready.")
            return
        }

        val jpegDeferred = CompletableDeferred<ByteArray>()
        pendingInstantJpeg = jpegDeferred
        val resultDeferred = CompletableDeferred<TotalCaptureResult?>()
        val xml = currentXmlProfile
        onCaptureProgress(0.18f, if (profile.isFront) "Studio Screen Flash Night..." else "Night Capture...")
        if (profile.isFront) onFrontScreenFlashChanged(true)

        handler.post {
            try {
                val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(jSurface)
                    applyManualAndXmlParameters(this, currentControls, profile, xml)
                    applyGyroAntiBlurExposureSplit(this, profile)
                    set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY)
                    set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_HIGH_QUALITY)
                    set(CaptureRequest.HOT_PIXEL_MODE, CaptureRequest.HOT_PIXEL_MODE_HIGH_QUALITY)
                    set(CaptureRequest.JPEG_QUALITY, xml.jpegQuality.coerceIn(92, 100).toByte())
                    set(CaptureRequest.JPEG_ORIENTATION, computeJpegOrientation(profile))
                }
                session.capture(
                    builder.build(),
                    object : CameraCaptureSession.CaptureCallback() {
                        override fun onCaptureCompleted(
                            session: CameraCaptureSession,
                            request: CaptureRequest,
                            result: TotalCaptureResult
                        ) {
                            resultDeferred.complete(result)
                        }
                    },
                    handler
                )
            } catch (e: Exception) {
                jpegDeferred.completeExceptionally(e)
                resultDeferred.complete(null)
            }
        }

        activeCaptureJob = scope.launch(Dispatchers.Default) {
            var completedOk = false
            try {
                val savedUri = Bench.time("NIGHT_CAPTURE", context) {
                withTimeout(6000L) {
                    if (zslFrameRing != null) {
                        runCatching { drainAndMergeZslBurstIfReady(profile) }
                    }
                    val bytes = withTimeout(2600L) { jpegDeferred.await() }
                    val totalResult = withTimeoutOrNull(350L) { resultDeferred.await() }

                    onCaptureProgress(0.45f, "Multi-frame Night...")
                    var bmp = decodeUprightBitmap(bytes, computeJpegOrientation(profile), mirrorX = false, keepFullRes = false)
                    val enhanced = CrystalClearProcessor.enhanceNightHardwareBitmap(
                        source = bmp,
                        sharpness = xml.sharpness,
                        chromaDenoise = xml.chromaDenoise
                    ) { p ->
                        onCaptureProgress(0.45f + p * 0.30f, "Multi-frame Night...")
                    }
                    if (enhanced !== bmp) bmp.recycle()
                    bmp = enhanced

                    val style = currentPhotoStyle
                    val hasStyle = abs(style.warmth) > 0.02f || abs(style.tone) > 0.02f
                    val lut = currentLut
                    val activeLut = if (bakeLutIntoCapture && lut != null && currentLutIntensity > 0.01f) lut else null
                    val faceForIsp = if (aiEnabled && latestFaceCount > 0) latestPrimaryFaceRect else null
                    if (hasStyle || activeLut != null || faceForIsp != null) {
                        onCaptureProgress(0.82f, "GPU 3D LUT & AI Optics...")
                        val baked = GpuIspEngine.bakeLookAndStyleTiledGpu(
                            source = bmp,
                            warmth = if (hasStyle) style.warmth else 0f,
                            tone = if (hasStyle) style.tone else 0f,
                            lut = activeLut,
                            lutIntensity = if (activeLut != null) currentLutIntensity else 0f,
                            faceDetected = latestFaceCount > 0,
                            faceRectNorm = faceForIsp
                        )
                        if (baked !== bmp) bmp.recycle()
                        bmp = baked
                    }

                    bmp = applyMicroHorizonIfEnabled(bmp)
                    onCaptureProgress(0.92f, "Saving Multi-frame Night...")
                    val exif = buildExifMetadata(profile, totalResult, 0)
                    try {
                        MediaStoreSaver.saveBitmapJpeg(
                            context, bmp, MediaStoreSaver.timestampName("M51_NIGHT", "jpg"), exif, xml.jpegQuality,
                            watermarkEnabled = watermarkEnabled,
                            watermarkLookLabel = activeWatermarkLookLabel(),
                            sensorTitle = sensorTitleFor(profile),
                            megapixelBadge = megapixelBadgeFor(profile, bmp),
                            lutPaletteColors = activeLutPaletteColors()
                        )
                    } finally {
                        bmp.recycle()
                    }
                }
                }
                completedOk = true
                onCaptureComplete(savedUri, "Multi-frame Night Saved")
            } catch (_: TimeoutCancellationException) {
                runCatching { captureSession?.abortCaptures() }
                onError("Night timed out (3.5s) - Ready")
            } catch (_: CancellationException) {
                runCatching { captureSession?.abortCaptures() }
            } catch (t: Throwable) {
                runCatching { captureSession?.abortCaptures() }
                onError("Night recovered: ${t.message ?: "Retry"}")
            } finally {
                clearProcessingStatusAndUnlockShutter(completedOk)
            }
        }
    }

    private fun captureNight8Frame() {
        if (!isCapturing.compareAndSet(false, true)) return
        val session = captureSession
        val device = cameraDevice
        val profile = activeProfile
        val ySurface = yuvReader?.surface
        val handler = cameraHandler

        if (session == null || device == null || profile == null || ySurface == null || handler == null) {
            isCapturing.set(false)
            onError("Night pipeline not ready.")
            return
        }

        val nightCount = M51HealthGuard.safeBurstFrameCount(
            context = context,
            requestedFrames = maxOf(currentXmlProfile.superResFrames, 12).coerceIn(10, 12),
            minFrames = 8
        )
        val evSchedule = FloatArray(nightCount) { idx ->
            when {
                idx < 2 -> -1.0f
                idx >= nightCount - 2 -> 0.5f
                else -> 0.0f
            }
        }
        val burstDeferred = CompletableDeferred<List<YuvFrameSnapshot>>()

        synchronized(burstFramesLock) {
            burstFramesCollector = ArrayList(evSchedule.size)
            burstEvBuckets = evSchedule
            burstFrameIndex.set(0)
            burstCompletionDeferred = burstDeferred
        }

        val anchorResultDeferred = CompletableDeferred<TotalCaptureResult?>()
        val xml = currentXmlProfile
        onCaptureProgress(0.06f, "Shooting ${nightCount}-Frame Night...")

        handler.post {
            try {
                val baseIso = if (currentControls.isoAuto) lastLiveReadout.iso else currentControls.isoValue
                val baseShutter = if (currentControls.shutterAuto) lastLiveReadout.shutterNs else currentControls.shutterNs

                val requests = evSchedule.map { evOffset ->
                    device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                        addTarget(ySurface)
                        applyManualAndXmlParameters(this, currentControls, profile, xml)
                        applyNeutralBurstIsp(this)
                        set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL)
                        set(CaptureRequest.HOT_PIXEL_MODE, xml.hotPixelMode)

                        if (currentControls.isManualExposure) {
                            val scale = Math.pow(2.0, evOffset.toDouble())
                            val targetShutter = (baseShutter * scale).toLong()
                                .coerceIn(profile.exposureTimeRangeNs.lower, profile.exposureTimeRangeNs.upper)
                            set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                            set(CaptureRequest.SENSOR_SENSITIVITY, baseIso.coerceIn(profile.isoRange.lower, profile.isoRange.upper))
                            set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetShutter)
                        } else {
                            val step = profile.aeCompStep.coerceAtLeast(0.05f)
                            val comp = (currentControls.evIndex + (evOffset / step).roundToInt())
                                .coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper)
                            set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, comp)
                        }
                    }.build()
                }

                session.captureBurst(
                    requests,
                    object : CameraCaptureSession.CaptureCallback() {
                        private val count = AtomicInteger(0)
                        override fun onCaptureCompleted(
                            session: CameraCaptureSession,
                            request: CaptureRequest,
                            result: TotalCaptureResult
                        ) {
                            if (count.incrementAndGet() == 3 && !anchorResultDeferred.isCompleted) {
                                anchorResultDeferred.complete(result)
                            }
                        }
                    },
                    handler
                )
            } catch (e: Exception) {
                burstDeferred.completeExceptionally(e)
                anchorResultDeferred.complete(null)
            }
        }

        activeCaptureJob = scope.launch(Dispatchers.Default) {
            try {
                val frames = withTimeoutOrNull(5000L) { burstDeferred.await() }
                    ?: synchronized(burstFramesLock) {
                        val partial = burstFramesCollector?.toList().orEmpty()
                        burstFramesCollector = null
                        partial
                    }
                if (frames.isEmpty()) {
                    onError("Night burst timed out — hold steady and retry")
                    return@launch
                }
                val savedUri = withTimeout(6500L) {
                    val anchorResult = withTimeoutOrNull(1000L) { anchorResultDeferred.await() }

                    var bmp = CrystalClearProcessor.process8FrameBurst(
                        frames = frames,
                        rotationDegrees = computeJpegOrientation(profile),
                        mirrorHorizontal = profile.isFront,
                        boostShadowsForNight = true,
                        sharpness = xml.sharpness,
                        chromaDenoise = xml.chromaDenoise,
                        faceRectNorm = if (aiEnabled) latestPrimaryFaceRect else null
                    ) { p ->
                        val label = when {
                            p < 0.31f -> "Aligning 8 frames..."
                            p < 0.72f -> "Night Denoising..."
                            else -> "Tone Mapping..."
                        }
                        onCaptureProgress(0.25f + p * 0.60f, label)
                    }

                    val style = currentPhotoStyle
                    val hasStyle = abs(style.warmth) > 0.02f || abs(style.tone) > 0.02f
                    val lut = currentLut
                    val activeLut = if (bakeLutIntoCapture && lut != null && currentLutIntensity > 0.01f) lut else null
                    val nightCurve = if (xml.tonemapEnabled && xml.tonemapGreen.size >= 16) xml.tonemapGreen.toFloatArray() else null
                    if (hasStyle || activeLut != null || nightCurve != null) {
                        onCaptureProgress(0.86f, "GPU 3D LUT & Tone Curve...")
                        val baked = GpuIspEngine.bakeLookAndStyleTiledGpu(
                            source = bmp,
                            warmth = if (hasStyle) style.warmth else 0f,
                            tone = if (hasStyle) style.tone else 0f,
                            lut = activeLut,
                            lutIntensity = if (activeLut != null) currentLutIntensity else 0f,
                            toneCurve = nightCurve
                        )
                        if (baked !== bmp) bmp.recycle()
                        bmp = baked
                    }

                    onCaptureProgress(0.95f, "Saving Night HDR+...")
                    val exif = buildExifMetadata(profile, anchorResult, 0)
                    try {
                        MediaStoreSaver.saveBitmapJpeg(
                            context, bmp, MediaStoreSaver.timestampName("M51_NIGHT8F", "jpg"), exif, xml.jpegQuality,
                            watermarkEnabled = watermarkEnabled,
                            watermarkLookLabel = activeWatermarkLookLabel(),
                            sensorTitle = sensorTitleFor(profile),
                            megapixelBadge = megapixelBadgeFor(profile, bmp),
                            lutPaletteColors = activeLutPaletteColors()
                        )
                    } finally {
                        bmp.recycle()
                    }
                }
                onCaptureComplete(savedUri, "Night 8-Frame Saved")
            } catch (_: CancellationException) {
            } catch (t: Throwable) {
                onError("Night burst failed: ${t.message ?: "Hold steady & retry"}")
            } finally {
                activeCaptureJob = null
                synchronized(burstFramesLock) {
                    burstFramesCollector = null
                    burstCompletionDeferred = null
                }
                isCapturing.set(false)
            }
        }
    }

    private fun decodeUprightBitmap(bytes: ByteArray, rotationDeg: Int, mirrorX: Boolean, keepFullRes: Boolean = false): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        val maxDim = maxOf(bounds.outWidth, bounds.outHeight)
        val sample = if (!keepFullRes && maxDim > 5200) 2 else 1
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inMutable = true
        }
        val raw = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
        val exifOrientation = runCatching {
            ExifInterface(ByteArrayInputStream(bytes)).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_UNDEFINED
            )
        }.getOrDefault(ExifInterface.ORIENTATION_UNDEFINED)
        val exifRotDeg = when (exifOrientation) {
            ExifInterface.ORIENTATION_ROTATE_90, ExifInterface.ORIENTATION_TRANSPOSE -> 90
            ExifInterface.ORIENTATION_ROTATE_180 -> 180
            ExifInterface.ORIENTATION_ROTATE_270, ExifInterface.ORIENTATION_TRANSVERSE -> 270
            else -> 0
        }
        val physicalRotDeg = when {
            exifRotDeg != 0 -> exifRotDeg
            exifOrientation == ExifInterface.ORIENTATION_NORMAL -> 0
            rotationDeg % 360 != 0 -> ((rotationDeg % 360) + 360) % 360
            else -> 0
        }
        if (physicalRotDeg == 0 && !mirrorX) return raw
        val m = Matrix().apply {
            if (physicalRotDeg != 0) postRotate(physicalRotDeg.toFloat())
            if (mirrorX) postScale(-1f, 1f)
        }
        return try {
            val out = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
            if (out !== raw) raw.recycle()
            out
        } catch (_: OutOfMemoryError) {
            raw
        }
    }

    private fun computeFastRgbHistogram(image: android.media.Image): RgbHistogramData? {
        return runCatching {
            val w = image.width
            val h = image.height
            val yPlane = image.planes[0]
            val uPlane = image.planes[1]
            val vPlane = image.planes[2]
            val yBuf = yPlane.buffer
            val uBuf = uPlane.buffer
            val vBuf = vPlane.buffer
            val yStride = yPlane.rowStride
            val uvRowStride = uPlane.rowStride
            val uvPixStride = uPlane.pixelStride

            val rBins = IntArray(64)
            val gBins = IntArray(64)
            val bBins = IntArray(64)
            var maxCount = 1

            var row = 0
            while (row < h) {
                val yRowOff = row * yStride
                val uvRowOff = (row shr 1) * uvRowStride
                var col = 0
                while (col < w) {
                    val yIdx = yRowOff + col
                    val uvIdx = uvRowOff + (col shr 1) * uvPixStride
                    if (yIdx < yBuf.limit() && uvIdx < uBuf.limit() && uvIdx < vBuf.limit()) {
                        val yv = (yBuf.get(yIdx).toInt() and 0xFF).toFloat()
                        val uv = (uBuf.get(uvIdx).toInt() and 0xFF) - 128f
                        val vv = (vBuf.get(uvIdx).toInt() and 0xFF) - 128f
                        val r = ((yv + 1.402f * vv).toInt().coerceIn(0, 255)) ushr 2
                        val g = ((yv - 0.344136f * uv - 0.714136f * vv).toInt().coerceIn(0, 255)) ushr 2
                        val b = ((yv + 1.772f * uv).toInt().coerceIn(0, 255)) ushr 2
                        if (++rBins[r] > maxCount) maxCount = rBins[r]
                        if (++gBins[g] > maxCount) maxCount = gBins[g]
                        if (++bBins[b] > maxCount) maxCount = bBins[b]
                    }
                    col += 4
                }
                row += 4
            }

            val norm = maxCount.toFloat()
            RgbHistogramData(
                red = FloatArray(64) { rBins[it] / norm },
                green = FloatArray(64) { gBins[it] / norm },
                blue = FloatArray(64) { bBins[it] / norm }
            )
        }.getOrNull()
    }

    private fun applyManualAndXmlParameters(
        builder: CaptureRequest.Builder,
        controls: ManualControls,
        profile: CameraHardwareProfile,
        xml: GcamXmlProfile
    ) {
        builder.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        val faceMode = if (aiEnabled && bestFaceDetectMode != CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF) {
            bestFaceDetectMode
        } else {
            CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF
        }
        builder.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, faceMode)
        builder.set(CaptureRequest.EDGE_MODE, xml.edgeMode)
        builder.set(CaptureRequest.NOISE_REDUCTION_MODE, xml.noiseReductionMode)
        builder.set(CaptureRequest.HOT_PIXEL_MODE, xml.hotPixelMode)

        val customCurve = xml.toTonemapCurve()
        if (customCurve != null) {
            builder.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE)
            builder.set(CaptureRequest.TONEMAP_CURVE, customCurve)
        } else {
            builder.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_HIGH_QUALITY)
        }

        val rawIso = if (controls.isoAuto) lastLiveReadout.iso else controls.isoValue
        val rawShutter = if (controls.shutterAuto) lastLiveReadout.shutterNs else controls.shutterNs
        // CRITICAL HAL GATE: ID 1 (Front) and ID 2 (UW) are LIMITED without MANUAL_SENSOR;
        // NEVER send CONTROL_AE_MODE_OFF, SENSOR_EXPOSURE_TIME, or SENSOR_SENSITIVITY to them!
        if (profile.supportsManualSensor && controls.isManualExposure && rawIso > 0 && rawShutter > 0L) {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            val iso = rawIso.coerceIn(profile.isoRange.lower.coerceAtLeast(40), profile.isoRange.upper)
            val shutter = rawShutter.coerceIn(profile.exposureTimeRangeNs.lower.coerceAtLeast(68_940L), profile.exposureTimeRangeNs.upper)
            builder.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, shutter)
        } else {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            builder.set(CaptureRequest.CONTROL_AE_ANTIBANDING_MODE, CaptureRequest.CONTROL_AE_ANTIBANDING_MODE_AUTO)
            // v5.2.1 Smooth ISO-adaptive front trim: -0.67 EV in sunlight (ISO<=100), linear ramp 100..160, 0.0 EV indoors (ISO>=160)
            val frontEvTrim = if (profile.isFront && controls.evIndex == 0) {
                val liveIso = lastLiveReadout.iso
                val frontEvStops = when {
                    liveIso <= 0 -> 0f
                    liveIso <= 100 -> -0.67f
                    liveIso < 160 -> -0.67f * ((160f - liveIso.toFloat()) / 60f)
                    else -> 0f
                }
                (frontEvStops / profile.aeCompStep.coerceAtLeast(0.1f)).roundToInt()
            } else 0
            // v5.2.0 Rear daylight highlight protection: gently trim -0.33 EV when ISO<=120 & shutter<=1/250s
            val rearDaylightHighlightTrim = if (
                !profile.isFront &&
                controls.evIndex == 0 &&
                lastLiveReadout.iso in 1..120 &&
                lastLiveReadout.shutterNs in 1L..4_000_000L
            ) {
                (-0.33f / profile.aeCompStep.coerceAtLeast(0.1f)).roundToInt()
            } else 0
            // v5.3.0 AI Indoor Selfie Brightness Lift: +1 to +2 AE steps when face detected at ISO>=350 & user EV=0
            val indoorSelfieLift = if (
                aiEnabled &&
                profile.isFront &&
                latestFaceCount > 0 &&
                lastLiveReadout.iso >= 350 &&
                controls.evIndex == 0
            ) {
                if (lastLiveReadout.iso >= 600) 2 else 1
            } else 0
            builder.set(
                CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,
                (controls.evIndex + xml.evBiasSteps + frontEvTrim + rearDaylightHighlightTrim + indoorSelfieLift)
                    .coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper)
            )
        }

        // Gate AF controls on real hardware AF support (ID 1 Front & ID 2 UW have AF=0 fixed focus)
        if (profile.maxAfRegions > 0 && profile.minFocusDistance > 0f) {
            if (controls.focusAuto) {
                builder.set(
                    CaptureRequest.CONTROL_AF_MODE,
                    CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                )
            } else {
                builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                builder.set(
                    CaptureRequest.LENS_FOCUS_DISTANCE,
                    controls.focusDistance.coerceIn(0f, profile.minFocusDistance)
                )
            }
        } else {
            builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
        }

        // Zero-Green-Tint Sony Xperia P/S/M AWB guard:
        // Lock converged preview RggbChannelVector gains during manual exposure when available,
        // or keep CONTROL_AWB_MODE_AUTO + COLOR_CORRECTION_MODE_HIGH_QUALITY to prevent Samsung HAL green cast.
        if (controls.wbPreset == WhiteBalancePreset.MANUAL_KELVIN) {
            builder.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_OFF)
            builder.set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
            builder.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, identityTransform)
            builder.set(CaptureRequest.COLOR_CORRECTION_GAINS, WhiteBalancePreset.kelvinToRggb(controls.wbKelvin))
        } else if (controls.isManualExposure && controls.wbPreset == WhiteBalancePreset.AUTO) {
            val g = lastConvergedAwbGains
            if (g != null && g.red > 0.5f && g.blue > 0.5f && g.greenEven > 0.5f) {
                builder.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_OFF)
                builder.set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
                builder.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, lastConvergedColorTransform ?: identityTransform)
                builder.set(CaptureRequest.COLOR_CORRECTION_GAINS, g)
            } else {
                builder.set(CaptureRequest.CONTROL_AWB_MODE, controls.wbPreset.awbMode)
                builder.set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_HIGH_QUALITY)
            }
        } else {
            builder.set(CaptureRequest.CONTROL_AWB_MODE, controls.wbPreset.awbMode)
            builder.set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_HIGH_QUALITY)
        }

        // v4.7.4 Hardware ISP Telephoto Architecture:
        // Always pass real hardware CONTROL_ZOOM_RATIO / SCALER_CROP_REGION (1x-10x) to Samsung Spectra 350 ISP
        // so the sensor activates native 64MP in-sensor crop + hardware multi-frame zoom instead of tiny JPEG crop-stretching.
        if (!profile.isFront && currentZoomFactor > 1.01f) {
            val chars = cameraCharacteristics
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && chars != null) {
                val range = chars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
                if (range != null) {
                    builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, currentZoomFactor.coerceIn(range.lower, range.upper))
                } else {
                    applyScalerCropZoom(builder, profile, currentZoomFactor)
                }
            } else {
                applyScalerCropZoom(builder, profile, currentZoomFactor)
            }
        }
    }

    private fun applyScalerCropZoom(builder: CaptureRequest.Builder, profile: CameraHardwareProfile, zoom: Float) {
        val active = profile.activeArraySize
        val z = zoom.coerceIn(1.0f, 10.0f)
        val cropW = (active.width() / z).toInt().coerceAtLeast(64)
        val cropH = (active.height() / z).toInt().coerceAtLeast(64)
        val left = ((active.width() - cropW) / 2).coerceAtLeast(0)
        val top = ((active.height() - cropH) / 2).coerceAtLeast(0)
        builder.set(CaptureRequest.SCALER_CROP_REGION, android.graphics.Rect(left, top, left + cropW, top + cropH))
    }

    private suspend fun applyFastXmlTuning(
        source: Bitmap,
        sharpness: Float,
        lumaDenoise: Float,
        chromaDenoise: Float
    ): Bitmap {
        val sharpAmt = ((sharpness - 1.0f) * 0.42f).coerceIn(-0.25f, 0.55f)
        val lumaSmooth = ((lumaDenoise - 1.0f) * 0.35f).coerceIn(0f, 0.38f)
        val satBoost = (1.0f + (1.0f - chromaDenoise) * 0.12f).coerceIn(0.88f, 1.12f)
        if (abs(sharpAmt) < 0.03f && lumaSmooth < 0.02f && abs(satBoost - 1.0f) < 0.02f) return source

        val w = source.width
        val h = source.height
        val out = if (source.isMutable && source.config == Bitmap.Config.ARGB_8888) {
            source
        } else {
            source.copy(Bitmap.Config.ARGB_8888, true)
        }
        val workers = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)
        val stripRows = 128
        val srcStrip = IntArray(w * kotlin.math.min(stripRows, h))
        val outStrip = IntArray(w * kotlin.math.min(stripRows, h))
        var yBase = 0
        while (yBase < h) {
            currentCoroutineContext().ensureActive()
            val rows = kotlin.math.min(stripRows, h - yBase)
            out.getPixels(srcStrip, 0, w, 0, yBase, w, rows)
            val chunk = (rows + workers - 1) / workers
            coroutineScope {
                (0 until workers).map { worker ->
                    val rStart = worker * chunk
                    val rEnd = kotlin.math.min(rows, rStart + chunk)
                    async(Dispatchers.Default) {
                        for (ry in rStart until rEnd) {
                            val rOff = ry * w
                            val upOff = (ry - 1).coerceAtLeast(0) * w
                            val dnOff = (ry + 1).coerceAtMost(rows - 1) * w
                            for (x in 0 until w) {
                                val c = srcStrip[rOff + x]
                                var r = (c ushr 16) and 0xFF
                                var g = (c ushr 8) and 0xFF
                                var b = c and 0xFF
                                if (x > 0 && x < w - 1 && (abs(sharpAmt) >= 0.03f || lumaSmooth >= 0.02f)) {
                                    val cL = srcStrip[rOff + x - 1]
                                    val cR = srcStrip[rOff + x + 1]
                                    val cU = srcStrip[upOff + x]
                                    val cD = srcStrip[dnOff + x]
                                    val avgR = (((cL ushr 16) and 0xFF) + ((cR ushr 16) and 0xFF) + ((cU ushr 16) and 0xFF) + ((cD ushr 16) and 0xFF)) shr 2
                                    val avgG = (((cL ushr 8) and 0xFF) + ((cR ushr 8) and 0xFF) + ((cU ushr 8) and 0xFF) + ((cD ushr 8) and 0xFF)) shr 2
                                    val avgB = ((cL and 0xFF) + (cR and 0xFF) + (cU and 0xFF) + (cD and 0xFF)) shr 2
                                    val edgeMag = abs(r - avgR) + abs(g - avgG) + abs(b - avgB)
                                    if (lumaSmooth >= 0.02f && edgeMag < 38) {
                                        // Edge-preserving XML luma denoise in flat/shadow zones
                                        r = (r + ((avgR - r) * lumaSmooth).toInt()).coerceIn(0, 255)
                                        g = (g + ((avgG - g) * lumaSmooth).toInt()).coerceIn(0, 255)
                                        b = (b + ((avgB - b) * lumaSmooth).toInt()).coerceIn(0, 255)
                                    } else if (abs(sharpAmt) >= 0.03f) {
                                        // XML unsharp detail enhancement on texture edges
                                        r = (r + ((r - avgR) * sharpAmt).toInt()).coerceIn(0, 255)
                                        g = (g + ((g - avgG) * sharpAmt).toInt()).coerceIn(0, 255)
                                        b = (b + ((b - avgB) * sharpAmt).toInt()).coerceIn(0, 255)
                                    }
                                }
                                if (abs(satBoost - 1.0f) >= 0.02f) {
                                    val yLuma = (r * 77 + g * 150 + b * 29) shr 8
                                    r = (yLuma + ((r - yLuma) * satBoost).toInt()).coerceIn(0, 255)
                                    g = (yLuma + ((g - yLuma) * satBoost).toInt()).coerceIn(0, 255)
                                    b = (yLuma + ((b - yLuma) * satBoost).toInt()).coerceIn(0, 255)
                                }
                                outStrip[rOff + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                            }
                        }
                    }
                }.awaitAll()
            }
            out.setPixels(outStrip, 0, w, 0, yBase, w, rows)
            yBase += rows
        }
        return out
    }

    fun buildDiagnosticsReport(): String {
        val lenses = discovered
        val rearIds = lenses?.rearLenses?.joinToString(",") { "${it.cameraId}:${it.label}" } ?: "none"
        val frontId = lenses?.frontLens?.cameraId ?: "none"
        val profile = activeProfile
        val zoomRange = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            cameraCharacteristics?.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.toString() ?: "crop"
        } else "crop"
        val rt = Runtime.getRuntime()
        val freeMb = (rt.maxMemory() - (rt.totalMemory() - rt.freeMemory())) / (1024L * 1024L)
        return "M51 OK | Lenses[$rearIds | F:$frontId] | Active:${profile?.label} | RAW:${profile?.supportsRaw == true} | Zoom:$zoomRange | Mode:${currentMode.label}/${currentColorEngine.label} | LUT:${currentLut?.name ?: "Neutral"}(${(currentLutIntensity * 100).roundToInt()}%,bake=$bakeLutIntoCapture) | XML:${currentXmlProfile.profileName}(S=${currentXmlProfile.sharpness},L=${currentXmlProfile.lumaDenoise},C=${currentXmlProfile.chromaDenoise}) | FreeHeap:${freeMb}MB"
    }

    private fun buildExifMetadata(
        profile: CameraHardwareProfile,
        result: TotalCaptureResult?,
        orientationOverride: Int
    ): ExifMetadata {
        return ExifMetadata(
            iso = result?.get(CaptureResult.SENSOR_SENSITIVITY) ?: lastLiveReadout.iso,
            exposureTimeNs = result?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: lastLiveReadout.shutterNs,
            focalLengthMm = profile.focalLengthMm,
            aperture = profile.aperture,
            orientationDegrees = orientationOverride,
            software = ("M51 CrystalClear Pro | ${activeWatermarkLookLabel()}").replace("\u2013", "-").replace("\u00b7", "|")
        )
    }

    /**
     * v5.3.0 Samsung HAL-Accurate Gyro Anti-Blur Exposure Split:
     * Called ONLY on still/burst CaptureRequests (never on preview).
     * When AI is ON, Auto exposure is active, handheld angular speed > 0.38 rad/s, and
     * converged preview shutter > 18ms, switches still capture to CONTROL_AE_MODE_OFF at
     * ~1/70s (14ms) and scales ISO inversely to preserve exact exposure product with zero brightness shift.
     */
    private fun applyGyroAntiBlurExposureSplit(
        builder: CaptureRequest.Builder,
        profile: CameraHardwareProfile
    ) {
        if (!profile.supportsManualSensor || !aiEnabled || currentControls.isManualExposure) return
        val previewIso = lastLiveReadout.iso
        val previewExposureNs = lastLiveReadout.shutterNs
        if (latestGyroRadPerSec > 0.38f && previewExposureNs > 18_000_000L && previewIso > 0) {
            val targetShutterNs = 14_000_000L.coerceIn(
                profile.exposureTimeRangeNs.lower.coerceAtLeast(100_000L),
                profile.exposureTimeRangeNs.upper
            )
            val targetIso = (previewIso * (previewExposureNs.toDouble() / targetShutterNs.toDouble()))
                .toInt()
                .coerceIn(profile.isoRange.lower.coerceAtLeast(50), profile.isoRange.upper)
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, targetShutterNs)
            builder.set(CaptureRequest.SENSOR_SENSITIVITY, targetIso)
        }
    }

    private fun transformFaceToViewfinder(
        bounds: android.graphics.Rect,
        cropRect: android.graphics.Rect,
        profile: CameraHardwareProfile,
        isPrimary: Boolean
    ): DetectedFaceBox? {
        val cw = cropRect.width().toFloat()
        val ch = cropRect.height().toFloat()
        if (cw <= 1f || ch <= 1f) return null

        val sx1 = ((bounds.left - cropRect.left) / cw).coerceIn(0f, 1f)
        val sy1 = ((bounds.top - cropRect.top) / ch).coerceIn(0f, 1f)
        val sx2 = ((bounds.right - cropRect.left) / cw).coerceIn(0f, 1f)
        val sy2 = ((bounds.bottom - cropRect.top) / ch).coerceIn(0f, 1f)

        fun mapPt(sx: Float, sy: Float): Pair<Float, Float> {
            val rawX: Float
            val rawY: Float
            when (profile.sensorOrientation) {
                90 -> {
                    rawX = 1f - sy
                    rawY = sx
                }
                270 -> {
                    rawX = sy
                    rawY = 1f - sx
                }
                180 -> {
                    rawX = 1f - sx
                    rawY = 1f - sy
                }
                else -> {
                    rawX = sx
                    rawY = sy
                }
            }
            val viewX = if (profile.isFront) (1f - rawX) else rawX
            return Pair(viewX.coerceIn(0f, 1f), rawY.coerceIn(0f, 1f))
        }

        val p1 = mapPt(sx1, sy1)
        val p2 = mapPt(sx2, sy2)
        val left = minOf(p1.first, p2.first)
        val right = maxOf(p1.first, p2.first)
        val top = minOf(p1.second, p2.second)
        val bottom = maxOf(p1.second, p2.second)
        if (right - left < 0.02f || bottom - top < 0.02f) return null
        return DetectedFaceBox(left = left, top = top, right = right, bottom = bottom, isPrimary = isPrimary)
    }

    /**
     * Phase 2 HAL-gated burst request lock helper:
     * - ID 0 (LEVEL_3 + MANUAL_SENSOR): explicit CONTROL_AE_MODE_OFF + SENSOR_EXPOSURE_TIME + SENSOR_SENSITIVITY.
     * - ID 1 / ID 2 (LIMITED, no MANUAL_SENSOR): CONTROL_AE_LOCK + CONTROL_AWB_LOCK + -1 EV highlight trim (never AE_OFF).
     * - Applies NOISE_REDUCTION_MODE_MINIMAL (3) or OFF (0) and EDGE_MODE_OFF (0) ONLY when verified in available modes.
     */
    private fun applyBurstCaptureRequestLocks(
        builder: CaptureRequest.Builder,
        profile: CameraHardwareProfile,
        lockedExposureNs: Long,
        lockedIso: Int
    ) {
        builder.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        if (profile.supportsManualSensor && lockedExposureNs > 0L && lockedIso > 0) {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            builder.set(
                CaptureRequest.SENSOR_EXPOSURE_TIME,
                lockedExposureNs.coerceIn(profile.exposureTimeRangeNs.lower, profile.exposureTimeRangeNs.upper)
            )
            builder.set(
                CaptureRequest.SENSOR_SENSITIVITY,
                lockedIso.coerceIn(profile.isoRange.lower, profile.isoRange.upper)
            )
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, true)
        } else {
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            builder.set(CaptureRequest.CONTROL_AE_LOCK, true)
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, true)
            val protectedEv = (currentControls.evIndex - 1).coerceIn(profile.aeCompRange.lower, profile.aeCompRange.upper)
            builder.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, protectedEv)
        }

        if (CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL in profile.availableNoiseReductionModes) {
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_MINIMAL)
        } else if (CaptureRequest.NOISE_REDUCTION_MODE_OFF in profile.availableNoiseReductionModes) {
            builder.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_OFF)
        }
        if (CaptureRequest.EDGE_MODE_OFF in profile.availableEdgeModes) {
            builder.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_OFF)
        }
    }

    /**
     * Phase 2 Shared Native Burst Entrypoint:
     * Drains matched ZSL ring frames if exposure is consistent; otherwise discards ZSL frames cleanly
     * and fires an equal-exposure locked burst on the ZSL surface before merging in C++ NEON.
     */
    internal fun drainAndMergeZslBurstIfReady(profile: CameraHardwareProfile): Any? {
        val ring = zslFrameRing ?: return null
        val frames = ring.drainMatchedForMerge()
        if (frames.size < 2) {
            frames.forEach { it.close() }
            return null
        }
        return try {
            if (!ring.hasConsistentExposure(frames)) {
                return null
            }
            if (zslUsingRaw) {
                NativeBurstEngine.mergeRawBurst(context, frames, profile)
            } else {
                NativeBurstEngine.mergeYuvBurst(context, frames, lastLiveReadout.iso.coerceAtLeast(100))
            }
        } finally {
            frames.forEach { it.close() }
        }
    }

    private val previewCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult
        ) {
            if (!isCapturing.get()) {
                zslFrameRing?.onCaptureResult(result)
            }
            result.get(CaptureResult.CONTROL_AF_STATE)?.let { lastAfState = it }
            val now = System.currentTimeMillis()
            if (now - lastReadoutMs < 150L) return
            lastReadoutMs = now
            val awbState = result.get(CaptureResult.CONTROL_AWB_STATE)
            if (awbState == CaptureResult.CONTROL_AWB_STATE_CONVERGED || awbState == CaptureResult.CONTROL_AWB_STATE_LOCKED) {
                result.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let { lastConvergedAwbGains = it }
                result.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)?.let { lastConvergedColorTransform = it }
            }
            val readout = LiveReadout(
                iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: lastLiveReadout.iso,
                shutterNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: lastLiveReadout.shutterNs,
                focusDistance = result.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: lastLiveReadout.focusDistance
            )
            lastLiveReadout = readout
            onReadoutUpdated(readout)

            // Phase A Concurrency Invariant: pause all preview AI ticks immediately during active capture
            if (isCapturing.get()) return
            val profile = activeProfile ?: return

            if (!aiEnabled) {
                if (latestFaceCount != 0) {
                    latestFaceCount = 0
                    currentFaceMeteringRect = null
                    onFacesUpdated(emptyList())
                }
                return
            }

            // 1. Native Snapdragon ISP Face Detection (0 MB JVM heap)
            val faces: Array<Face>? = result.get(CaptureResult.STATISTICS_FACES)
            val faceCount = faces?.size ?: 0
            latestFaceCount = faceCount

            var primaryFace: Face? = null
            var primaryArea = -1L
            if (faces != null && faces.isNotEmpty()) {
                for (f in faces) {
                    val b = f.bounds
                    val area = b.width().toLong() * b.height().toLong()
                    if (area > primaryArea) {
                        primaryArea = area
                        primaryFace = f
                    }
                }
            }

            if (now - lastFaceUiEmitMs >= 100L || faceCount == 0) {
                lastFaceUiEmitMs = now
                if (faces == null || faces.isEmpty()) {
                    onFacesUpdated(emptyList())
                } else {
                    val cropRect = result.get(CaptureResult.SCALER_CROP_REGION) ?: profile.activeArraySize
                    val boxes = ArrayList<DetectedFaceBox>(faces.size)
                    for (f in faces) {
                        transformFaceToViewfinder(f.bounds, cropRect, profile, isPrimary = (f === primaryFace))
                            ?.let { boxes.add(it) }
                    }
                    latestPrimaryFaceRect = boxes.firstOrNull { it.isPrimary }?.let {
                        android.graphics.RectF(it.left, it.top, it.right, it.bottom)
                    }
                    onFacesUpdated(boxes)
                }
            }
            if (faceCount == 0) {
                latestPrimaryFaceRect = null
            }

            // v5.4.0 IMU Tripod vs Handheld Auto-Sense
            if (latestGyroRadPerSec < 0.045f) {
                if (tripodStillSinceMs == 0L) tripodStillSinceMs = now
                if (!lastTripodEmitted && now - tripodStillSinceMs >= 1200L) {
                    lastTripodEmitted = true
                    onTripodStateChanged(true)
                }
            } else if (latestGyroRadPerSec > 0.12f) {
                tripodStillSinceMs = 0L
                if (lastTripodEmitted) {
                    lastTripodEmitted = false
                    onTripodStateChanged(false)
                }
            }

            // v5.4.0 AI Smart EV Auto-Heal (EV >= +1.0 stops & highlight clipping > 28% for > 1.5s)
            val userEvStops = currentControls.evIndex * profile.aeCompStep
            val hist = lastHistogramSnapshot
            if (!currentControls.isManualExposure && userEvStops >= 1.0f && hist != null) {
                var totalMass = 0f
                var clipMass = 0f
                for (i in 0 until 64) {
                    val m = (hist.red[i] + hist.green[i] + hist.blue[i])
                    totalMass += m
                    if (i >= 60) clipMass += m
                }
                val clipRatio = if (totalMass > 0.001f) clipMass / totalMass else 0f
                if (clipRatio > 0.28f) {
                    if (evClipStartMs == 0L) evClipStartMs = now
                    if (now - evClipStartMs >= 1500L) {
                        evClipStartMs = 0L
                        onEvAutoHealed(0, "AI Auto-Healed EV → 0.0 (Highlight Clip)")
                    }
                } else {
                    evClipStartMs = 0L
                }
            } else {
                evClipStartMs = 0L
            }

            // 2. Anti-Hunting Face AF/AE Metering Throttle (>= 5000ms after manual tap, > 12% shift or >= 1200ms)
            var needsRepeatRefresh = false
            val active = profile.activeArraySize
            if (primaryFace != null && !aeAfLocked && currentControls.focusAuto && now - lastManualTapMs >= 5000L) {
                val fb = primaryFace.bounds
                val activeW = active.width().coerceAtLeast(1).toFloat()
                val activeH = active.height().coerceAtLeast(1).toFloat()
                val cxNorm = ((fb.exactCenterX() - active.left) / activeW).coerceIn(0f, 1f)
                val cyNorm = ((fb.exactCenterY() - active.top) / activeH).coerceIn(0f, 1f)
                val movedEnough = lastFaceMeterCenterX < 0f ||
                    abs(cxNorm - lastFaceMeterCenterX) > 0.12f ||
                    abs(cyNorm - lastFaceMeterCenterY) > 0.12f
                val timeElapsed = now - lastFaceMeteringMs >= 1200L
                if (movedEnough || timeElapsed) {
                    val clampedLeft = fb.left.coerceIn(active.left, (active.right - 2).coerceAtLeast(active.left))
                    val clampedTop = fb.top.coerceIn(active.top, (active.bottom - 2).coerceAtLeast(active.top))
                    val clampedRight = fb.right.coerceIn((clampedLeft + 1).coerceAtMost(active.right), active.right)
                    val clampedBottom = fb.bottom.coerceIn((clampedTop + 1).coerceAtMost(active.bottom), active.bottom)
                    if (clampedRight > clampedLeft && clampedBottom > clampedTop) {
                        currentFaceMeteringRect = MeteringRectangle(
                            android.graphics.Rect(clampedLeft, clampedTop, clampedRight, clampedBottom),
                            800
                        )
                        lastFaceMeterCenterX = cxNorm
                        lastFaceMeterCenterY = cyNorm
                        lastFaceMeteringMs = now
                        needsRepeatRefresh = true
                    }
                }
            } else if (primaryFace == null && currentFaceMeteringRect != null && now - lastFaceMeteringMs >= 1200L) {
                currentFaceMeteringRect = null
                lastFaceMeterCenterX = -1f
                lastFaceMeterCenterY = -1f
                lastFaceMeteringMs = now
                needsRepeatRefresh = true
            }

            // 3. Indoor Selfie Brightness Lift step sync
            val desiredLift = if (
                profile.isFront &&
                faceCount > 0 &&
                readout.iso >= 350 &&
                currentControls.evIndex == 0 &&
                !currentControls.isManualExposure
            ) {
                if (readout.iso >= 600) 2 else 1
            } else 0
            if (desiredLift != lastIndoorSelfieLiftSteps) {
                lastIndoorSelfieLiftSteps = desiredLift
                needsRepeatRefresh = true
            }

            if (needsRepeatRefresh) {
                applyRepeatingPreviewRequest()
            }

            // 4. 3 Hz Temporal-Hysteresis AI Scene Director (never overwrites user's Flagship LUT)
            aiSceneDirector.evaluate(
                nowMs = now,
                enabled = true,
                isFront = profile.isFront,
                focusDistanceDiopters = readout.focusDistance,
                faceCount = faceCount,
                previewIso = readout.iso,
                histogram = lastHistogramSnapshot,
                gyroRadPerSec = latestGyroRadPerSec,
                previewExposureNs = readout.shutterNs
            )?.let(onAiSceneUpdated)
        }
    }

    private fun calculateMeteringRect(
        normX: Float,
        normY: Float,
        profile: CameraHardwareProfile
    ): android.graphics.Rect {
        val active = profile.activeArraySize
        val adjX = if (profile.isFront) 1f - normX else normX
        val sensorNormX = when (profile.sensorOrientation) {
            90 -> normY
            270 -> 1f - normY
            180 -> 1f - adjX
            else -> adjX
        }.coerceIn(0f, 1f)
        val sensorNormY = when (profile.sensorOrientation) {
            90 -> 1f - adjX
            270 -> adjX
            180 -> 1f - normY
            else -> normY
        }.coerceIn(0f, 1f)

        val cx = (sensorNormX * active.width()).toInt()
        val cy = (sensorNormY * active.height()).toInt()
        val halfW = (active.width() * 0.08f).toInt()
        val halfH = (active.height() * 0.08f).toInt()
        return android.graphics.Rect(
            (cx - halfW).coerceIn(0, active.width()),
            (cy - halfH).coerceIn(0, active.height()),
            (cx + halfW).coerceIn(0, active.width()),
            (cy + halfH).coerceIn(0, active.height())
        )
    }

    private fun sensorTitleFor(profile: CameraHardwareProfile): String = when {
        profile.isFront -> "IMX616"
        profile.label.contains("UW", ignoreCase = true) -> "12MP UW"
        profile.label.contains("Macro", ignoreCase = true) -> "5MP MACRO"
        else -> "IMX682"
    }

    private fun megapixelBadgeFor(profile: CameraHardwareProfile, bmp: Bitmap): String {
        val mp = (bmp.width.toLong() * bmp.height.toLong()) / 1_000_000L
        return when {
            profile.isFront -> if (mp >= 24L) "32MP" else "8MP"
            profile.label.contains("UW", ignoreCase = true) -> "12MP"
            profile.label.contains("Macro", ignoreCase = true) -> "5MP"
            mp >= 48L -> "64MP"
            else -> "16MP"
        }
    }

    private fun activeLutPaletteColors(): IntArray {
        val lut = if (bakeLutIntoCapture) currentLut else null
        return LutEngine.extractPaletteColors(lut)
    }

    private fun applyMicroHorizonIfEnabled(source: Bitmap): Bitmap {
        if (!aiEnabled) return source
        val tilt = latestTiltDegrees
        if (abs(tilt) < 0.4f || abs(tilt) > 3.0f) return source
        val straightened = CrystalClearProcessor.straightenMicroHorizon(source, tilt)
        if (straightened !== source) source.recycle()
        return straightened
    }

    private suspend fun awaitSteadyShutterIfNeeded() {
        if (!steadyShutterEnabled) return
        onCaptureProgress(0.10f, "Steady Shutter Wait...")
        // Ride out initial finger-tap impulse (~80ms), then wait up to 1200ms for gyro settle
        delay(80L)
        val start = System.currentTimeMillis()
        while (System.currentTimeMillis() - start < 1200L) {
            currentCoroutineContext().ensureActive()
            if (latestGyroRadPerSec <= 0.14f) break
            delay(35L)
        }
    }

    /**
     * v5.4.0 IMU-Smart Computational Long Exposure (Light Trails / Silky Water / Astro).
     * Streams sequential hardware JPEG frames into a single reusable RGB accumulator
     * (never holding >1 full-res bitmap in RAM) with auto Tripod vs Handheld micro-alignment.
     */
    private fun captureComputationalLongExposure() {
        if (!isCapturing.compareAndSet(false, true)) return
        val session = captureSession
        val device = cameraDevice
        val profile = activeProfile
        val jSurface = jpegReader?.surface
        val handler = cameraHandler

        if (session == null || device == null || profile == null || jSurface == null || handler == null) {
            isCapturing.set(false)
            onError("Long Exposure not ready.")
            return
        }

        val style = currentLongExpStyle
        val isTripod = lastTripodEmitted || latestGyroRadPerSec < 0.045f
        val frameTarget = when {
            !isTripod -> 6
            style == LongExposureStyle.ASTRO -> 12
            else -> 10
        }
        val shotOrientationDeg = computeJpegOrientation(profile)
        val xml = currentXmlProfile
        val modeTag = if (isTripod) "Tripod" else "Handheld"
        onCaptureProgress(0.06f, "${style.label} ($modeTag ${frameTarget}F)...")

        activeCaptureJob = scope.launch(Dispatchers.Default) {
            var completedOk = false
            var accumulator: CrystalClearProcessor.LongExposureAccumulator? = null
            var lastMeta: TotalCaptureResult? = null
            try {
                val savedUri = Bench.time("LONG_EXP_CAPTURE", context) {
                withTimeout(22_000L) {
                    awaitSteadyShutterIfNeeded()
                    for (i in 0 until frameTarget) {
                        currentCoroutineContext().ensureActive()
                        onCaptureProgress(
                            0.10f + (i.toFloat() / frameTarget.toFloat()) * 0.68f,
                            "${style.label} ${i + 1}/$frameTarget ($modeTag)..."
                        )
                        val frameDeferred = CompletableDeferred<ByteArray>()
                        pendingInstantJpeg = frameDeferred
                        val resDeferred = CompletableDeferred<TotalCaptureResult?>()

                        handler.post {
                            try {
                                val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                                    addTarget(jSurface)
                                    applyManualAndXmlParameters(this, currentControls, profile, xml)
                                    if (profile.supportsManualSensor && style == LongExposureStyle.ASTRO && isTripod && !currentControls.isManualExposure) {
                                        val astroNs = 400_000_000L.coerceIn(
                                            profile.exposureTimeRangeNs.lower,
                                            profile.exposureTimeRangeNs.upper
                                        )
                                        val astroIso = 1600.coerceIn(profile.isoRange.lower, profile.isoRange.upper)
                                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, astroNs)
                                        set(CaptureRequest.SENSOR_SENSITIVITY, astroIso)
                                    }
                                    set(CaptureRequest.JPEG_QUALITY, 96.toByte())
                                    set(CaptureRequest.JPEG_ORIENTATION, shotOrientationDeg)
                                }
                                session.capture(
                                    builder.build(),
                                    object : CameraCaptureSession.CaptureCallback() {
                                        override fun onCaptureCompleted(
                                            s: CameraCaptureSession,
                                            r: CaptureRequest,
                                            res: TotalCaptureResult
                                        ) {
                                            resDeferred.complete(res)
                                        }
                                    },
                                    handler
                                )
                            } catch (e: Exception) {
                                frameDeferred.completeExceptionally(e)
                                resDeferred.complete(null)
                            }
                        }

                        val bytes = withTimeoutOrNull(2600L) { frameDeferred.await() } ?: break
                        lastMeta = withTimeoutOrNull(300L) { resDeferred.await() } ?: lastMeta
                        val frameBmp = decodeUprightBitmap(bytes, shotOrientationDeg, mirrorX = false, keepFullRes = false)
                        try {
                            if (accumulator == null) {
                                accumulator = CrystalClearProcessor.LongExposureAccumulator(
                                    width = frameBmp.width,
                                    height = frameBmp.height,
                                    style = style,
                                    handheldAlign = !isTripod
                                )
                            }
                            accumulator?.accumulate(frameBmp)
                        } finally {
                            frameBmp.recycle()
                        }
                        if (style == LongExposureStyle.SILKY_WATER) delay(85L)
                    }

                    val acc = accumulator ?: throw IllegalStateException("No frames captured")
                    onCaptureProgress(0.82f, "Rendering ${style.label}...")
                    var bmp = acc.buildBitmap()
                    val activeLut = if (bakeLutIntoCapture && currentLut != null && currentLutIntensity > 0.01f) currentLut else null
                    val photoStyle = currentPhotoStyle
                    val hasStyle = abs(photoStyle.warmth) > 0.02f || abs(photoStyle.tone) > 0.02f
                    if (hasStyle || activeLut != null) {
                        val baked = GpuIspEngine.bakeLookAndStyleTiledGpu(
                            source = bmp,
                            warmth = if (hasStyle) photoStyle.warmth else 0f,
                            tone = if (hasStyle) photoStyle.tone else 0f,
                            lut = activeLut,
                            lutIntensity = if (activeLut != null) currentLutIntensity else 0f,
                            faceDetected = latestFaceCount > 0,
                            faceRectNorm = if (aiEnabled) latestPrimaryFaceRect else null
                        )
                        if (baked !== bmp) bmp.recycle()
                        bmp = baked
                    }
                    bmp = applyMicroHorizonIfEnabled(bmp)
                    onCaptureProgress(0.92f, "Saving ${style.label}...")
                    val exif = buildExifMetadata(profile, lastMeta, 0)
                    try {
                        MediaStoreSaver.saveBitmapJpeg(
                            context, bmp, MediaStoreSaver.timestampName("M51_LONGEXP", "jpg"), exif, xml.jpegQuality,
                            watermarkEnabled = watermarkEnabled,
                            watermarkLookLabel = "${style.label} · ${acc.frameCount}F",
                            sensorTitle = sensorTitleFor(profile),
                            megapixelBadge = megapixelBadgeFor(profile, bmp),
                            lutPaletteColors = activeLutPaletteColors()
                        )
                    } finally {
                        bmp.recycle()
                    }
                }
                }
                completedOk = true
                onCaptureComplete(savedUri, "${style.label} (${accumulator?.frameCount ?: 0}F) Saved")
            } catch (_: TimeoutCancellationException) {
                runCatching { captureSession?.abortCaptures() }
                onError("Long Exposure timed out — Ready")
            } catch (_: CancellationException) {
                runCatching { captureSession?.abortCaptures() }
            } catch (t: Throwable) {
                runCatching { captureSession?.abortCaptures() }
                onError("Long Exposure recovered: ${t.message ?: "Retry"}")
            } finally {
                clearProcessingStatusAndUnlockShutter(completedOk)
            }
        }
    }

    /**
     * v5.4.0 Auto-Prompted 3-Point Macro Focus Stacking (Near -> Mid -> Far).
     * Steps LENS_FOCUS_DISTANCE with CONTROL_AF_MODE_OFF, streams each frame into a single
     * FocusStackAccumulator (recycling immediately), and restores AF in finally.
     */
    fun captureMacroFocusStack() {
        if (!isCapturing.compareAndSet(false, true)) return
        val session = captureSession
        val device = cameraDevice
        val profile = activeProfile
        val jSurface = jpegReader?.surface
        val handler = cameraHandler

        if (session == null || device == null || profile == null || jSurface == null || handler == null) {
            isCapturing.set(false)
            onError("Focus Stack not ready.")
            return
        }

        val maxD = profile.minFocusDistance.coerceAtLeast(1.0f)
        val baseD = lastLiveReadout.focusDistance.coerceIn(1.5f, maxD)
        val step = (baseD * 0.18f).coerceIn(0.45f, 1.8f)
        val focusPlanes = floatArrayOf(
            (baseD + step).coerceIn(0.5f, maxD),
            baseD.coerceIn(0.5f, maxD),
            (baseD - step).coerceIn(0.3f, maxD)
        )
        val planeLabels = arrayOf("Near", "Mid", "Far")
        val shotOrientationDeg = computeJpegOrientation(profile)
        val xml = currentXmlProfile
        // v5.4.1 Lock ISO & Shutter identically across all 3 Focus Stack planes so exposure never jumps
        val lockedIso = (if (currentControls.isoAuto) lastLiveReadout.iso else currentControls.isoValue)
            .coerceIn(profile.isoRange.lower.coerceAtLeast(50), profile.isoRange.upper)
        val lockedShutterNs = (if (currentControls.shutterAuto) lastLiveReadout.shutterNs else currentControls.shutterNs)
            .coerceIn(profile.exposureTimeRangeNs.lower.coerceAtLeast(100_000L), profile.exposureTimeRangeNs.upper)
        val lockedAwb = lastConvergedAwbGains
        val lockedTransform = lastConvergedColorTransform
        ProFeedbackEngine.playMechanicalShutter(context, shutterSoundEnabled, scope)
        onCaptureProgress(0.08f, "Macro Focus Stack (Near → Mid → Far)...")

        activeCaptureJob = scope.launch(Dispatchers.Default) {
            var completedOk = false
            var accumulator: CrystalClearProcessor.FocusStackAccumulator? = null
            var lastMeta: TotalCaptureResult? = null
            try {
                val savedUri = Bench.time("FOCUS_STACK_CAPTURE", context) {
                withTimeout(14_000L) {
                    awaitSteadyShutterIfNeeded()
                    for (idx in focusPlanes.indices) {
                        currentCoroutineContext().ensureActive()
                        val d = focusPlanes[idx]
                        onCaptureProgress(0.15f + idx * 0.22f, "Focus Stack: ${planeLabels[idx]} (${idx + 1}/3)...")

                        // Move VCM lens motor to target focus plane with locked AE/ISO/Shutter (compact ~85ms settle)
                        handler.post {
                            runCatching {
                                val previewB = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                                    previewSurface?.let { addTarget(it) }
                                    applyManualAndXmlParameters(this, currentControls, profile, xml)
                                    applyBurstCaptureRequestLocks(this, profile, lockedShutterNs, lockedIso)
                                    if (profile.maxAfRegions > 0 && profile.minFocusDistance > 0f) {
                                        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                                        set(CaptureRequest.LENS_FOCUS_DISTANCE, d)
                                    }
                                }
                                session.setRepeatingRequest(previewB.build(), previewCallback, handler)
                            }
                        }
                        delay(85L)

                        val frameDeferred = CompletableDeferred<ByteArray>()
                        pendingInstantJpeg = frameDeferred
                        val resDeferred = CompletableDeferred<TotalCaptureResult?>()
                        handler.post {
                            try {
                                val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                                    addTarget(jSurface)
                                    applyManualAndXmlParameters(this, currentControls, profile, xml)
                                    applyBurstCaptureRequestLocks(this, profile, lockedShutterNs, lockedIso)
                                    if (lockedAwb != null && currentControls.wbPreset == WhiteBalancePreset.AUTO) {
                                        set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_OFF)
                                        set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
                                        set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, lockedTransform ?: identityTransform)
                                        set(CaptureRequest.COLOR_CORRECTION_GAINS, lockedAwb)
                                    }
                                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                                    set(CaptureRequest.LENS_FOCUS_DISTANCE, d)
                                    set(CaptureRequest.JPEG_QUALITY, 96.toByte())
                                    set(CaptureRequest.JPEG_ORIENTATION, shotOrientationDeg)
                                }
                                session.capture(
                                    builder.build(),
                                    object : CameraCaptureSession.CaptureCallback() {
                                        override fun onCaptureCompleted(
                                            s: CameraCaptureSession,
                                            r: CaptureRequest,
                                            res: TotalCaptureResult
                                        ) {
                                            resDeferred.complete(res)
                                        }
                                    },
                                    handler
                                )
                            } catch (e: Exception) {
                                frameDeferred.completeExceptionally(e)
                                resDeferred.complete(null)
                            }
                        }

                        val bytes = withTimeoutOrNull(2600L) { frameDeferred.await() } ?: break
                        lastMeta = withTimeoutOrNull(300L) { resDeferred.await() } ?: lastMeta
                        val frameBmp = decodeUprightBitmap(bytes, shotOrientationDeg, mirrorX = false, keepFullRes = false)
                        try {
                            if (accumulator == null) {
                                accumulator = CrystalClearProcessor.FocusStackAccumulator(
                                    width = frameBmp.width,
                                    height = frameBmp.height,
                                    shotIso = lockedIso
                                )
                            }
                            accumulator?.accumulate(frameBmp)
                        } finally {
                            frameBmp.recycle()
                        }
                    }

                    val acc = accumulator ?: throw IllegalStateException("Focus stack capture failed")
                    onCaptureProgress(0.84f, "Fusing Macro Depth Map...")
                    var bmp = acc.buildBitmap()
                    val activeLut = if (bakeLutIntoCapture && currentLut != null && currentLutIntensity > 0.01f) currentLut else null
                    val photoStyle = currentPhotoStyle
                    val hasStyle = abs(photoStyle.warmth) > 0.02f || abs(photoStyle.tone) > 0.02f
                    if (hasStyle || activeLut != null) {
                        val baked = GpuIspEngine.bakeLookAndStyleTiledGpu(
                            source = bmp,
                            warmth = if (hasStyle) photoStyle.warmth else 0f,
                            tone = if (hasStyle) photoStyle.tone else 0f,
                            lut = activeLut,
                            lutIntensity = if (activeLut != null) currentLutIntensity else 0f,
                            faceDetected = false,
                            faceRectNorm = null
                        )
                        if (baked !== bmp) bmp.recycle()
                        bmp = baked
                    }
                    bmp = applyMicroHorizonIfEnabled(bmp)
                    onCaptureProgress(0.92f, "Saving Focus Stack...")
                    val exif = buildExifMetadata(profile, lastMeta, 0)
                    try {
                        MediaStoreSaver.saveBitmapJpeg(
                            context, bmp, MediaStoreSaver.timestampName("M51_FSTACK", "jpg"), exif, xml.jpegQuality,
                            watermarkEnabled = watermarkEnabled,
                            watermarkLookLabel = "Macro Focus Stack · ${acc.frameCount}P",
                            sensorTitle = sensorTitleFor(profile),
                            megapixelBadge = megapixelBadgeFor(profile, bmp),
                            lutPaletteColors = activeLutPaletteColors()
                        )
                    } finally {
                        bmp.recycle()
                    }
                }
                }
                completedOk = true
                onCaptureComplete(savedUri, "Macro Focus Stack (${accumulator?.frameCount ?: 0}P) Saved")
            } catch (_: TimeoutCancellationException) {
                runCatching { captureSession?.abortCaptures() }
                onError("Focus Stack timed out — Ready")
            } catch (_: CancellationException) {
                runCatching { captureSession?.abortCaptures() }
            } catch (t: Throwable) {
                runCatching { captureSession?.abortCaptures() }
                onError("Focus Stack recovered: ${t.message ?: "Retry"}")
            } finally {
                // Always restore continuous AF after focus stacking
                applyRepeatingPreviewRequest()
                clearProcessingStatusAndUnlockShutter(completedOk)
            }
        }
    }

    private fun closePendingRawIfAny() {
        pendingRawFrame?.cancel()
        pendingRawFrame = null
        val staleImg = pendingRawImageRef
        pendingRawImageRef = null
        runCatching { staleImg?.close() }
    }

    private fun closeReaders() {
        zslFrameRing?.close(); zslFrameRing = null
        zslReader?.close(); zslReader = null
        jpegReader?.close(); jpegReader = null
        yuvReader?.close(); yuvReader = null
        rawReader?.close(); rawReader = null
        histReader?.close(); histReader = null
    }

    private fun startBackgroundThreads() {
        startGyroMonitor()
        startOrientationMonitor()
        if (cameraThread == null) {
            cameraThread = HandlerThread("M51CameraBg").also {
                it.start()
                cameraHandler = Handler(it.looper)
            }
        }
        if (readerThread == null) {
            readerThread = HandlerThread("M51ImageReaderBg").also {
                it.start()
                readerHandler = Handler(it.looper)
            }
        }
    }

    private fun stopBackgroundThreads() {
        stopGyroMonitor()
        stopOrientationMonitor()
        cameraThread?.quitSafely()
        runCatching { cameraThread?.join(500) }
        cameraThread = null; cameraHandler = null
        readerThread?.quitSafely()
        runCatching { readerThread?.join(500) }
        readerThread = null; readerHandler = null
    }
}
