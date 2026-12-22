package com.m51.crystalcam.camera

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.DngCreator
import android.media.Image
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class ExifMetadata(
    val iso: Int?,
    val exposureTimeNs: Long?,
    val focalLengthMm: Float,
    val aperture: Float,
    val orientationDegrees: Int,
    val imageWidth: Int = 0,
    val imageHeight: Int = 0,
    val software: String = "M51 CrystalClear Pro 5.4"
)

object MediaStoreSaver {

    private const val RELATIVE_DIR = "DCIM/M51CrystalCam"

    fun timestampName(prefix: String, ext: String): String {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
        return "${prefix}_${stamp}.${ext}"
    }

    fun saveBitmapJpeg(
        context: Context,
        bitmap: Bitmap,
        fileName: String,
        exif: ExifMetadata,
        quality: Int = 100,
        watermarkEnabled: Boolean = false,
        watermarkLookLabel: String = "",
        sensorTitle: String = "IMX682",
        megapixelBadge: String = "16MP",
        lutPaletteColors: IntArray = intArrayOf()
    ): Uri? {
        val targetBitmap = if (watermarkEnabled) {
            PhotoWatermarkRenderer.applyLeicaGalleryFrame(
                source = bitmap,
                exif = exif,
                activeLookLabel = watermarkLookLabel,
                sensorTitle = sensorTitle,
                megapixelBadge = megapixelBadge,
                lutPaletteColors = lutPaletteColors
            )
        } else {
            bitmap
        }
        return try {
            val outStream = ByteArrayOutputStream((targetBitmap.width * targetBitmap.height / 2).coerceAtLeast(65536))
            targetBitmap.compress(Bitmap.CompressFormat.JPEG, quality.coerceIn(95, 100), outStream)
            val uprightExif = exif.copy(
                orientationDegrees = 0,
                imageWidth = targetBitmap.width,
                imageHeight = targetBitmap.height
            )
            saveJpegBytes(context, outStream.toByteArray(), fileName, uprightExif)
        } finally {
            if (targetBitmap !== bitmap) targetBitmap.recycle()
        }
    }

    fun saveJpegBytes(
        context: Context,
        jpegBytes: ByteArray,
        fileName: String,
        exif: ExifMetadata
    ): Uri? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            saveJpegScoped(context, jpegBytes, fileName, exif)
        } else {
            saveJpegLegacy(context, jpegBytes, fileName, exif)
        }
    }

    private fun saveJpegScoped(
        context: Context,
        jpegBytes: ByteArray,
        fileName: String,
        exif: ExifMetadata
    ): Uri? {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, RELATIVE_DIR)
            if (exif.imageWidth > 0 && exif.imageHeight > 0) {
                put(MediaStore.Images.Media.WIDTH, exif.imageWidth)
                put(MediaStore.Images.Media.HEIGHT, exif.imageHeight)
            }
            put(MediaStore.Images.Media.ORIENTATION, ((exif.orientationDegrees % 360) + 360) % 360)
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
        return try {
            resolver.openOutputStream(uri)?.use { stream ->
                stream.write(jpegBytes)
                stream.flush()
            }
            writeExifToUri(context, uri, exif)
            resolver.update(uri, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
            uri
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            null
        }
    }

    @Suppress("DEPRECATION")
    private fun saveJpegLegacy(
        context: Context,
        jpegBytes: ByteArray,
        fileName: String,
        exif: ExifMetadata
    ): Uri? {
        val dcim = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DCIM)
        val dir = File(dcim, "M51CrystalCam").apply { if (!exists()) mkdirs() }
        val file = File(dir, fileName)
        FileOutputStream(file).use { it.write(jpegBytes) }

        runCatching {
            val exifIf = ExifInterface(file.absolutePath)
            applyExifTags(exifIf, exif)
            exifIf.saveAttributes()
        }

        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DATA, file.absolutePath)
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
        }
        return context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: Uri.fromFile(file)
    }

    fun saveRawDng(
        context: Context,
        characteristics: CameraCharacteristics,
        captureResult: CaptureResult,
        rawImage: Image,
        orientationDegrees: Int,
        fileName: String,
        description: String = "M51 CrystalClear Pro | IMX682 10-bit RAW"
    ): Uri? {
        val resolver = context.contentResolver
        val exifOrientation = degreesToExifOrientation(orientationDegrees)

        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng")
                put(MediaStore.Images.Media.RELATIVE_PATH, RELATIVE_DIR)
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
            try {
                resolver.openOutputStream(uri)?.use { out ->
                    DngCreator(characteristics, captureResult).use { dng ->
                        dng.setOrientation(exifOrientation)
                        dng.setDescription(description)
                        dng.writeImage(out, rawImage)
                    }
                }
                resolver.update(uri, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
                uri
            } catch (e: Exception) {
                resolver.delete(uri, null, null)
                null
            }
        } else {
            @Suppress("DEPRECATION")
            val dcim = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DCIM)
            val dir = File(dcim, "M51CrystalCam").apply { if (!exists()) mkdirs() }
            val file = File(dir, fileName)
            FileOutputStream(file).use { out ->
                DngCreator(characteristics, captureResult).use { dng ->
                    dng.setOrientation(exifOrientation)
                    dng.writeImage(out, rawImage)
                }
            }
            Uri.fromFile(file)
        }
    }

    private fun writeExifToUri(context: Context, uri: Uri, exif: ExifMetadata) {
        runCatching {
            context.contentResolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                val exifIf = ExifInterface(pfd.fileDescriptor)
                applyExifTags(exifIf, exif)
                exifIf.saveAttributes()
            }
        }
    }

    private fun applyExifTags(exifIf: ExifInterface, exif: ExifMetadata) {
        exifIf.setAttribute(ExifInterface.TAG_MAKE, Build.MANUFACTURER)
        exifIf.setAttribute(ExifInterface.TAG_MODEL, Build.MODEL)
        exifIf.setAttribute(ExifInterface.TAG_SOFTWARE, exif.software.replace("\u00b7", "|").replace("\u2013", "-").replace("\u2014", "-"))
        exifIf.setAttribute(
            ExifInterface.TAG_ORIENTATION,
            degreesToExifOrientation(exif.orientationDegrees).toString()
        )
        exif.iso?.let { exifIf.setAttribute(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, it.toString()) }
        exif.exposureTimeNs?.let { ns ->
            if (ns > 0L) exifIf.setAttribute(ExifInterface.TAG_EXPOSURE_TIME, (ns / 1_000_000_000.0).toString())
        }
        exifIf.setAttribute(ExifInterface.TAG_FOCAL_LENGTH, "${(exif.focalLengthMm * 100).toInt()}/100")
        exifIf.setAttribute(ExifInterface.TAG_F_NUMBER, String.format(Locale.US, "%.1f", exif.aperture))
        exifIf.setAttribute(ExifInterface.TAG_COLOR_SPACE, "1")
        if (exif.imageWidth > 0 && exif.imageHeight > 0) {
            exifIf.setAttribute(ExifInterface.TAG_IMAGE_WIDTH, exif.imageWidth.toString())
            exifIf.setAttribute(ExifInterface.TAG_IMAGE_LENGTH, exif.imageHeight.toString())
            exifIf.setAttribute(ExifInterface.TAG_PIXEL_X_DIMENSION, exif.imageWidth.toString())
            exifIf.setAttribute(ExifInterface.TAG_PIXEL_Y_DIMENSION, exif.imageHeight.toString())
        }
    }

    private fun degreesToExifOrientation(degrees: Int): Int {
        return when (((degrees % 360) + 360) % 360) {
            90 -> ExifInterface.ORIENTATION_ROTATE_90
            180 -> ExifInterface.ORIENTATION_ROTATE_180
            270 -> ExifInterface.ORIENTATION_ROTATE_270
            else -> ExifInterface.ORIENTATION_NORMAL
        }
    }
}
