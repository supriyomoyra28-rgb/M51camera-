# M51 CrystalClear Pro

A camera app for the Samsung Galaxy M51 (SM-M515F), written in Kotlin with Jetpack Compose and Camera2, plus some C++.

## Install

1. Download the APK from [Releases](https://github.com/supriyomoyra28-rgb/M51camera-/releases/latest).
2. Open it and, if Android asks, allow installs from that source.
3. Start the app and allow camera access.

You need Android 8.0 or newer. The app is built around the M51's cameras, so it may not work properly on other phones.

## What it does

- Photo, Portrait (background blur), Night and Long Exposure modes
- Zoom from 0.5x (ultra-wide camera) to 10x (digital)
- 10-bit RAW (DNG) saved next to the JPEG
- Manual ISO, shutter and focus on the main camera
- White balance and exposure compensation
- Colour looks from `.cube` 3D LUTs, and tuning profiles from XML
- Grid, level, histogram, zebra, focus peaking and QR scanning

Photos are saved in `DCIM/M51CrystalCam`.

## What the M51's cameras give apps

The M51 is sold with a 64 MP main camera and a 32 MP front camera, but other apps get less than that. These values come from the app's **Probe** button on an SM-M515F with Android 12 (API 31), on 21 December 2026.

| ID | Camera | Largest photo | Focus | Manual ISO and shutter |
|---|---|---|---|---|
| 0 | Main, f/1.8 | 4624 × 3468 (16 MP) | Autofocus, from 10 cm | ISO 40–2560, up to 0.53 s |
| 2 | Ultra-wide, f/2.2 | 4000 × 3000 (12 MP) | Fixed | No |
| 1 | Front, f/2.2 | 3264 × 2448 (8 MP) | Fixed | No |
| 3 | Front, smaller image, f/2.2 | 2640 × 1980 (5 MP) | Fixed | No |

All four offer 10-bit RAW at the same size. The app doesn't use ID 3.

This means:

- **There are no true 64 MP or 32 MP photos.** The "64MP Upscaled" and "32MP Upscaled" settings enlarge a 16 MP or 8 MP photo. The file is bigger, but the camera captures no extra detail.
- **The macro and depth cameras aren't available.** Close-ups use the main camera.
- **There's no telephoto camera.** Zoom above 1x is digital.
- **There's no optical stabilisation.**
- **A single exposure can't be longer than 0.53 s.** Long Exposure mode combines 6 to 12 shorter photos instead.

## Import your own looks

Tap the palette icon to open the colour panel.

**LUTs (Import .cube):** use 3D `.cube` files with a size from 2 to 65 and values from 0 to 1. Put a space, not a tab, after `LUT_3D_SIZE`.

**Profiles (Load XML):** only this app's own format works. GCam config files don't. To make a profile:

1. Tap **Save XML**.
2. Edit the file in `Documents/M51ProCam/Configs`.
3. Tap **Load XML** and pick it.

Keep every tone-curve value between 0 and 1, because other values can stop the camera from working. `SuperResFrames`, `IsoBiasMultiplier`, `HighlightProtection` and `AwbGains` have no effect yet.

## Build

The Android project is in `M51CrystalClearProCam/`. To build it you need:

- JDK 17
- Gradle 8.9 (the project has no `gradlew`)
- Android SDK platform 35, NDK 26.3.11579264 and CMake 3.22.1, with `ANDROID_HOME` set to the SDK folder

```sh
cd M51CrystalClearProCam
gradle assembleDebug
```

The APK is written to `app/build/outputs/apk/debug/`. It's signed with your own debug key, so it won't install over a released version.

> **Version 5.5.0-phase2 doesn't compile as it is.** In `CameraCharacteristicsHelper.kt`, line 59, change `full64MpJpegSize.height()` to `full64MpJpegSize.height`.

## Release

Every push to `main` runs `.github/workflows/build.yml`. It builds the project and publishes the APK as a public release named after `versionName`.

- Raise `versionCode` and `versionName` in `M51CrystalClearProCam/app/build.gradle.kts` first. Pushing the same version again replaces the published APK.
- Other branches and pull requests aren't built automatically. To test one, run the workflow by hand and leave **Publish a public GitHub Release** unticked. The APK is attached to the run.
- The APK is signed with four repository secrets: `KEYSTORE_BASE64`, `KEYSTORE_PASSWORD`, `KEY_ALIAS` and `KEY_PASSWORD`. The key must never be committed.

## Developer notes

- **Run the probe again:** tap **Probe** in the top bar. It saves `camera_probe.txt` in `Android/data/com.m51.crystalclear.camera/files/` and opens the share menu.
- **Capture timings:** the app adds them to `bench_baseline.txt` in the same folder, with memory use and battery temperature.
- **Frame rate:** on the main camera, full-size JPEG and YUV reach 20 fps, and RAW reaches 30 fps.
- **Burst capture:** on the main camera, Android guarantees preview + full-size JPEG + full-size RAW together. It doesn't guarantee preview + full-size JPEG + full-size YUV, so keep a fallback for that.
