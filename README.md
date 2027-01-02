# Two-Wheel Legged Search & Rescue Robot (`two-wheel-legged-robot`)

Main repository for our **two-wheel legged search-and-rescue robot** team project.

> **New teammate or AI assistant?** Start with **[HANDOVER.md](HANDOVER.md)** — it contains a copy-paste AI prompt, exact Honor 8X calibration/state, modified USB OTG wiring, verified 10-byte CRC-8 hex test vectors, and the ESP32 integration checklist.

This repository currently contains the **Computer Vision** subsystem (completely offline, air-gapped human detection & tracking on Honor 8X → ESP32). Teammates can add additional subsystems (balance control, mechanical CAD, localization / rescue alert comms, etc.) as the project grows.

## System Architecture

```mermaid
flowchart LR
    subgraph Phone["Honor 8X (Offline, Airplane Mode)"]
        CAM["Camera2 YUV 640x480"] --> YOLO["YOLO11n 320x320 (NCNN / ONNX)"]
        YOLO --> TRK["Human Tracker (class 0) + 300 ms Watchdog"]
        TRK --> OTG["USB OTG Serial (115200 8N1)"]
    end
    OTG -->|"10-byte CRC-8 @ 20 Hz"| RX["ESP32 UART RX + 500 ms Watchdog"]
    subgraph MCU["ESP32 Microcontroller"]
        RX --> BAL["Wheel-Legged Balance Loop (200-1000 Hz)"]
        RX --> RES["Human Locked -> Rescue Beacon / Location Alert"]
    end
```

## Live App Demo

Side-by-side live captures on the **Honor 8X** (`JSN-L22`, Airplane Mode ON, `34.0 °C`) running the exact same YOLO11n `320×320` FP32 model locked to `person` (`class 0`):

| `NCNN: ON` (~9.6 FPS, 105.4 ms avg) | `NCNN: OFF (ONNX)` (~5.7 FPS, 175.0 ms avg) |
| :---: | :---: |
| <img src="docs/images/demo_ncnn.png" width="280" alt="Honor 8X NCNN mode" /> | <img src="docs/images/demo_onnx.png" width="280" alt="Honor 8X ONNX mode" /> |

## Primary Architecture — Phone-Only → ESP32 (No Raspberry Pi Required)

- **Honor 8X** (`JSN-L22`, Kirin 710, Airplane Mode ON, **zero `INTERNET` permission** in Android manifest) runs **Camera2 + YOLO11n (`person`, class `0`)** locally on-device.
- **Onboard rescue tracker** (`RobotTracker.kt`) auto-reads the Honor 8X upright camera FOV from Camera2, estimates **human distance in meters** (pinhole height `H`, clipped ground-plane `G`, or width/crop-safe fallback `W`/`C`), smooths distance & angle with EMA, steers **left/right** and drives **forward** when too far (`> 1.40 m`, turning first when `|angle| ≥ 35°`), holds/arrives in `0.75–1.40 m` (`FLAG_ARRIVED = 0x04`), backs up gently below `0.75 m`, applies thermal FPS throttling (`45 °C` → 10 FPS, `42 °C` → 20 FPS), and enforces a `300 ms` safe-stop watchdog.
- **Live On-Screen Guidance:** `OverlayView` highlights the locked human in green (`HUMAN 89% | 2.1m | R 12°`), draws a horizontal steering arrow from center, and shows an action pill (`MOVE FORWARD`, `FORWARD + LEFT`, `FORWARD + RIGHT`, `TURN LEFT`, `TURN RIGHT`, `TOO CLOSE — BACK UP`, `ARRIVED / HOLD`).
- **Wired USB OTG Serial (`115200 8N1`)** sends a **10-byte little-endian binary packet (`0xAA 0x55 ... CRC-8`)** at `20 Hz` straight to an **ESP32** (`DTR/RTS` kept low so opening serial doesn't reset the board). Supports CP210x, CH340/CH341/CH9102, FTDI, PL2303, and Espressif native USB CDC-ACM (`0x303A`).
- **Live NCNN ON/OFF Benchmark Switch:** Tap the button in the bottom bar to cycle:
  - `NCNN: ON` — C++ NCNN running `model.ncnn.param` / `model.ncnn.bin` (`320×320` FP32)
  - `NCNN: OFF (ONNX)` — ONNX Runtime CPU running `model.onnx` (exact same YOLO11n `320×320` FP32 model)
  - `VISION: OFF` — pauses inference (camera only) and sends safe-stop to the ESP32

### Measured Benchmark on Honor 8X (Kirin 710, Android 10)

Steady-state live HUD benchmark (`320×320` FP32, `4` threads, battery `34.0 °C`, Airplane Mode ON):

| Engine | Avg `inf_ms` (HUD) | Live FPS | Speedup |
|---|---:|---:|---:|
| **`NCNN: ON`** (`model.ncnn`) | **`105.4 ms`** | **`9.6 FPS`** | **`1.50× – 1.76× faster`** |
| **`NCNN: OFF (ONNX)`** (`model.onnx`) | `175.0 – 185.3 ms` | `5.7 FPS` | `1.00× (baseline)` |

*(Cooler idle runs around `31–32 °C` hit `~88–103 ms` / `~10–11 FPS` on NCNN. Reducing input size to `256×256` or switching to NanoDet-Plus/INT8 can raise FPS further.)*

## Optional Mode — Raspberry Pi 3 B+

If you prefer a Linux companion board later, the `pi-vision/` package receives NDJSON detections over USB via `adb forward tcp:5000 localabstract:robot_vision` and forwards the exact same 10-byte CRC-8 UART packet to your balance MCU.

## Project Structure

```text
two-wheel-legged-robot/
├── android-app/                  # Offline Android Kotlin + C++17 NCNN + ONNX Runtime app
│   └── app/src/main/
│       ├── AndroidManifest.xml          # ONLY CAMERA permission (no INTERNET) + USB host filter
│       ├── assets/README_MODELS.txt     # Where model.ncnn.* and model.onnx are generated
│       ├── cpp/                         # yolo_postprocess.h, yolo_ncnn.cpp, jni_bridge.cpp
│       ├── java/com/robotvision/honor8x/
│       │   ├── MainActivity.kt          # Camera2 loop, engine toggle, benchmark HUD, 20 Hz MCU loop
│       │   ├── YoloNcnnDetector.kt      # JNI wrapper for C++ NCNN engine
│       │   ├── OnnxYoloDetector.kt      # ONNX Runtime CPU baseline engine
│       │   ├── RobotTracker.kt          # Human-only tracker + 10-byte CRC-8 packet encoder
│       │   ├── UsbSerialMcuBridge.kt    # Wired USB OTG Serial bridge to ESP32
│       │   ├── UsbSocketServer.kt       # Offline ADB abstract socket for PC/Pi testing
│       │   ├── Camera2Controller.kt     # Anti-blur infinity focus + FPS cap
│       │   ├── OverlayView.kt           # Center crosshair + locked target highlight
│       │   ├── Detection.kt             # Data classes & NDJSON serializer
│       │   └── CocoLabels.kt            # 80 COCO class names
│       └── res/                         # Layout, strings, theme, USB device_filter.xml
├── esp32-firmware/
│   └── rescue_vision_rx/
│       └── rescue_vision_rx.ino         # Arduino/ESP32 receiver + CRC-8 + 500 ms watchdog
├── docs/images/                  # Live Honor 8X NCNN vs ONNX demo screenshots
├── pi-vision/                    # Optional Raspberry Pi 3 B+ Python package (stdlib core)
├── tools/
│   ├── setup_android_deps.py     # Downloads NCNN Android SDK & exports YOLO NCNN + ONNX models
│   ├── calibrate_distance.py     # One-step distanceScale calibration helper
│   ├── mock_phone_server.py      # Simulates phone NDJSON stream over localhost
│   └── test_windows_adb.ps1      # Windows ADB check, APK install, forward helper
├── tests/
│   ├── test_pi_vision.py         # Unit, loopback TCP, CRC-8 & Android static checks
│   └── test_yolo_postprocess.cpp # C++17 letterbox, dual-layout decode & NMS tests
├── SETUP_GUIDE.md                # Detailed phone, build & optional Pi deployment guide
└── LICENSE                       # MIT License
```

## Setup & Build

### 1. Download NCNN Android SDK & Export Models
*(Large model weights and prebuilt SDK binaries are excluded from Git via `.gitignore`.)*

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install ultralytics ncnn pnnx onnx onnxruntime
python tools/setup_android_deps.py --model yolo11n.pt --imgsz 320
```

This installs the NCNN Android SDK to `android-app/app/src/main/cpp/ncnn-android/` and exports both `model.ncnn.param`/`model.ncnn.bin` and `model.onnx` into `android-app/app/src/main/assets/`.

### 2. Build & Install the Android App
- Open `android-app/` in Android Studio (or build via Gradle CLI with JDK 17, Android SDK 34, CMake `3.22.1`, and NDK `30.0.16248370` matching NCNN `20261020`).
- Install & launch on the connected Honor 8X:
  ```powershell
  .\tools\test_windows_adb.ps1 -InstallApk .\android-app\app\build\outputs\apk\debug\app-debug.apk -Launch
  ```

### 3. Wire & Flash the ESP32
Open `esp32-firmware/rescue_vision_rx/rescue_vision_rx.ino` in Arduino IDE / PlatformIO and flash your ESP32:
- **Direct USB (`#define USE_UART2 0`, default):** Honor 8X → micro-USB OTG adapter → ESP32 USB port *(keep motors/MCU powered by your robot battery)*.
- **USB-to-TTL (`#define USE_UART2 1`, keeps Serial Monitor free):** Adapter `TX → GPIO 16 (RX2)`, `RX → GPIO 17 (TX2)`, `GND → GND`. **Leave adapter `5V` disconnected.**

Packet format (`10` bytes, little-endian `<BBBhhHB` @ `115200 8N1`):
`[0xAA, 0x55, flags, v_mm_s (i16), yaw_mrad_s (i16), height_mm (u16), crc8 (poly 0x07, init 0x00 over bytes 2..8)]`
- `flags` bit `0`: `HUMAN_LOCKED` (`GPIO 2` LED turns ON)
- `flags` bit `1`: `STALE` / watchdog safe-stop
- `flags` bit `2`: `ARRIVED` (human centered inside `0.75–1.40 m` stop band)

Optional distance calibration (e.g., standing `2.0 m` away when app shows `2.35 m`):
```bash
python tools/calibrate_distance.py --true-dist-m 2.0 --measured-dist-m 2.35
```
*(Pre-calibrated on Honor 8X: `distanceScale = 0.917`, `assumedPersonWidthM = 0.45 m`, verified live at `2.03 m` vs true `2.00 m` and `ARRIVED` at `1.00 m`.)*

### 4. Run Tests
```bash
python -m unittest discover -s tests -v
```

## License

MIT License — see [LICENSE](LICENSE).
