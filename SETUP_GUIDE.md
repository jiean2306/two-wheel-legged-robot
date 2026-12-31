# Step-by-Step Setup & Deployment Guide

Follow these steps in order when you are ready to deploy on your **Honor 8X**, **Raspberry Pi 3 B+**, and **two-wheel legged robot**.

---

## 1. Prepare the Spare Honor 8X (One-Time)

1. **Factory reset** the phone (cleanest), skip Huawei/Google sign-in, leave the SIM slot empty.
2. Enable **Airplane Mode** (Wi-Fi, Bluetooth, and cellular all OFF).
3. Set **Screen lock** to **None** (or Swipe) so the Pi can launch the app on boot.
4. Go to **Settings → About phone** and tap **Build number** 7 times to enable **Developer options**.
5. Inside **Developer options**, enable:
   - **USB debugging**
   - **Allow ADB debugging in charge only mode** *(important on EMUI—prevents ADB dropping on replug/reboot)*
   - **Stay awake** *(optional; use the in-app **Dim Screen** button to prevent heat)*
6. Inside **Settings → Battery → App launch**, set **Honor8X Vision** (after installing) to **Manage manually** (enable auto-launch, secondary launch, and run in background).

---

## 2. Download NCNN & Export YOLO Model (On Your PC)

Run from the project root:

```bash
pip install ultralytics ncnn
python tools/setup_android_deps.py --model yolo11n.pt --imgsz 320
```

This automatically:
- Downloads the latest CPU-optimized `ncnn-*-android.zip` from Tencent/ncnn and installs it to `android-app/app/src/main/cpp/ncnn-android/`.
- Exports `yolo11n.pt` at `320×320` (`half=False`) and copies `model.ncnn.param` and `model.ncnn.bin` into `android-app/app/src/main/assets/`.

*(For a custom-trained model, pass `--model path/to/best.pt`. If you change the number of classes from 80, update `CocoLabels.kt` to match.)*

---

## 3. Build & Install the Android App

1. Open the **`android-app/`** folder in **Android Studio** (make sure NDK and CMake `3.22.1` are installed via SDK Manager → SDK Tools).
2. Let Gradle sync, then build: **Build → Build Bundle(s) / APK(s) → Build APK(s)**.
   Output APK: `android-app/app/build/outputs/apk/debug/app-debug.apk`.
3. Plug your Honor 8X into your PC with a **micro-USB data cable** (not charge-only), accept the **"Always allow from this computer"** prompt, and run:
   ```powershell
   .\tools\test_windows_adb.ps1 -InstallApk .\android-app\app\build\outputs\apk\debug\app-debug.apk -Launch
   ```
4. Grant **CAMERA** permission on the phone screen.
5. Verify live detections from your PC before moving to the Pi:
   ```powershell
   python pi-vision\main.py --no-adb --port 5000 --target-class 0 --verbose
   ```

---

## 4. Deploy to Raspberry Pi 3 B+

1. Copy the **`pi-vision/`** folder to `/home/pi/pi-vision` on your Raspberry Pi 3 B+.
2. Plug the Honor 8X into a Pi USB port using a short, strain-relieved **USB-A to micro-USB data cable**.
3. Run the installer:
   ```bash
   cd /home/pi/pi-vision
   chmod +x install_pi.sh test_adb_link.sh main.py
   ./install_pi.sh
   ```
4. Accept **"Always allow from this computer"** on the Honor 8X screen once when prompted by `adb`.
5. Run diagnostics:
   ```bash
   ./test_adb_link.sh
   ```
6. Start and inspect the background service:
   ```bash
   sudo systemctl start robot-vision.service
   journalctl -u robot-vision.service -f
   ```

---

## 5. Protocol & MCU UART Reference

### Phone → Pi NDJSON (over `localabstract:robot_vision`)
```json
{"seq":12,"ts_ms":1735000123456,"fps":21.5,"inf_ms":34.2,"img_w":480,"img_h":640,"action":"FORWARD_RIGHT","objs":[{"cls":0,"label":"person","conf":0.89,"cx":0.612,"cy":0.520,"w":0.210,"h":0.440,"dist_m":2.42,"yaw_deg":11.5}]}
```
All coordinates are normalized `[0.0, 1.0]` in the upright frame; `dist_m` and `yaw_deg` are populated for person detections (`class 0`).

### Distance Estimation & Move-Towards-Human Policy
- Camera FOV is auto-detected from Android Camera2 lens metadata (safe portrait fallback: `53° × 67°`).
- Method tags on HUD: `H` (full-body height), `G` (ground-plane feet, when `cameraHeightM > 0.05` and feet visible), `W` (clipped width fallback), `C` (side-clipped safe min estimate).
- Default thresholds (configurable via `SET_DIST <target_m> [scale]`):
  - `> 1.40 m`: `FORWARD` / `FORWARD_LEFT` / `FORWARD_RIGHT` (if `|yaw| >= 35°`, rotates first with `v = 0`)
  - `0.75 – 1.40 m`: `TURN_LEFT` / `TURN_RIGHT` if `|yaw| >= 5°`, else `ARRIVED` (`FLAG_ARRIVED = 0x04`)
  - `< 0.75 m`: `BACK_UP` gently (max `0.20 m/s`)
- Calibrate with a tape measure: `python tools/calibrate_distance.py --true-dist-m 2.0 --measured-dist-m <shown>` (or omit `--measured-dist-m` to sample live over ADB).

### Pi → Phone Commands (newline-terminated ASCII)
| Command | Effect |
|---|---|
| `PING` | Replies `{"type":"pong","ts_ms":...}` |
| `SET_FPS <1..30>` | Caps detection frame rate (used automatically for thermal throttling) |
| `SET_CONF <0.05..0.95>` | Updates minimum detection confidence |
| `SET_CLASSES <csv\|all>` | Filters reported COCO class IDs (e.g. `SET_CLASSES 0,32` or `SET_CLASSES all`) |
| `SET_DIM <0\|1>` | Dims screen & disables preview rendering to save power/heat |
| `SET_DIST <target_m> [scale]` | Updates stopping distance (`0.4–8.0 m`) and calibration scale (`0.2–3.0`) |
| `SET_CAM_HEIGHT <meters>` | Sets camera height above floor (`0–2.5 m`) for ground-plane fallback |

### Pi / Phone → Balance MCU UART Binary Packet (10 bytes, little-endian `<BBBhhHB`)
| Byte(s) | Type | Field | Notes |
|---|---|---|---|
| `0` | `u8` | `0xAA` | Sync header byte 1 |
| `1` | `u8` | `0x55` | Sync header byte 2 |
| `2` | `u8` | `flags` | Bit 0 = `target_locked`, Bit 1 = `stale`, Bit 2 = `arrived` |
| `3..4` | `i16` | `v_mm_s` | Forward velocity setpoint (`mm/s`, `+forward`) |
| `5..6` | `i16` | `yaw_mrad_s` | Yaw rate setpoint (`mrad/s`, `+CCW/left`) |
| `7..8` | `u16` | `height_mm` | Nominal chassis/leg height (`mm`) |
| `9` | `u8` | `crc8` | CRC-8 (poly `0x07`, init `0x00`) over bytes `2..8` |

Pass `--mcu-port /dev/ttyAMA0` (or `/dev/ttyUSB0`) in `robot-vision.service` when wired to your STM32/ESP32/Teensy.

---

## 6. Hardware & Reliability Tips

- **Power budget:** The Pi 3 B+ shares a `1.2 A` USB current limit across all 4 USB ports. Power the Pi from a solid `5 V / 3 A+` buck converter and check `vcgencmd get_throttled` (should report `0x0`). If undervoltage occurs under load, feed phone `5 V` directly from your buck converter (with shared GND) and route only USB `D+/D-` to the Pi.
- **Vibration:** Zip-tie or clamp the micro-USB connector housing to the chassis so balancing oscillations do not wiggle the plug.
- **Weight & CoM:** The Honor 8X weighs `175 g`—mount it near the robot's centerline and low enough not to fight the inner balance controller.
- **Heat:** Use the **Dim Screen** button (or send `SET_DIM 1`). `pi-vision/main.py` automatically drops phone FPS from `20` to `10` at `45 °C` and restores it at `42 °C`.
- **Balance loop safety:** Keep the `200–1000 Hz` IMU balance loop on your dedicated MCU (STM32/ESP32/Teensy). If the Pi stops receiving frames for `>300 ms`, `pi-vision` automatically sends `v=0, yaw=0` with the `stale` flag set.
