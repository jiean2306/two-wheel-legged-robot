# Collaborator & AI Handover Guide (`two-wheel-legged-robot`)

> **Purpose:** Complete, self-contained technical specification of what is **already built, calibrated, and installed on the Honor 8X** and what **needs to be implemented/integrated on the ESP32** for our two-wheel legged search-and-rescue robot. Hand this file directly to your AI coding assistant.

---

## 0. Copy-Paste Prompt for Your AI Assistant

```text
Read HANDOVER.md, esp32-firmware/rescue_vision_rx/rescue_vision_rx.ino, and
android-app/app/src/main/java/com/robotvision/honor8x/RobotTracker.kt in this repo.

The Honor 8X Android app is already built, calibrated, and installed (offline YOLO11n
NCNN human detection -> monocular distance + steering -> 10-byte CRC-8 UART packets
at 115200 8N1, 20 Hz over USB OTG). Do NOT add android.permission.INTERNET, do NOT
change the 10-byte packet format without syncing Kotlin/Arduino/Python, and do NOT
use the phone IMU for the balance loop.

Help me implement the ESP32 side (wheel-legged balance controller using a dedicated
IMU wired directly to the ESP32, consuming cmd_v_m_s / cmd_yaw_rad_s /
cmd_leg_height_m / human_locked / human_arrived / vision_stale safely with slew-rate
limiting and rescue alert logic).
```

---

## 1. System Boundary (Who Owns What)

| Subsystem | Hardware | Responsibilities |
|---|---|---|
| **Vision & Target Tracking (Done)** | **Honor 8X** (`JSN-L22`, Airplane Mode, offline) | Camera2 `640×480` → YOLO11n `320×320` (COCO `class 0 = person` only) → monocular distance + box-size fusion → left/right steering & speed setpoints → `300 ms` watchdog → `10`-byte CRC-8 binary packets over USB OTG Serial @ `20 Hz` |
| **Balance Control & Rescue Actions (To Build)** | **ESP32** + **dedicated I2C/SPI IMU** | `200–1000 Hz` two-wheel legged balance loop (LQR/PID) + motor/leg drivers + UART RX parser (`rescue_vision_rx.ino`) + slew-rate limiting on vision commands + `500 ms` failsafe watchdog + rescue alert/beacon |
| **Optional Companion** | **Raspberry Pi 3 B+** (`pi-vision/`) | **Not used** in the primary Phone → ESP32 setup. Kept only as an optional alternative via `adb forward` |

> [!CAUTION]
> **Do NOT use the Honor 8X's built-in IMU (`LSM6DS3`) for two-wheel balancing.** Android `SensorManager` → JVM/Kotlin → USB OTG Serial adds `10–40 ms` of jitter (especially under YOLO CPU load), which will destabilize an inverted pendulum. Use a dedicated I2C/SPI IMU (e.g. `MPU6050`, `ICM-42688-P`, `BMI088`, or `BNO085`) wired directly to the **ESP32**.

---

## 2. Exact Phone State (Already Built, Calibrated & Installed)

### Hardware & OS
- **Device:** Honor 8X (`JSN-L22`, Kirin 710: 4× Cortex-A73 @ 2.2 GHz + 4× A53, `arm64-v8a`, weight `175 g`)
- **OS & Privacy:** Android 10 / EMUI 10, no SIM card, no accounts, **Airplane Mode ON**
- **Permissions (`AndroidManifest.xml`):** **`android.permission.CAMERA` ONLY** — strictly NO `android.permission.INTERNET`, no storage, no cloud uploads. Frames stay in RAM only.
- **USB Host Filter (`res/xml/device_filter.xml`):** Auto-matches ESP32 USB-UART bridges & native CDC-ACM.
- **Real Auto-Detected Upright FOV (`Camera2Controller.kt`):** **`51.7° HFOV × 65.8° VFOV`** (`640×480`, `sensorRot=90°` → upright `480×640`). Fallback if HAL omits lens metadata: `53.0° × 67.0°`.

### Bundled Models & Performance (`320×320` FP32 YOLO11n, locked to `class 0 = "person"`)
The bottom button on the Honor 8X screen cycles between three modes:
1. **`NCNN: ON`** *(default, primary)* — C++ NCNN (`model.ncnn.param` / `model.ncnn.bin`), pinned to 4× Cortex-A73 big cores (`powersave=2`, `threads=4`, Vulkan OFF, FP16 arithmetic OFF for ARMv8.0). Measured live: **`~9.4–10.7 FPS`, `~91–106 ms` avg** (`31–34 °C`).
2. **`NCNN: OFF (ONNX)`** *(benchmark baseline)* — ONNX Runtime CPU (`model.onnx`, same YOLO11n FP32 model). Measured live: **`~5.7 FPS`, `~175–185 ms` avg**.
3. **`VISION: OFF`** — Pauses inference (camera preview only) and immediately sends safe-stop packets (`v=0, yaw=0, STALE`) to the ESP32.

*(Thermal protection: automatically throttles to `10 FPS` at `45.0 °C` and restores `20 FPS` at `42.0 °C`. Use **Dim Screen** to cut heat/battery drain during robot runs.)*

### Calibrated Distance & Tracker Constants (`RobotTracker.kt`)
All constants below are already baked into the installed APK and synced with `pi-vision/robot_vision/tracker_controller.py`:

| Constant | Value | Meaning |
|---|---|---|
| `targetClassId` | `0` | COCO `"person"` only |
| `minConf` | `0.40f` | Minimum detection confidence |
| `distanceScale` | **`0.917f`** | **Calibrated live on Honor 8X at `2.00 m`** (raw median was `2.18 m` → post-cal median **`2.03 m`**, `+1.5%` error) |
| `assumedPersonHeightM` | `1.70f` | Standing full-body reference height (`m`) |
| `assumedPersonWidthM` | **`0.45f`** | Natural torso/hip width (`m`); verified safe across `1.0–2.0 m` (`~1.01 m` relaxed stance at `1.0 m`, `~0.77 m` conservative if arms spread) |
| `cameraHeightM` | `0.0f` | Optional; set `> 0.05` (via `SET_CAM_HEIGHT`) to enable ground-plane foot distance (`G`) |
| `targetDistanceM` | `1.20f` | Desired stopping distance (`m`) |
| `distDeadbandM` | `0.20f` | `> 1.40 m` = too far → move forward |
| `tooCloseDistanceM` | `0.75f` | `< 0.75 m` = too close → gently back up |
| `yawDeadbandRad` | `0.087f` | `~5°` centered deadband (`yaw_rate = 0`) |
| `turnFirstAngleRad` | `0.61f` | `~35°` — if human is far off-axis, rotate in place first (`v = 0`) |
| `kpLinearM` / `kpYaw` | `0.55f` / `1.8f` | Proportional gains (`m/s per m`, `rad/s per rad`) |
| `maxForwardVelMS` | `0.65f` | Max forward speed (`m/s`) |
| `maxReverseVelMS` | `0.20f` | Max reverse speed (`m/s`) |
| `maxYawRateRadS` | `1.2f` | Max yaw rate (`rad/s`) |
| `nominalLegHeightM` | `0.24f` | Nominal chassis height command (`m`) |
| `emaAlpha` | `0.35f` | EMA smoothing factor on distance & yaw angle |
| `watchdogTimeoutMs` | `300L` | Phone sends `STOP_STALE` if detection age exceeds `300 ms` |

### Distance Estimation Fusion Modes (Shown on HUD)
- **`H`** — Full unclipped standing body (`!topClipped && !bottomClipped && w <= 0.75 * h`): pinhole height.
- **`G`** — Top-clipped with feet visible and `cameraHeightM > 0.05`: `min(zHeight, zGround)`.
- **`W`** — Clipped vertically OR wide/crouched/lying-down (`w > 0.75 * h`): `min(zHeight, zWidth)` *(ensures bigger box always estimates closer)*.
- **`C`** — Vertically AND side-clipped close-up: `min(zHeight, zWidth)`.

### Action States (`MoveAction`)
| Distance | Angle `|yaw|` | Action | `v` | `yaw_rate` | `FLAG_ARRIVED` |
|---|---|---|---|---|---|
| Frame stale `> 300 ms` | any | `STOP_STALE` | `0` | `0` | `0` |
| No person detected | any | `SEARCH` | `0` | `0` | `0` |
| `> 1.40 m` (too far) | `≥ 35°` | `TURN_LEFT` / `TURN_RIGHT` | `0` | `±kp * yaw` | `0` |
| `> 1.40 m` (too far) | `5° – 35°` | `FORWARD_LEFT` / `FORWARD_RIGHT` | `kp * (d - 1.2) * cos(yaw)` *(min scale `0.3`)* | `±kp * yaw` | `0` |
| `> 1.40 m` (too far) | `< 5°` | `FORWARD` | `kp * (d - 1.2)` | `0` | `0` |
| `0.75 – 1.40 m` (stop band) | `≥ 5°` | `TURN_LEFT` / `TURN_RIGHT` | `0` | `±kp * yaw` | `0` |
| `0.75 – 1.40 m` (stop band) | `< 5°` | **`ARRIVED`** | `0` | `0` | **`1`** |
| `< 0.75 m` (too close) | any | `BACK_UP` | `kp * (d - 0.75)` *(capped `-0.20`)* | `±kp * yaw` or `0` | `0` |

### Supported USB-Serial Chips (`UsbSerialMcuBridge.kt` + `device_filter.xml`)
- Silicon Labs CP210x (`VID 0x10C4` / `4292`)
- WCH CH340 / CH341 / CH9102 (`VID 0x1A86` / `6790`)
- FTDI FT232R / FT231X (`VID 0x0403` / `1027`)
- Prolific PL2303 (`VID 0x067B` / `1659`)
- Espressif native USB CDC-ACM — ESP32-S2/S3/C3/C6 (`VID 0x303A` / `12346`)
- `DTR = false` and `RTS = false` are explicitly set low on open so the ESP32 does **not** reset into bootloader mode.

---

## 3. Physical Wiring (Honor 8X ↔ ESP32)

> [!IMPORTANT]
> Micro-USB phones only enter **USB Host (OTG) mode** when the micro-USB **ID pin (pin 4)** is shorted to GND. Use a **micro-USB OTG adapter** on the Honor 8X end (not a plain micro-USB cable).

### Option A — Direct USB (`#define USE_UART2 0`, current default)
```text
Honor 8X ──> [Micro-USB OTG adapter] ──> [Modified USB-A to USB-C data cable] ──> ESP32 (battery-powered)
```
Inside the modified cable:
- **Red (`+5V / VBUS`):** **CUT & insulated on both ends** (prevents the phone and robot 5V rail from fighting).
- **Black (`GND`):** **Keep connected** (common reference).
- **Green (`D+`) & White (`D-`):** **Keep connected** (USB data).
- **Bare copper (shield/drain):** **Keep connected** (reduces motor EMI; torn blue foil does not need replacing for a short stripped section — just tape/heat-shrink neatly and route away from motor wires).

**CP2102/CH340 caveat:** Some cheap ESP32 DevKits power their USB-UART chip *only* from USB `VBUS`. If the ESP32 is battery-powered and the Honor 8X HUD stays stuck on **`ESP32: NO USB`**, that board needs VBUS on the USB chip — either test carefully with VBUS connected (only if board has a blocking diode) or use **Option B** below.

### Option B — USB-to-TTL Adapter on UART2 (`#define USE_UART2 1`, keeps Serial Monitor free)
```text
Honor 8X ──> [Micro-USB OTG] ──> [USB-to-TTL (CP2102/CH340/FTDI)]
                                    TX  ──> ESP32 GPIO 16 (RX2)
                                    RX  ──> ESP32 GPIO 17 (TX2)
                                    GND ──> ESP32 GND
                                    5V  ──> LEAVE DISCONNECTED
```
Guaranteed safe on **every** ESP32 board (the phone only powers the tiny TTL chip), and keeps the ESP32's main USB `Serial` free for debugging at `115200`.

### First-Time Phone Connection Check
1. Flash `esp32-firmware/rescue_vision_rx/rescue_vision_rx.ino` to the ESP32 **before** plugging into the phone.
2. Power on the ESP32 from the robot battery/buck converter.
3. Open **Honor8X Vision**, plug in the cable, check **"Always open..."**, tap **OK**.
4. Confirm HUD shows **`ESP32: OK 115200`**. Point camera at a person → **`GPIO 2` onboard LED turns ON** when locked, OFF when pointing away.

---

## 4. Binary UART Protocol Contract (`115200 8N1`, `10` bytes, Little-Endian `<BBBhhHB`, `20 Hz`)

| Byte(s) | Type | Field | Range / Units / Notes |
|---|---|---|---|
| `0` | `u8` | `HEADER_1` | Always `0xAA` |
| `1` | `u8` | `HEADER_2` | Always `0x55` |
| `2` | `u8` | `flags` | Bit `0` (`0x01`) = `HUMAN_LOCKED`<br>Bit `1` (`0x02`) = `STALE` (watchdog/paused)<br>Bit `2` (`0x04`) = `ARRIVED` (centered in `0.75–1.40 m`) |
| `3..4` | `i16` | `v_mm_s` | Linear velocity in `mm/s` (**`+` = forward**, **`-` = reverse**) |
| `5..6` | `i16` | `yaw_mrad_s` | Yaw rate in `mrad/s` (**`+` = LEFT / CCW**, **`-` = RIGHT / CW**) |
| `7..8` | `u16` | `height_mm` | Nominal chassis/leg height in `mm` (default `240`) |
| `9` | `u8` | `crc8` | CRC-8 (**poly `0x07`, init `0x00`**, no reflect/xorout) over **bytes `[2..8]`** (7 bytes) |

### Verified Hex Test Vectors (from `pi-vision/robot_vision/mcu_bridge.py`)
Use these to unit-test any ESP32 decoder byte-for-byte:
```text
FORWARD_RIGHT (v=+0.250 m/s, yaw=-0.500 rad/s, h=0.240 m, locked=1, stale=0, arrived=0):
  AA 55 01 FA 00 0C FE F0 00 41   (crc8 = 0x41)

ARRIVED       (v=0.000 m/s, yaw=0.000 rad/s, h=0.240 m, locked=1, stale=0, arrived=1):
  AA 55 05 00 00 00 00 F0 00 BE   (crc8 = 0xBE)

SAFE_STOP     (v=0.000 m/s, yaw=0.000 rad/s, h=0.240 m, locked=0, stale=1, arrived=0):
  AA 55 02 00 00 00 00 F0 00 AD   (crc8 = 0xAD)
```

---

## 5. What Needs to Be Built on the ESP32

Starter receiver sketch: **[`esp32-firmware/rescue_vision_rx/rescue_vision_rx.ino`](esp32-firmware/rescue_vision_rx/rescue_vision_rx.ino)**.

Already implemented and ready to use:
- Non-blocking byte-by-byte frame sync (`0xAA 0x55`)
- CRC-8 (`poly 0x07, init 0x00`) verification + `crc_error_count`
- Local `500 ms` failsafe watchdog (resets `cmd_v_m_s = 0`, `cmd_yaw_rad_s = 0`, `human_locked = false`, `human_arrived = false`, `vision_stale = true`)
- `GPIO 2` status LED (`HIGH` when `human_locked`)
- Thread-ready `volatile` outputs:
  - `volatile float cmd_v_m_s` (`+` forward, `-` reverse)
  - `volatile float cmd_yaw_rad_s` (`+` left/CCW, `-` right/CW)
  - `volatile float cmd_leg_height_m` (nominal `0.24f`)
  - `volatile bool human_locked`
  - `volatile bool human_arrived`
  - `volatile bool vision_stale`

### Two Hooks to Implement
1. **`[Balance Controller Hook]`** (`loop()`):
   - Feed `cmd_v_m_s`, `cmd_yaw_rad_s`, and `cmd_leg_height_m` as outer-loop targets into your **200–1000 Hz dedicated-IMU balance controller** (LQR/PID).
   - **Important — slew-rate limit the vision commands!** Phone NCNN inference updates at `~10 Hz` (sent at `20 Hz`), so raw target transitions step suddenly. Clamp `dv/dt` (e.g. `0.5–1.0 m/s²`) and `dyaw/dt` so the robot leans smoothly instead of jerking or tipping.
   - **Important — safe-stop ≠ motor disable!** When `vision_stale` is `true` or `human_locked` is `false`, command **zero velocity (`v = 0, yaw = 0`) while keeping active balance running** so the robot stands still upright instead of collapsing.
   - **Concurrency:** Keep `poll_vision_serial()` non-blocking (never use `delay()` in the balance loop). For cleanest real-time timing on dual-core ESP32, pin the balance loop + IMU to **Core 1** and UART RX / rescue comms to **Core 0** via FreeRTOS tasks (copy the `volatile` setpoints atomically with a tiny critical section or struct).
2. **`[Rescue Alert Hook]`** (`handle_packet()` / state machine):
   - Trigger buzzer / beacon / GPS+LoRa alert when `human_arrived` stays `true` for a debounce window (e.g. `>= 500–1000 ms`, `10–20` consecutive packets) to avoid false triggers from transient detections.
   - Optional: add an autonomous **search-spin / patrol** behavior when `!human_locked && !vision_stale` (remember to keep it slow so the camera doesn't motion-blur).

---

## 6. Editing/Rebuilding the Android App & Live ADB Debugging

### Key File Map
- `android-app/app/src/main/java/com/robotvision/honor8x/RobotTracker.kt` — Distance estimation (`H`/`G`/`W`/`C`), move-towards-human policy, EMA filter, `10`-byte CRC-8 encoder.
- `android-app/app/src/main/java/com/robotvision/honor8x/MainActivity.kt` — Camera2 loop, NCNN/ONNX/OFF toggle, `20 Hz` MCU TX loop, thermal throttle, HUD, ADB command handler.
- `android-app/app/src/main/java/com/robotvision/honor8x/OverlayView.kt` — Green locked box, `BOX %`, steering arrow, HUD-inset label clamp, directional action pill.
- `android-app/app/src/main/java/com/robotvision/honor8x/UsbSerialMcuBridge.kt` — USB OTG Host permission & serial bridge (`DTR/RTS=false`).
- `android-app/app/src/main/java/com/robotvision/honor8x/Camera2Controller.kt` — Fixed infinity focus, anti-blur FPS range, upright FOV auto-detection.
- `android-app/app/src/main/cpp/` — `yolo_ncnn.cpp`, `yolo_postprocess.h`, `jni_bridge.cpp`, `CMakeLists.txt`.
- `esp32-firmware/rescue_vision_rx/rescue_vision_rx.ino` — ESP32 UART RX receiver.
- `tools/setup_android_deps.py` — Downloads NCNN SDK & exports YOLO11n NCNN + ONNX (models & SDK are `.gitignore`d).
- `tools/calibrate_distance.py` — One-step tape-measure calibration helper.
- `tests/test_pi_vision.py` — 20 automated checks (protocol, distance fusion, controller, CRC-8, loopback, manifest offline check, JNI symbol match, Kotlin/Python calibration sync).

### Rebuilding the APK (Only Needed If Modifying the Phone App)
Required toolchain: **JDK 17**, **Android SDK 34**, **CMake `3.22.1`**, **NDK `30.0.16248370`**, **Gradle `8.9`**.
```bash
python -m venv .venv
# activate .venv, then:
pip install ultralytics ncnn pnnx onnx onnxruntime
python tools/setup_android_deps.py --model yolo11n.pt --imgsz 320
gradle -p android-app assembleDebug --no-daemon
adb install -r android-app/app/build/outputs/apk/debug/app-debug.apk
```
*(No rebuild is needed if you are only developing the ESP32 firmware — the Honor 8X already has the calibrated APK installed.)*

### Live ADB Inspection & Runtime Tuning (Optional, PC ↔ Phone)
*(Note: on Windows, port `5000` can fail with `WinError 10013` — use port **`15000`** instead.)*
```powershell
adb forward tcp:15000 localabstract:robot_vision
python tools/calibrate_distance.py --port 15000 --true-dist-m 2.0
```
Runtime ASCII commands accepted over `localabstract:robot_vision` (newline-terminated):
- `PING` → replies `{"type":"pong","ts_ms":...}`
- `SET_FPS <1..30>` | `SET_CONF <0.05..0.95>` | `SET_CLASSES <csv|all>`
- `SET_DIM <0|1>` | `SET_ENGINE <ncnn|onnx|off>`
- `SET_DIST <target_m> [scale]` | `SET_CAM_HEIGHT <meters>`

### Non-Negotiable Invariants (Verify With `python -m unittest discover -s tests -v`)
1. **Never** add `android.permission.INTERNET` to `AndroidManifest.xml`.
2. Keep `FLAG_ARRIVED = 0x04` and the `10`-byte `<BBBhhHB` CRC-8 format synced across `RobotTracker.kt`, `rescue_vision_rx.ino`, and `pi-vision/robot_vision/mcu_bridge.py`.
3. Keep `distanceScale` and `assumedPersonWidthM` synced between `RobotTracker.kt` and `pi-vision/robot_vision/tracker_controller.py`.
4. All `external fun` names in `YoloNcnnDetector.kt` must match `jni_bridge.cpp`.
