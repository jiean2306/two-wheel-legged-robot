/*
 * Honor 8X (Android USB OTG Host) -> ESP32 Rescue Robot Receiver
 *
 * Receives the 10-byte little-endian binary setpoint packet sent at 20 Hz by the
 * Honor 8X Android app (no Raspberry Pi required):
 *
 *   [0]    0xAA  header byte 1
 *   [1]    0x55  header byte 2
 *   [2]    u8    flags (bit 0 = HUMAN_LOCKED, bit 1 = STALE/WATCHDOG, bit 2 = ARRIVED)
 *   [3..4] i16   linear velocity setpoint (mm/s, +forward / -reverse)
 *   [5..6] i16   yaw rate setpoint (mrad/s, +CCW left / -CW right)
 *   [7..8] u16   nominal leg height (mm)
 *   [9]    u8    CRC-8 (poly 0x07, init 0x00) over bytes [2..8]
 *
 * Wiring options:
 *   USE_UART2 = 0  -> Plug Honor 8X micro-USB OTG adapter straight into ESP32 USB port.
 *                     (Keep DTR/RTS low in app — already handled by UsbSerialMcuBridge.)
 *   USE_UART2 = 1  -> Honor 8X micro-USB OTG -> USB-to-TTL (CP2102/CH340/FTDI):
 *                       Adapter TX -> ESP32 GPIO 16 (RX2)
 *                       Adapter RX -> ESP32 GPIO 17 (TX2)
 *                       Adapter GND -> ESP32 GND
 *                       (Leave Adapter 5V DISCONNECTED so battery power supplies don't fight!)
 *                     USB Serial remains free at 115200 for Serial Monitor debug output.
 */

#include <Arduino.h>

// Set to 1 if using an external USB-to-TTL adapter on UART2 (GPIO 16/17).
// Set to 0 if plugging Honor 8X OTG cable straight into ESP32's USB port.
#define USE_UART2 0

#if USE_UART2
  #define VISION_SERIAL Serial2
  static constexpr int RX2_PIN = 16;
  static constexpr int TX2_PIN = 17;
#else
  #define VISION_SERIAL Serial
#endif

static constexpr uint32_t VISION_BAUD = 115200;
static constexpr uint32_t WATCHDOG_TIMEOUT_MS = 500;
static constexpr int LED_PIN = 2;  // Onboard LED on most ESP32 DevKits

static constexpr uint8_t HEADER_1 = 0xAA;
static constexpr uint8_t HEADER_2 = 0x55;
static constexpr uint8_t FLAG_HUMAN_LOCKED = 0x01;
static constexpr uint8_t FLAG_STALE = 0x02;
static constexpr uint8_t FLAG_ARRIVED = 0x04;
static constexpr size_t PACKET_SIZE = 10;

// Decoded robot command (read these from your 200-1000 Hz IMU balance loop)
volatile float cmd_v_m_s = 0.0f;
volatile float cmd_yaw_rad_s = 0.0f;
volatile float cmd_leg_height_m = 0.24f;
volatile bool human_locked = false;
volatile bool vision_stale = true;
volatile bool human_arrived = false;

static const char* action_label() {
  if (vision_stale) return "STALE";
  if (!human_locked) return "SEARCH";
  if (human_arrived) return "ARRIVED";
  if (cmd_v_m_s < -0.01f) return "BACK_UP";
  if (cmd_v_m_s > 0.01f && cmd_yaw_rad_s > 0.01f) return "FORWARD_LEFT";
  if (cmd_v_m_s > 0.01f && cmd_yaw_rad_s < -0.01f) return "FORWARD_RIGHT";
  if (cmd_v_m_s > 0.01f) return "FORWARD";
  if (cmd_yaw_rad_s > 0.01f) return "TURN_LEFT";
  if (cmd_yaw_rad_s < -0.01f) return "TURN_RIGHT";
  return "HOLD";
}

static uint8_t rx_buf[PACKET_SIZE];
static size_t rx_idx = 0;
static uint32_t last_good_pkt_ms = 0;
static uint32_t last_log_ms = 0;
static uint32_t rx_packet_count = 0;
static uint32_t crc_error_count = 0;

static uint8_t crc8_calc(const uint8_t* data, size_t len) {
  uint8_t crc = 0x00;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (uint8_t bit = 0; bit < 8; ++bit) {
      if (crc & 0x80) {
        crc = static_cast<uint8_t>((crc << 1) ^ 0x07);
      } else {
        crc = static_cast<uint8_t>(crc << 1);
      }
    }
  }
  return crc;
}

static inline int16_t read_i16_le(const uint8_t* p) {
  return static_cast<int16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

static inline uint16_t read_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static void handle_packet(const uint8_t* pkt) {
  const uint8_t expected_crc = crc8_calc(&pkt[2], 7);
  if (pkt[9] != expected_crc) {
    crc_error_count++;
    return;
  }

  const uint8_t flags = pkt[2];
  const int16_t v_mm_s = read_i16_le(&pkt[3]);
  const int16_t yaw_mrad_s = read_i16_le(&pkt[5]);
  const uint16_t height_mm = read_u16_le(&pkt[7]);

  human_locked = (flags & FLAG_HUMAN_LOCKED) != 0;
  vision_stale = (flags & FLAG_STALE) != 0;
  human_arrived = (flags & FLAG_ARRIVED) != 0;

  if (vision_stale || !human_locked) {
    cmd_v_m_s = 0.0f;
    cmd_yaw_rad_s = 0.0f;
    human_arrived = false;
  } else {
    cmd_v_m_s = static_cast<float>(v_mm_s) * 0.001f;
    cmd_yaw_rad_s = static_cast<float>(yaw_mrad_s) * 0.001f;
  }
  cmd_leg_height_m = static_cast<float>(height_mm) * 0.001f;
  last_good_pkt_ms = millis();
  rx_packet_count++;

  // =========================================================================
  // TODO [Rescue Alert Hook]:
  //   If human_arrived is true (robot has reached the human's stop band and
  //   centered on them), trigger your rescue beacon / buzzer / GPS+LoRa
  //   location broadcast here!
  // =========================================================================
}

static void poll_vision_serial() {
  while (VISION_SERIAL.available() > 0) {
    const uint8_t b = static_cast<uint8_t>(VISION_SERIAL.read());

    if (rx_idx == 0) {
      if (b == HEADER_1) {
        rx_buf[rx_idx++] = b;
      }
      continue;
    }

    if (rx_idx == 1) {
      if (b == HEADER_2) {
        rx_buf[rx_idx++] = b;
      } else if (b != HEADER_1) {
        rx_idx = 0;
      }
      // If b == HEADER_1, stay at rx_idx = 1 to catch back-to-back sync bytes.
      continue;
    }

    rx_buf[rx_idx++] = b;
    if (rx_idx >= PACKET_SIZE) {
      handle_packet(rx_buf);
      rx_idx = 0;
    }
  }
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

#if USE_UART2
  Serial.begin(115200);
  VISION_SERIAL.begin(VISION_BAUD, SERIAL_8N1, RX2_PIN, TX2_PIN);
  Serial.println("[ESP32] Rescue Vision RX ready on UART2 (GPIO16 RX / GPIO17 TX)");
#else
  VISION_SERIAL.begin(VISION_BAUD);
#endif

  last_good_pkt_ms = millis();
}

void loop() {
  poll_vision_serial();

  const uint32_t now = millis();
  // Local failsafe watchdog: zero velocity commands if phone stops sending > 500 ms.
  if (now - last_good_pkt_ms > WATCHDOG_TIMEOUT_MS) {
    cmd_v_m_s = 0.0f;
    cmd_yaw_rad_s = 0.0f;
    human_locked = false;
    human_arrived = false;
    vision_stale = true;
  }

  digitalWrite(LED_PIN, human_locked ? HIGH : LOW);

  // =========================================================================
  // TODO [Balance Controller Hook]:
  //   Feed cmd_v_m_s, cmd_yaw_rad_s, and cmd_leg_height_m as outer-loop
  //   references into your 200-1000 Hz wheel-legged IMU balance controller.
  // =========================================================================

#if USE_UART2
  if (now - last_log_ms >= 250) {
    last_log_ms = now;
    Serial.printf(
      "ACT=%s LOCK=%d ARR=%d STALE=%d v=%+.3f m/s yaw=%+.3f rad/s h=%.3f m pkts=%lu crc_err=%lu\n",
      action_label(),
      human_locked ? 1 : 0,
      human_arrived ? 1 : 0,
      vision_stale ? 1 : 0,
      cmd_v_m_s,
      cmd_yaw_rad_s,
      cmd_leg_height_m,
      static_cast<unsigned long>(rx_packet_count),
      static_cast<unsigned long>(crc_error_count)
    );
  }
#else
  (void)last_log_ms;
#endif
}
