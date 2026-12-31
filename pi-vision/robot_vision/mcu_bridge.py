"""UART bridge to real-time balance MCU (STM32 / ESP32 / Teensy).

Packet layout (10 bytes, little-endian):
  [0]     0xAA  header byte 1
  [1]     0x55  header byte 2
  [2]     u8    flags (bit 0 = target_locked, bit 1 = stale, bit 2 = arrived)
  [3..4]  i16   linear_vel in mm/s
  [5..6]  i16   yaw_rate in mrad/s
  [7..8]  u16   leg_height in mm
  [9]     u8    CRC-8 (poly 0x07, init 0x00) over bytes [2..8]
"""

from __future__ import annotations

import struct
from typing import Optional

from .protocol import RobotSetpoint

PACKET_FMT = "<BBBhhHB"
PACKET_HEADER_1 = 0xAA
PACKET_HEADER_2 = 0x55
FLAG_TARGET_LOCKED = 0x01
FLAG_STALE = 0x02
FLAG_ARRIVED = 0x04


def crc8(data: bytes, poly: int = 0x07, init: int = 0x00) -> int:
    crc = init
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ poly) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def encode_mcu_packet(sp: RobotSetpoint) -> bytes:
    flags = 0
    if sp.target_locked:
        flags |= FLAG_TARGET_LOCKED
    if sp.stale:
        flags |= FLAG_STALE
    if sp.arrived:
        flags |= FLAG_ARRIVED

    v_mm_s = max(-32768, min(32767, int(round(sp.linear_vel_m_s * 1000.0))))
    yaw_mrad_s = max(-32768, min(32767, int(round(sp.yaw_rate_rad_s * 1000.0))))
    height_mm = max(0, min(65535, int(round(sp.leg_height_m * 1000.0))))

    payload = struct.pack("<BhhH", flags, v_mm_s, yaw_mrad_s, height_mm)
    checksum = crc8(payload)
    return struct.pack(PACKET_FMT, PACKET_HEADER_1, PACKET_HEADER_2, flags, v_mm_s, yaw_mrad_s, height_mm, checksum)


def format_mcu_ascii(sp: RobotSetpoint) -> str:
    dist_str = f"{sp.distance_m:.2f}m({sp.distance_method})" if sp.target_locked else "--"
    return (
        f"ACT={sp.action} dist={dist_str} "
        f"v={sp.linear_vel_m_s:+.3f}m/s "
        f"yaw={sp.yaw_rate_rad_s:+.3f}rad/s "
        f"h={sp.leg_height_m:.3f}m "
        f"lock={int(sp.target_locked)} arr={int(sp.arrived)} stale={int(sp.stale)}"
    )


class McuBridge:
    def __init__(self, port: Optional[str] = None, baudrate: int = 115200) -> None:
        self.port = port
        self.baudrate = baudrate
        self._serial = None
        self.dry_run = port is None

    def open(self) -> bool:
        if self.port is None:
            self.dry_run = True
            return True
        try:
            import serial  # type: ignore
        except ImportError:
            print("[McuBridge] pyserial not installed; falling back to dry-run mode.")
            self.dry_run = True
            return False

        try:
            self._serial = serial.Serial(self.port, self.baudrate, timeout=0.05)
            self.dry_run = False
            return True
        except Exception as exc:
            print(f"[McuBridge] Failed to open {self.port}: {exc}; falling back to dry-run mode.")
            self.dry_run = True
            return False

    def send_setpoint(self, sp: RobotSetpoint) -> bytes:
        pkt = encode_mcu_packet(sp)
        if not self.dry_run and self._serial is not None:
            try:
                self._serial.write(pkt)
            except Exception as exc:
                print(f"[McuBridge] UART write failed: {exc}")
        return pkt

    def send_safe_stop(self, nominal_leg_height_m: float = 0.24) -> bytes:
        return self.send_setpoint(
            RobotSetpoint(
                linear_vel_m_s=0.0,
                yaw_rate_rad_s=0.0,
                leg_height_m=nominal_leg_height_m,
                target_locked=False,
                stale=True,
            )
        )

    def close(self) -> None:
        if self._serial is not None:
            try:
                self.send_safe_stop()
                self._serial.close()
            except Exception:
                pass
            self._serial = None
