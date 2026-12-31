"""Offline Honor 8X -> USB ADB -> Raspberry Pi 3 B+ vision & control package."""

from .adb_bridge import AdbBridge, PhoneHealth
from .mcu_bridge import McuBridge, crc8, encode_mcu_packet
from .protocol import (
    Detection,
    DistanceEstimate,
    RobotSetpoint,
    TargetBearing,
    VisionFrame,
    detection_to_bearing,
    estimate_human_distance,
    parse_ndjson_line,
)
from .tracker_controller import TargetTrackerController, TrackerConfig
from .vision_client import VisionClient

__all__ = [
    "AdbBridge",
    "Detection",
    "DistanceEstimate",
    "McuBridge",
    "PhoneHealth",
    "RobotSetpoint",
    "TargetBearing",
    "TargetTrackerController",
    "TrackerConfig",
    "VisionClient",
    "VisionFrame",
    "crc8",
    "detection_to_bearing",
    "encode_mcu_packet",
    "estimate_human_distance",
    "parse_ndjson_line",
]
