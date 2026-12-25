"""NDJSON vision protocol dataclasses and pitch-compensated bearing math."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    conf: float
    cx: float  # normalized [0, 1]
    cy: float  # normalized [0, 1]
    w: float   # normalized [0, 1]
    h: float   # normalized [0, 1]


@dataclass(frozen=True)
class VisionFrame:
    seq: int
    ts_ms: int
    fps: float
    inf_ms: float
    img_w: int
    img_h: int
    objs: List[Detection] = field(default_factory=list)


@dataclass(frozen=True)
class TargetBearing:
    yaw_err_rad: float      # +left (CCW) or +right? Convention: +right = cx > 0.5, yaw_cmd negative turns right.
    cam_elev_rad: float     # +up (cy < 0.5)
    world_elev_rad: float   # compensated for robot IMU pitch & camera mount tilt
    bbox_h: float
    bbox_w: float


@dataclass(frozen=True)
class RobotSetpoint:
    linear_vel_m_s: float   # +forward, -backward
    yaw_rate_rad_s: float   # +left (CCW), -right (CW)
    leg_height_m: float     # nominal chassis height target
    target_locked: bool
    stale: bool
    target_class_id: int = -1
    target_conf: float = 0.0
    yaw_err_rad: float = 0.0


def parse_ndjson_line(line: str) -> Optional[VisionFrame]:
    """Parse one NDJSON frame line from the Honor 8X.

    Returns None for blank lines, pong heartbeats, or malformed JSON.
    """
    text = line.strip()
    if not text:
        return None
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None

    if not isinstance(raw, dict):
        return None

    if raw.get("type") == "pong":
        return None

    if "objs" not in raw or not isinstance(raw["objs"], list):
        return None

    objs: List[Detection] = []
    for item in raw["objs"]:
        if not isinstance(item, dict):
            continue
        try:
            objs.append(
                Detection(
                    class_id=int(item["cls"]),
                    label=str(item.get("label", f"cls_{item['cls']}")),
                    conf=float(item["conf"]),
                    cx=float(item["cx"]),
                    cy=float(item["cy"]),
                    w=float(item["w"]),
                    h=float(item["h"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue

    try:
        return VisionFrame(
            seq=int(raw.get("seq", 0)),
            ts_ms=int(raw.get("ts_ms", 0)),
            fps=float(raw.get("fps", 0.0)),
            inf_ms=float(raw.get("inf_ms", 0.0)),
            img_w=int(raw.get("img_w", 0)),
            img_h=int(raw.get("img_h", 0)),
            objs=objs,
        )
    except (TypeError, ValueError):
        return None


def detection_to_bearing(
    det: Detection,
    hfov_deg: float = 66.0,
    vfov_deg: float = 52.0,
    imu_pitch_rad: float = 0.0,
    mount_pitch_rad: float = 0.0,
) -> TargetBearing:
    """Convert normalized bounding box center into angular bearing & elevation.

    Sign convention:
      - cx > 0.5 (target to the right of image center) -> positive yaw_err_rad
      - cy < 0.5 (target above image center) -> positive cam_elev_rad
      - imu_pitch_rad > 0 (robot pitched nose-up) -> world_elev_rad = cam_elev_rad + imu_pitch_rad + mount_pitch_rad
    """
    half_hfov = math.radians(hfov_deg * 0.5)
    half_vfov = math.radians(vfov_deg * 0.5)

    norm_x = (det.cx - 0.5) * 2.0  # [-1, +1]
    norm_y = (0.5 - det.cy) * 2.0  # [-1, +1], +up

    yaw_err_rad = math.atan(norm_x * math.tan(half_hfov))
    cam_elev_rad = math.atan(norm_y * math.tan(half_vfov))
    world_elev_rad = cam_elev_rad + imu_pitch_rad + mount_pitch_rad

    return TargetBearing(
        yaw_err_rad=yaw_err_rad,
        cam_elev_rad=cam_elev_rad,
        world_elev_rad=world_elev_rad,
        bbox_h=det.h,
        bbox_w=det.w,
    )
