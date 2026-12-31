"""NDJSON vision protocol dataclasses, monocular distance estimator, and bearing math."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import List, Optional

CLIP_MARGIN = 0.03
MIN_DIST_M = 0.25
MAX_DIST_M = 15.0


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    conf: float
    cx: float  # normalized [0, 1]
    cy: float  # normalized [0, 1]
    w: float   # normalized [0, 1]
    h: float   # normalized [0, 1]
    dist_m: Optional[float] = None
    yaw_deg: Optional[float] = None


@dataclass(frozen=True)
class VisionFrame:
    seq: int
    ts_ms: int
    fps: float
    inf_ms: float
    img_w: int
    img_h: int
    objs: List[Detection] = field(default_factory=list)
    action: Optional[str] = None


@dataclass(frozen=True)
class TargetBearing:
    yaw_err_rad: float      # +right (cx > 0.5), yaw_cmd negative turns right (CW)
    cam_elev_rad: float     # +up (cy < 0.5)
    world_elev_rad: float   # compensated for robot IMU pitch & camera mount tilt
    bbox_h: float
    bbox_w: float


@dataclass(frozen=True)
class DistanceEstimate:
    distance_m: float
    method: str             # "H"=height, "W"=width, "G"=ground-plane, "C"=cropped
    top_clipped: bool
    bottom_clipped: bool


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
    distance_m: float = 0.0
    distance_method: str = ""
    box_size_pct: float = 0.0
    action: str = "SEARCH"
    arrived: bool = False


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
            dist_val = float(item["dist_m"]) if "dist_m" in item and item["dist_m"] is not None else None
            yaw_val = float(item["yaw_deg"]) if "yaw_deg" in item and item["yaw_deg"] is not None else None
            objs.append(
                Detection(
                    class_id=int(item["cls"]),
                    label=str(item.get("label", f"cls_{item['cls']}")),
                    conf=float(item["conf"]),
                    cx=float(item["cx"]),
                    cy=float(item["cy"]),
                    w=float(item["w"]),
                    h=float(item["h"]),
                    dist_m=dist_val,
                    yaw_deg=yaw_val,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue

    try:
        action_raw = raw.get("action")
        return VisionFrame(
            seq=int(raw.get("seq", 0)),
            ts_ms=int(raw.get("ts_ms", 0)),
            fps=float(raw.get("fps", 0.0)),
            inf_ms=float(raw.get("inf_ms", 0.0)),
            img_w=int(raw.get("img_w", 0)),
            img_h=int(raw.get("img_h", 0)),
            objs=objs,
            action=str(action_raw) if action_raw is not None else None,
        )
    except (TypeError, ValueError):
        return None


def detection_to_bearing(
    det: Detection,
    hfov_deg: float = 53.0,
    vfov_deg: float = 67.0,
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


def estimate_human_distance(
    det: Detection,
    hfov_deg: float = 53.0,
    vfov_deg: float = 67.0,
    assumed_person_height_m: float = 1.70,
    assumed_person_width_m: float = 0.45,
    camera_height_m: float = 0.0,
    imu_pitch_rad: float = 0.0,
    mount_pitch_rad: float = 0.0,
    distance_scale: float = 1.0,
) -> DistanceEstimate:
    """Estimate monocular distance (meters) from a person bounding box.

    Matches RobotTracker.kt exactly:
      - Full unclipped body -> pinhole height ("H")
      - Vertically clipped, feet visible & camera_height_m > 0.05 -> min(z_height, z_ground) ("G")
      - Vertically clipped otherwise -> min(z_height, z_width) ("C" if side clipped else "W")
    """
    tan_half_h = max(math.tan(math.radians(hfov_deg * 0.5)), 1e-3)
    tan_half_v = max(math.tan(math.radians(vfov_deg * 0.5)), 1e-3)

    y_top = det.cy - det.h * 0.5
    y_bottom = det.cy + det.h * 0.5
    x_left = det.cx - det.w * 0.5
    x_right = det.cx + det.w * 0.5

    top_clipped = y_top <= CLIP_MARGIN
    bottom_clipped = y_bottom >= (1.0 - CLIP_MARGIN)
    side_clipped = x_left <= CLIP_MARGIN or x_right >= (1.0 - CLIP_MARGIN)

    z_height = assumed_person_height_m / (2.0 * max(det.h, 0.02) * tan_half_v)
    z_width = assumed_person_width_m / (2.0 * max(det.w, 0.02) * tan_half_h)

    if not top_clipped and not bottom_clipped:
        if det.w > det.h * 0.75:
            # Sitting, crouching, or lying-down human: fuse width so bigger box stays closer.
            raw_dist = min(z_height, z_width)
            method = "W"
        else:
            raw_dist = z_height
            method = "H"
    elif camera_height_m > 0.05 and not bottom_clipped:
        bottom_angle = math.atan((y_bottom - 0.5) * 2.0 * tan_half_v) - mount_pitch_rad - imu_pitch_rad
        if bottom_angle > 0.04:
            z_ground = camera_height_m / math.tan(bottom_angle)
            raw_dist = min(z_height, z_ground)
            method = "G"
        else:
            raw_dist = min(z_height, z_width)
            method = "C" if side_clipped else "W"
    else:
        raw_dist = min(z_height, z_width)
        method = "C" if side_clipped else "W"

    scaled = max(MIN_DIST_M, min(MAX_DIST_M, raw_dist * distance_scale))
    return DistanceEstimate(
        distance_m=scaled,
        method=method,
        top_clipped=top_clipped,
        bottom_clipped=bottom_clipped,
    )
