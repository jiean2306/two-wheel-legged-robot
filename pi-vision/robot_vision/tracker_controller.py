"""Distance-aware move-towards-human tracker and controller for wheel-legged robot."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Set

from .protocol import (
    Detection,
    RobotSetpoint,
    VisionFrame,
    detection_to_bearing,
    estimate_human_distance,
)


@dataclass
class TrackerConfig:
    target_class_ids: Optional[Set[int]] = None  # None = accept any class
    min_conf: float = 0.40
    # Portrait upright defaults (mirrors RobotTracker.kt)
    hfov_deg: float = 53.0
    vfov_deg: float = 67.0
    mount_pitch_rad: float = 0.0

    # Physical monocular distance model
    assumed_person_height_m: float = 1.70
    assumed_person_width_m: float = 0.45  # Natural torso/hip width; safe across 1.0-2.0 m
    camera_height_m: float = 0.0
    distance_scale: float = 0.917  # Calibrated at 2.0 m on Honor 8X (raw median 2.18 m)

    # Move-towards-human control policy (meters / radians)
    target_distance_m: float = 1.20
    dist_deadband_m: float = 0.20          # > 1.40 m => too far => move forward
    too_close_distance_m: float = 0.75     # < 0.75 m => back up gently
    yaw_deadband_rad: float = 0.087        # ~5 deg
    turn_first_angle_rad: float = 0.61     # ~35 deg => rotate before driving forward

    kp_linear_m: float = 0.55              # m/s per meter of distance error
    kp_yaw: float = 1.8                    # rad/s per rad yaw error

    max_forward_vel_m_s: float = 0.65
    max_reverse_vel_m_s: float = 0.20
    max_yaw_rate_rad_s: float = 1.2
    nominal_leg_height_m: float = 0.24

    ema_alpha: float = 0.35
    watchdog_timeout_s: float = 0.30


class TargetTrackerController:
    def __init__(self, config: Optional[TrackerConfig] = None) -> None:
        self.cfg = config or TrackerConfig()
        self._ema_yaw: Optional[float] = None
        self._ema_dist_m: Optional[float] = None

    def reset_filter(self) -> None:
        self._ema_yaw = None
        self._ema_dist_m = None

    def _select_target(self, frame: VisionFrame) -> Optional[Detection]:
        best_det: Optional[Detection] = None
        best_score = -1.0
        for det in frame.objs:
            if det.conf < self.cfg.min_conf:
                continue
            if self.cfg.target_class_ids is not None and det.class_id not in self.cfg.target_class_ids:
                continue
            score = det.conf * max(det.w * det.h, 1e-4)
            if score > best_score:
                best_score = score
                best_det = det
        return best_det

    def compute(
        self,
        frame: Optional[VisionFrame],
        frame_age_s: float,
        imu_pitch_rad: float = 0.0,
    ) -> RobotSetpoint:
        if frame is None or frame_age_s > self.cfg.watchdog_timeout_s:
            self.reset_filter()
            return RobotSetpoint(
                linear_vel_m_s=0.0,
                yaw_rate_rad_s=0.0,
                leg_height_m=self.cfg.nominal_leg_height_m,
                target_locked=False,
                stale=True,
                action="STOP_STALE",
                arrived=False,
            )

        target = self._select_target(frame)
        if target is None:
            self.reset_filter()
            return RobotSetpoint(
                linear_vel_m_s=0.0,
                yaw_rate_rad_s=0.0,
                leg_height_m=self.cfg.nominal_leg_height_m,
                target_locked=False,
                stale=False,
                action="SEARCH",
                arrived=False,
            )

        bearing = detection_to_bearing(
            target,
            hfov_deg=self.cfg.hfov_deg,
            vfov_deg=self.cfg.vfov_deg,
            imu_pitch_rad=imu_pitch_rad,
            mount_pitch_rad=self.cfg.mount_pitch_rad,
        )
        dist_est = estimate_human_distance(
            target,
            hfov_deg=self.cfg.hfov_deg,
            vfov_deg=self.cfg.vfov_deg,
            assumed_person_height_m=self.cfg.assumed_person_height_m,
            assumed_person_width_m=self.cfg.assumed_person_width_m,
            camera_height_m=self.cfg.camera_height_m,
            imu_pitch_rad=imu_pitch_rad,
            mount_pitch_rad=self.cfg.mount_pitch_rad,
            distance_scale=self.cfg.distance_scale,
        )

        alpha = max(0.05, min(1.0, self.cfg.ema_alpha))
        if self._ema_yaw is None or self._ema_dist_m is None:
            self._ema_yaw = bearing.yaw_err_rad
            self._ema_dist_m = dist_est.distance_m
        else:
            self._ema_yaw = alpha * bearing.yaw_err_rad + (1.0 - alpha) * self._ema_yaw
            self._ema_dist_m = alpha * dist_est.distance_m + (1.0 - alpha) * self._ema_dist_m

        smooth_yaw = self._ema_yaw
        smooth_dist = self._ema_dist_m
        abs_yaw = abs(smooth_yaw)

        # Positive yaw_err (target on right, cx > 0.5) requires negative yaw_rate (turn right / CW).
        if abs_yaw < self.cfg.yaw_deadband_rad:
            yaw_rate = 0.0
        else:
            yaw_rate = -self.cfg.kp_yaw * smooth_yaw
            yaw_rate = max(-self.cfg.max_yaw_rate_rad_s, min(self.cfg.max_yaw_rate_rad_s, yaw_rate))

        far_threshold = self.cfg.target_distance_m + self.cfg.dist_deadband_m
        if smooth_dist < self.cfg.too_close_distance_m:
            err = smooth_dist - self.cfg.too_close_distance_m
            lin_vel = max(-self.cfg.max_reverse_vel_m_s, min(0.0, self.cfg.kp_linear_m * err))
            arrived = False
            action = "BACK_UP"
        elif smooth_dist > far_threshold:
            arrived = False
            if abs_yaw >= self.cfg.turn_first_angle_rad:
                lin_vel = 0.0
                action = "TURN_LEFT" if smooth_yaw < 0.0 else "TURN_RIGHT"
            else:
                dist_err = smooth_dist - self.cfg.target_distance_m
                turn_scale = max(0.3, min(1.0, math.cos(smooth_yaw)))
                lin_vel = max(0.0, min(self.cfg.max_forward_vel_m_s, self.cfg.kp_linear_m * dist_err * turn_scale))
                if yaw_rate > 0.0:
                    action = "FORWARD_LEFT"
                elif yaw_rate < 0.0:
                    action = "FORWARD_RIGHT"
                else:
                    action = "FORWARD"
        else:
            lin_vel = 0.0
            if yaw_rate > 0.0:
                arrived = False
                action = "TURN_LEFT"
            elif yaw_rate < 0.0:
                arrived = False
                action = "TURN_RIGHT"
            else:
                arrived = True
                action = "ARRIVED"

        return RobotSetpoint(
            linear_vel_m_s=lin_vel,
            yaw_rate_rad_s=yaw_rate,
            leg_height_m=self.cfg.nominal_leg_height_m,
            target_locked=True,
            stale=False,
            target_class_id=target.class_id,
            target_conf=target.conf,
            yaw_err_rad=smooth_yaw,
            distance_m=smooth_dist,
            distance_method=dist_est.method,
            box_size_pct=max(target.w, target.h) * 100.0,
            action=action,
            arrived=arrived,
        )
