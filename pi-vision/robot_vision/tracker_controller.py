"""Target selection, EMA smoothing, and proportional control for wheel-legged robot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set

from .protocol import (
    Detection,
    RobotSetpoint,
    VisionFrame,
    detection_to_bearing,
)


@dataclass
class TrackerConfig:
    target_class_ids: Optional[Set[int]] = None  # None = accept any class
    min_conf: float = 0.40
    hfov_deg: float = 66.0
    vfov_deg: float = 52.0
    mount_pitch_rad: float = 0.0

    # Desired normalized bounding-box height (distance proxy).
    target_bbox_h: float = 0.48
    dist_deadband: float = 0.04
    yaw_deadband_rad: float = 0.04

    kp_linear: float = 1.4      # m/s per unit bbox height error
    kp_yaw: float = 1.8         # rad/s per rad yaw error

    max_linear_vel_m_s: float = 0.65
    max_yaw_rate_rad_s: float = 1.2
    nominal_leg_height_m: float = 0.24

    ema_alpha: float = 0.35
    watchdog_timeout_s: float = 0.30


class TargetTrackerController:
    def __init__(self, config: Optional[TrackerConfig] = None) -> None:
        self.cfg = config or TrackerConfig()
        self._ema_yaw: Optional[float] = None
        self._ema_h: Optional[float] = None

    def reset_filter(self) -> None:
        self._ema_yaw = None
        self._ema_h = None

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
            )

        bearing = detection_to_bearing(
            target,
            hfov_deg=self.cfg.hfov_deg,
            vfov_deg=self.cfg.vfov_deg,
            imu_pitch_rad=imu_pitch_rad,
            mount_pitch_rad=self.cfg.mount_pitch_rad,
        )

        alpha = max(0.05, min(1.0, self.cfg.ema_alpha))
        if self._ema_yaw is None or self._ema_h is None:
            self._ema_yaw = bearing.yaw_err_rad
            self._ema_h = bearing.bbox_h
        else:
            self._ema_yaw = alpha * bearing.yaw_err_rad + (1.0 - alpha) * self._ema_yaw
            self._ema_h = alpha * bearing.bbox_h + (1.0 - alpha) * self._ema_h

        # Positive yaw_err (target on right, cx > 0.5) requires negative yaw_rate (turn right / CW).
        if abs(self._ema_yaw) < self.cfg.yaw_deadband_rad:
            yaw_rate = 0.0
        else:
            yaw_rate = -self.cfg.kp_yaw * self._ema_yaw
            yaw_rate = max(-self.cfg.max_yaw_rate_rad_s, min(self.cfg.max_yaw_rate_rad_s, yaw_rate))

        # Positive dist_err (target smaller than desired) -> move forward (+v).
        # Negative dist_err (target too close / too large) -> back up (-v).
        dist_err = self.cfg.target_bbox_h - self._ema_h
        if abs(dist_err) < self.cfg.dist_deadband:
            lin_vel = 0.0
        else:
            lin_vel = self.cfg.kp_linear * dist_err
            lin_vel = max(-self.cfg.max_linear_vel_m_s, min(self.cfg.max_linear_vel_m_s, lin_vel))

        return RobotSetpoint(
            linear_vel_m_s=lin_vel,
            yaw_rate_rad_s=yaw_rate,
            leg_height_m=self.cfg.nominal_leg_height_m,
            target_locked=True,
            stale=False,
            target_class_id=target.class_id,
            target_conf=target.conf,
            yaw_err_rad=self._ema_yaw,
        )
