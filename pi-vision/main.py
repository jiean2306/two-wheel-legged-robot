#!/usr/bin/env python3
"""Raspberry Pi 3 B+ vision receiver & mid-level controller entrypoint."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from typing import Optional, Set

from robot_vision.adb_bridge import AdbBridge
from robot_vision.mcu_bridge import McuBridge, format_mcu_ascii
from robot_vision.tracker_controller import TargetTrackerController, TrackerConfig
from robot_vision.vision_client import VisionClient


def parse_class_ids(raw: str) -> Optional[Set[int]]:
    text = raw.strip().lower()
    if not text or text == "all":
        return None
    return {int(tok.strip()) for tok in text.split(",") if tok.strip()}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline Honor 8X -> Pi 3 B+ robot vision controller")
    p.add_argument("--host", default="127.0.0.1", help="ADB forwarded socket host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=5000, help="ADB forwarded TCP port (default: 5000)")
    p.add_argument("--no-adb", action="store_true", help="Skip ADB setup (use with mock server or manual forward)")
    p.add_argument("--launch-app", action="store_true", help="Auto-launch Honor 8X vision app via ADB on reconnect")
    p.add_argument("--target-class", default="0", help="Target COCO class ID(s), e.g. '0' for person or 'all'")
    p.add_argument("--min-conf", type=float, default=0.40, help="Minimum detection confidence (default: 0.40)")
    p.add_argument("--target-dist-m", type=float, default=1.20, help="Desired stopping distance from human in meters (default: 1.20)")
    p.add_argument("--person-height-m", type=float, default=1.70, help="Assumed standing human height in meters (default: 1.70)")
    p.add_argument("--cam-height-m", type=float, default=0.0, help="Optional camera height above floor in meters for ground-plane fallback (default: 0.0)")
    p.add_argument("--dist-scale", type=float, default=0.917, help="Calibration scale factor for distance estimates (default: 0.917)")
    p.add_argument("--max-fps", type=int, default=20, help="Nominal phone FPS cap (default: 20)")
    p.add_argument("--throttled-fps", type=int, default=10, help="Phone FPS cap when overheating (default: 10)")
    p.add_argument("--temp-limit-c", type=float, default=45.0, help="Thermal throttle threshold in C (default: 45.0)")
    p.add_argument("--mcu-port", default=None, help="UART device for MCU (e.g. /dev/ttyAMA0 or /dev/ttyUSB0)")
    p.add_argument("--baud", type=int, default=115200, help="MCU UART baud rate (default: 115200)")
    p.add_argument("--rate-hz", type=float, default=30.0, help="Control loop rate in Hz (default: 30.0)")
    p.add_argument("--verbose", action="store_true", help="Print every frame's detected objects")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    target_ids = parse_class_ids(args.target_class)

    adb_bridge = None if args.no_adb else AdbBridge(local_port=args.port)
    client = VisionClient(
        host=args.host,
        port=args.port,
        adb_bridge=adb_bridge,
        auto_launch_app=args.launch_app,
    )
    tracker = TargetTrackerController(
        TrackerConfig(
            target_class_ids=target_ids,
            min_conf=args.min_conf,
            target_distance_m=args.target_dist_m,
            assumed_person_height_m=args.person_height_m,
            camera_height_m=args.cam_height_m,
            distance_scale=args.dist_scale,
        )
    )
    mcu = McuBridge(port=args.mcu_port, baudrate=args.baud)

    stop_requested = False

    def _handle_signal(_sig: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    mcu.open()
    client.start()

    print(
        f"[pi-vision] Started | {args.host}:{args.port} | "
        f"adb={'off' if args.no_adb else 'on'} | "
        f"target_cls={args.target_class} | "
        f"mcu={'dry-run' if mcu.dry_run else args.mcu_port}"
    )

    period_s = 1.0 / max(1.0, args.rate_hz)
    last_health_check = 0.0
    last_log = 0.0
    configured_on_connect = 0
    thermal_throttled = False
    phone_temp_c: Optional[float] = None
    phone_batt: Optional[int] = None

    try:
        while not stop_requested:
            loop_start = time.monotonic()

            # Push initial runtime parameters whenever a new connection establishes.
            if client.is_connected and client.connect_count != configured_on_connect:
                configured_on_connect = client.connect_count
                cls_arg = "all" if target_ids is None else ",".join(str(c) for c in sorted(target_ids))
                fps_cmd = args.throttled_fps if thermal_throttled else args.max_fps
                client.send_command(f"SET_FPS {fps_cmd}")
                client.send_command(f"SET_CONF {args.min_conf:.2f}")
                client.send_command(f"SET_CLASSES {cls_arg}")
                client.send_command(f"SET_DIST {args.target_dist_m:.2f} {args.dist_scale:.3f}")
                if args.cam_height_m > 0.0:
                    client.send_command(f"SET_CAM_HEIGHT {args.cam_height_m:.2f}")

            # Thermal monitoring every 10 seconds when ADB is enabled.
            if adb_bridge is not None and (loop_start - last_health_check) >= 10.0:
                last_health_check = loop_start
                health = adb_bridge.get_phone_health()
                phone_temp_c = health.temp_c
                phone_batt = health.battery_pct
                if health.temp_c is not None:
                    if not thermal_throttled and health.temp_c >= args.temp_limit_c:
                        thermal_throttled = True
                        client.send_command(f"SET_FPS {args.throttled_fps}")
                        print(f"\n[thermal] Phone {health.temp_c:.1f} C >= {args.temp_limit_c:.1f} C -> SET_FPS {args.throttled_fps}")
                    elif thermal_throttled and health.temp_c <= (args.temp_limit_c - 3.0):
                        thermal_throttled = False
                        client.send_command(f"SET_FPS {args.max_fps}")
                        print(f"\n[thermal] Phone cooled to {health.temp_c:.1f} C -> SET_FPS {args.max_fps}")

            frame = client.get_latest(max_age_s=tracker.cfg.watchdog_timeout_s)
            age_s = client.get_frame_age_s()
            sp = tracker.compute(frame, age_s)
            mcu.send_setpoint(sp)

            if (loop_start - last_log) >= 0.25:
                last_log = loop_start
                temp_str = f"{phone_temp_c:.1f}C" if phone_temp_c is not None else "--"
                batt_str = f"{phone_batt}%" if phone_batt is not None else "--"
                fps_str = f"{frame.fps:.1f}" if frame is not None else "0.0"
                objs_str = str(len(frame.objs)) if frame is not None else "0"
                line = (
                    f"\r[{'UP' if client.is_connected else '--'}] "
                    f"fps={fps_str} objs={objs_str} batt={batt_str} temp={temp_str} | "
                    f"{format_mcu_ascii(sp)}   "
                )
                sys.stdout.write(line)
                sys.stdout.flush()
                if args.verbose and frame is not None and frame.objs:
                    summary = ", ".join(f"{o.label}:{o.conf:.2f}@({o.cx:.2f},{o.cy:.2f})" for o in frame.objs)
                    print(f"\n  -> {summary}")

            elapsed = time.monotonic() - loop_start
            if elapsed < period_s:
                time.sleep(period_s - elapsed)
    finally:
        print("\n[pi-vision] Stopping — sending safe zero setpoint to MCU.")
        mcu.send_safe_stop()
        mcu.close()
        client.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
