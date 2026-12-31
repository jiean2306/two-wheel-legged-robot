"""Unit, distance estimation, loopback TCP, CRC-8, and cross-component sanity tests."""

from __future__ import annotations

import math
import re
import struct
import sys
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pi-vision"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from calibrate_distance import compute_scale
from mock_phone_server import MockPhoneServer
from robot_vision.mcu_bridge import (
    FLAG_ARRIVED,
    FLAG_STALE,
    FLAG_TARGET_LOCKED,
    PACKET_FMT,
    PACKET_HEADER_1,
    PACKET_HEADER_2,
    crc8,
    encode_mcu_packet,
)
from robot_vision.protocol import (
    Detection,
    RobotSetpoint,
    VisionFrame,
    detection_to_bearing,
    estimate_human_distance,
    parse_ndjson_line,
)
from robot_vision.tracker_controller import TargetTrackerController, TrackerConfig
from robot_vision.vision_client import VisionClient


def _box_for_distance(
    dist_m: float,
    cx: float = 0.5,
    cy: float = 0.5,
    hfov_deg: float = 53.0,
    vfov_deg: float = 67.0,
    person_h: float = 1.70,
    person_w: float = 0.45,
) -> Detection:
    tan_h = math.tan(math.radians(hfov_deg * 0.5))
    tan_v = math.tan(math.radians(vfov_deg * 0.5))
    h = person_h / (2.0 * dist_m * tan_v)
    w = person_w / (2.0 * dist_m * tan_h)
    return Detection(0, "person", 0.92, cx=cx, cy=cy, w=w, h=h)


class ProtocolAndDistanceTests(unittest.TestCase):
    def test_parse_valid_frame_with_distance_fields(self) -> None:
        line = (
            '{"seq":7,"ts_ms":1735000000,"fps":22.4,"inf_ms":29.1,'
            '"img_w":480,"img_h":640,"action":"FORWARD_RIGHT",'
            '"objs":[{"cls":0,"label":"person","conf":0.91,"cx":0.62,"cy":0.5,"w":0.2,"h":0.4,"dist_m":2.35,"yaw_deg":9.5}]}'
        )
        frame = parse_ndjson_line(line)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.seq, 7)
        self.assertEqual(frame.action, "FORWARD_RIGHT")
        self.assertEqual(len(frame.objs), 1)
        self.assertAlmostEqual(frame.objs[0].dist_m or 0.0, 2.35, places=3)
        self.assertAlmostEqual(frame.objs[0].yaw_deg or 0.0, 9.5, places=2)

    def test_parse_ignores_pong_blank_and_malformed(self) -> None:
        self.assertIsNone(parse_ndjson_line(""))
        self.assertIsNone(parse_ndjson_line("   "))
        self.assertIsNone(parse_ndjson_line('{"type":"pong","ts_ms":123}'))
        self.assertIsNone(parse_ndjson_line("{not-json"))
        self.assertIsNone(parse_ndjson_line('{"seq":1}'))

    def test_pitch_compensated_bearing(self) -> None:
        center = Detection(0, "person", 0.9, cx=0.5, cy=0.5, w=0.2, h=0.4)
        b0 = detection_to_bearing(center, hfov_deg=60.0, vfov_deg=48.0, imu_pitch_rad=0.1, mount_pitch_rad=-0.05)
        self.assertAlmostEqual(b0.yaw_err_rad, 0.0, places=6)
        self.assertAlmostEqual(b0.cam_elev_rad, 0.0, places=6)
        self.assertAlmostEqual(b0.world_elev_rad, 0.05, places=6)

        right_high = Detection(0, "person", 0.9, cx=1.0, cy=0.0, w=0.1, h=0.2)
        b1 = detection_to_bearing(right_high, hfov_deg=60.0, vfov_deg=48.0)
        self.assertAlmostEqual(b1.yaw_err_rad, math.radians(30.0), places=5)
        self.assertAlmostEqual(b1.cam_elev_rad, math.radians(24.0), places=5)

    def test_distance_estimation_full_body_and_scale(self) -> None:
        det_2m = _box_for_distance(2.0)
        est = estimate_human_distance(det_2m)
        self.assertEqual(est.method, "H")
        self.assertAlmostEqual(est.distance_m, 2.0, places=3)

        est_scaled = estimate_human_distance(det_2m, distance_scale=0.85)
        self.assertAlmostEqual(est_scaled.distance_m, 1.70, places=3)

    def test_distance_estimation_clipped_width_and_ground_fallback(self) -> None:
        # Very close cropped person (top and bottom clipped, wide body).
        close_det = Detection(0, "person", 0.95, cx=0.5, cy=0.5, w=0.85, h=0.98)
        est_w = estimate_human_distance(close_det)
        self.assertEqual(est_w.method, "W")
        self.assertLess(est_w.distance_m, 1.2)

        # Side + vertically clipped -> method "C".
        side_det = Detection(0, "person", 0.95, cx=0.45, cy=0.5, w=0.95, h=0.98)
        est_c = estimate_human_distance(side_det)
        self.assertEqual(est_c.method, "C")

        # Top clipped, feet visible at y_bottom=0.90 with camera height 0.50 m.
        feet_det = Detection(0, "person", 0.90, cx=0.5, cy=0.46, w=0.45, h=0.88)
        est_g = estimate_human_distance(feet_det, camera_height_m=0.50)
        self.assertEqual(est_g.method, "G")
        self.assertGreater(est_g.distance_m, 0.25)

    def test_calibrate_distance_scale(self) -> None:
        self.assertAlmostEqual(compute_scale(2.0, 2.35), 2.0 / 2.35, places=6)

    def test_bigger_box_closer_and_wide_unclipped_fusion(self) -> None:
        # Monotonicity: bigger box height -> strictly smaller estimated distance.
        heights = [0.20, 0.40, 0.60, 0.80]
        dists = [
            estimate_human_distance(Detection(0, "person", 0.9, cx=0.5, cy=0.5, w=h * 0.35, h=h)).distance_m
            for h in heights
        ]
        for closer, farther in zip(dists[1:], dists[:-1]):
            self.assertLess(closer, farther)

        # Wide/crouched unclipped person (w > h * 0.75) switches to "W" and estimates closer than height alone.
        wide_det = Detection(0, "person", 0.92, cx=0.5, cy=0.5, w=0.60, h=0.35)
        est_wide = estimate_human_distance(wide_det)
        self.assertEqual(est_wide.method, "W")
        tan_v = math.tan(math.radians(67.0 * 0.5))
        pure_height_dist = 1.70 / (2.0 * 0.35 * tan_v)
        self.assertLess(est_wide.distance_m, pure_height_dist)


class TrackerControllerTests(unittest.TestCase):
    def _make_frame(self, objs: list[Detection]) -> VisionFrame:
        return VisionFrame(seq=1, ts_ms=100, fps=20.0, inf_ms=30.0, img_w=480, img_h=640, objs=objs)

    def _ctrl(self) -> TargetTrackerController:
        return TargetTrackerController(TrackerConfig(target_class_ids={0}, ema_alpha=1.0, distance_scale=1.0))

    def test_far_centered_moves_forward(self) -> None:
        sp = self._ctrl().compute(self._make_frame([_box_for_distance(2.5, cx=0.5)]), frame_age_s=0.02)
        self.assertTrue(sp.target_locked)
        self.assertFalse(sp.arrived)
        self.assertEqual(sp.action, "FORWARD")
        self.assertGreater(sp.linear_vel_m_s, 0.0)
        self.assertAlmostEqual(sp.yaw_rate_rad_s, 0.0, places=5)

    def test_far_left_and_far_right(self) -> None:
        sp_left = self._ctrl().compute(self._make_frame([_box_for_distance(2.5, cx=0.25)]), frame_age_s=0.02)
        self.assertEqual(sp_left.action, "FORWARD_LEFT")
        self.assertGreater(sp_left.linear_vel_m_s, 0.0)
        self.assertGreater(sp_left.yaw_rate_rad_s, 0.0)

        sp_right = self._ctrl().compute(self._make_frame([_box_for_distance(2.5, cx=0.75)]), frame_age_s=0.02)
        self.assertEqual(sp_right.action, "FORWARD_RIGHT")
        self.assertGreater(sp_right.linear_vel_m_s, 0.0)
        self.assertLess(sp_right.yaw_rate_rad_s, 0.0)

    def test_far_sharp_angle_turns_first(self) -> None:
        # With hfov=80 deg, cx=0.98 yields ~39 deg (> 35 deg turn-first threshold).
        ctrl = TargetTrackerController(TrackerConfig(target_class_ids={0}, hfov_deg=80.0, ema_alpha=1.0, distance_scale=1.0))
        sp = ctrl.compute(self._make_frame([_box_for_distance(2.5, cx=0.98, hfov_deg=80.0)]), frame_age_s=0.02)
        self.assertEqual(sp.action, "TURN_RIGHT")
        self.assertEqual(sp.linear_vel_m_s, 0.0)
        self.assertLess(sp.yaw_rate_rad_s, 0.0)

    def test_in_stop_band_turns_or_arrives(self) -> None:
        # Centered around 1.2m -> ARRIVED.
        sp_arr = self._ctrl().compute(self._make_frame([_box_for_distance(1.2, cx=0.5)]), frame_age_s=0.02)
        self.assertTrue(sp_arr.arrived)
        self.assertEqual(sp_arr.action, "ARRIVED")
        self.assertEqual(sp_arr.linear_vel_m_s, 0.0)
        self.assertEqual(sp_arr.yaw_rate_rad_s, 0.0)

        # Off-center around 1.2m -> rotate in place.
        sp_turn = self._ctrl().compute(self._make_frame([_box_for_distance(1.2, cx=0.25)]), frame_age_s=0.02)
        self.assertFalse(sp_turn.arrived)
        self.assertEqual(sp_turn.action, "TURN_LEFT")
        self.assertEqual(sp_turn.linear_vel_m_s, 0.0)
        self.assertGreater(sp_turn.yaw_rate_rad_s, 0.0)

    def test_too_close_backs_up(self) -> None:
        # Close cropped person (< 0.75 m) triggers BACK_UP.
        close_det = Detection(0, "person", 0.95, cx=0.5, cy=0.5, w=0.90, h=0.98)
        sp = self._ctrl().compute(self._make_frame([close_det]), frame_age_s=0.02)
        self.assertEqual(sp.action, "BACK_UP")
        self.assertLess(sp.linear_vel_m_s, 0.0)
        self.assertFalse(sp.arrived)

    def test_search_and_stale_watchdog(self) -> None:
        sp_search = self._ctrl().compute(self._make_frame([]), frame_age_s=0.02)
        self.assertEqual(sp_search.action, "SEARCH")
        self.assertFalse(sp_search.target_locked)
        self.assertFalse(sp_search.stale)

        sp_stale = self._ctrl().compute(self._make_frame([_box_for_distance(2.5)]), frame_age_s=0.35)
        self.assertEqual(sp_stale.action, "STOP_STALE")
        self.assertTrue(sp_stale.stale)
        self.assertEqual(sp_stale.linear_vel_m_s, 0.0)
        self.assertEqual(sp_stale.yaw_rate_rad_s, 0.0)


class McuPacketTests(unittest.TestCase):
    def test_encode_packet_layout_flags_and_crc(self) -> None:
        sp = RobotSetpoint(
            linear_vel_m_s=0.25,
            yaw_rate_rad_s=-0.50,
            leg_height_m=0.24,
            target_locked=True,
            stale=False,
            arrived=True,
        )
        pkt = encode_mcu_packet(sp)
        self.assertEqual(len(pkt), 10)
        h1, h2, flags, v_mm, yaw_mrad, h_mm, ck = struct.unpack(PACKET_FMT, pkt)
        self.assertEqual(h1, PACKET_HEADER_1)
        self.assertEqual(h2, PACKET_HEADER_2)
        self.assertEqual(flags, FLAG_TARGET_LOCKED | FLAG_ARRIVED)
        self.assertEqual(v_mm, 250)
        self.assertEqual(yaw_mrad, -500)
        self.assertEqual(h_mm, 240)
        self.assertEqual(ck, crc8(pkt[2:9]))

        stale_pkt = encode_mcu_packet(
            RobotSetpoint(0.0, 0.0, 0.24, target_locked=False, stale=True)
        )
        self.assertEqual(stale_pkt[2], FLAG_STALE)


class LoopbackIntegrationTests(unittest.TestCase):
    def test_vision_client_commands_distance_and_reconnect(self) -> None:
        server = MockPhoneServer(host="127.0.0.1", port=0, fps=30)
        port = server.start()
        client = VisionClient(host="127.0.0.1", port=port, adb_bridge=None, reconnect_delay_s=0.15)
        try:
            client.start()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and client.get_latest(max_age_s=1.0) is None:
                time.sleep(0.02)
            frame1 = client.get_latest(max_age_s=1.0)
            self.assertIsNotNone(frame1)
            assert frame1 is not None
            self.assertGreaterEqual(len(frame1.objs), 1)
            self.assertIsNotNone(frame1.objs[0].dist_m)
            self.assertIsNotNone(frame1.objs[0].yaw_deg)

            # Command round-trips (send PING last so pong confirms server processed all prior SET_* lines).
            self.assertTrue(client.send_command("SET_FPS 15"))
            self.assertTrue(client.send_command("SET_CONF 0.70"))
            self.assertTrue(client.send_command("SET_CLASSES 0"))
            self.assertTrue(client.send_command("SET_DIST 1.50 0.85"))
            self.assertTrue(client.send_command("PING"))

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and client.last_pong_monotonic == 0.0:
                time.sleep(0.02)
            self.assertGreater(client.last_pong_monotonic, 0.0)
            self.assertEqual(server.fps, 15)
            self.assertAlmostEqual(server.conf_thresh, 0.70, places=2)
            self.assertEqual(server.allowed_classes, {0})
            self.assertAlmostEqual(server.target_dist_m, 1.50, places=2)
            self.assertAlmostEqual(server.dist_scale, 0.85, places=2)

            # Stop and restart server on the same port to test auto-reconnect.
            prev_connects = client.connect_count
            server.stop()
            time.sleep(0.25)
            server = MockPhoneServer(host="127.0.0.1", port=port, fps=25)
            server.start()

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and client.connect_count <= prev_connects:
                time.sleep(0.03)
            self.assertGreater(client.connect_count, prev_connects)
        finally:
            client.stop()
            server.stop()


class AndroidAndFirmwareSanityTests(unittest.TestCase):
    def test_manifest_strictly_offline_no_internet_permission(self) -> None:
        manifest = (REPO_ROOT / "android-app" / "app" / "src" / "main" / "AndroidManifest.xml").read_text(
            encoding="utf-8"
        )
        self.assertIn("android.permission.CAMERA", manifest)
        self.assertIsNone(
            re.search(r"<uses-permission[^>]*android\.permission\.INTERNET", manifest),
            "AndroidManifest.xml must NOT declare android.permission.INTERNET!",
        )

    def test_jni_symbols_match_kotlin_external_methods(self) -> None:
        kt_src = (
            REPO_ROOT / "android-app" / "app" / "src" / "main" / "java" / "com" / "robotvision" / "honor8x" / "YoloNcnnDetector.kt"
        ).read_text(encoding="utf-8")
        cpp_src = (
            REPO_ROOT / "android-app" / "app" / "src" / "main" / "cpp" / "jni_bridge.cpp"
        ).read_text(encoding="utf-8")

        external_fns = re.findall(r"private\s+external\s+fun\s+(\w+)\s*\(", kt_src)
        self.assertTrue(len(external_fns) >= 3)
        for fn in external_fns:
            expected_symbol = f"Java_com_robotvision_honor8x_YoloNcnnDetector_{fn}"
            self.assertIn(expected_symbol, cpp_src, f"Missing JNI export: {expected_symbol}")

    def test_flag_arrived_consistent_across_components(self) -> None:
        kt_src = (
            REPO_ROOT / "android-app" / "app" / "src" / "main" / "java" / "com" / "robotvision" / "honor8x" / "RobotTracker.kt"
        ).read_text(encoding="utf-8")
        ino_src = (
            REPO_ROOT / "esp32-firmware" / "rescue_vision_rx" / "rescue_vision_rx.ino"
        ).read_text(encoding="utf-8")
        py_src = (REPO_ROOT / "pi-vision" / "robot_vision" / "mcu_bridge.py").read_text(encoding="utf-8")

        self.assertIn("FLAG_ARRIVED = 0x04", kt_src)
        self.assertIn("FLAG_ARRIVED = 0x04", ino_src)
        self.assertIn("FLAG_ARRIVED = 0x04", py_src)

    def test_calibrated_distance_scale_consistent(self) -> None:
        kt_src = (
            REPO_ROOT / "android-app" / "app" / "src" / "main" / "java" / "com" / "robotvision" / "honor8x" / "RobotTracker.kt"
        ).read_text(encoding="utf-8")
        match = re.search(r"distanceScale:\s*Float\s*=\s*([0-9.]+)f", kt_src)
        self.assertIsNotNone(match, "Could not find distanceScale default in RobotTracker.kt")
        assert match is not None
        kt_scale = float(match.group(1))
        py_scale = TrackerConfig().distance_scale
        self.assertAlmostEqual(kt_scale, py_scale, places=4)

        w_match = re.search(r"assumedPersonWidthM:\s*Float\s*=\s*([0-9.]+)f", kt_src)
        self.assertIsNotNone(w_match, "Could not find assumedPersonWidthM default in RobotTracker.kt")
        assert w_match is not None
        self.assertAlmostEqual(float(w_match.group(1)), TrackerConfig().assumed_person_width_m, places=4)

    def test_socket_name_consistent_across_components(self) -> None:
        socket_name = "robot_vision"
        files = [
            REPO_ROOT / "android-app" / "app" / "src" / "main" / "java" / "com" / "robotvision" / "honor8x" / "UsbSocketServer.kt",
            REPO_ROOT / "pi-vision" / "robot_vision" / "adb_bridge.py",
            REPO_ROOT / "pi-vision" / "test_adb_link.sh",
            REPO_ROOT / "tools" / "test_windows_adb.ps1",
        ]
        for path in files:
            content = path.read_text(encoding="utf-8")
            self.assertIn(socket_name, content, f"Socket name '{socket_name}' missing in {path}")


if __name__ == "__main__":
    unittest.main()
