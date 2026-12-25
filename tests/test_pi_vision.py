"""Unit, loopback TCP, CRC-8, and Android static sanity tests."""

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

from mock_phone_server import MockPhoneServer
from robot_vision.mcu_bridge import (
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
    parse_ndjson_line,
)
from robot_vision.tracker_controller import TargetTrackerController, TrackerConfig
from robot_vision.vision_client import VisionClient


class ProtocolAndMathTests(unittest.TestCase):
    def test_parse_valid_frame(self) -> None:
        line = (
            '{"seq":7,"ts_ms":1735000000,"fps":22.4,"inf_ms":29.1,'
            '"img_w":480,"img_h":640,'
            '"objs":[{"cls":0,"label":"person","conf":0.91,"cx":0.5,"cy":0.6,"w":0.2,"h":0.4}]}'
        )
        frame = parse_ndjson_line(line)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.seq, 7)
        self.assertEqual(frame.img_w, 480)
        self.assertEqual(frame.img_h, 640)
        self.assertEqual(len(frame.objs), 1)
        self.assertEqual(frame.objs[0].label, "person")
        self.assertAlmostEqual(frame.objs[0].conf, 0.91, places=4)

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


class TrackerControllerTests(unittest.TestCase):
    def _make_frame(self, objs: list[Detection]) -> VisionFrame:
        return VisionFrame(seq=1, ts_ms=100, fps=20.0, inf_ms=30.0, img_w=480, img_h=640, objs=objs)

    def test_centered_at_target_distance_holds_zero(self) -> None:
        ctrl = TargetTrackerController(TrackerConfig(target_class_ids={0}, target_bbox_h=0.50))
        sp = ctrl.compute(self._make_frame([Detection(0, "person", 0.9, 0.5, 0.5, 0.2, 0.50)]), frame_age_s=0.02)
        self.assertTrue(sp.target_locked)
        self.assertFalse(sp.stale)
        self.assertAlmostEqual(sp.linear_vel_m_s, 0.0, places=6)
        self.assertAlmostEqual(sp.yaw_rate_rad_s, 0.0, places=6)

    def test_right_target_turns_right_and_far_moves_forward(self) -> None:
        ctrl = TargetTrackerController(TrackerConfig(target_class_ids={0}, target_bbox_h=0.50, ema_alpha=1.0))
        sp = ctrl.compute(self._make_frame([Detection(0, "person", 0.9, 0.8, 0.5, 0.15, 0.30)]), frame_age_s=0.01)
        self.assertTrue(sp.target_locked)
        self.assertLess(sp.yaw_rate_rad_s, 0.0)     # turn right (CW)
        self.assertGreater(sp.linear_vel_m_s, 0.0)  # move forward

    def test_left_and_close_target_turns_left_and_backs_up(self) -> None:
        ctrl = TargetTrackerController(TrackerConfig(target_class_ids={0}, target_bbox_h=0.50, ema_alpha=1.0))
        sp = ctrl.compute(self._make_frame([Detection(0, "person", 0.9, 0.2, 0.5, 0.3, 0.70)]), frame_age_s=0.01)
        self.assertTrue(sp.target_locked)
        self.assertGreater(sp.yaw_rate_rad_s, 0.0)  # turn left (CCW)
        self.assertLess(sp.linear_vel_m_s, 0.0)     # back up

    def test_stale_watchdog_zeroes_output(self) -> None:
        ctrl = TargetTrackerController(TrackerConfig(watchdog_timeout_s=0.30))
        sp = ctrl.compute(self._make_frame([Detection(0, "person", 0.9, 0.9, 0.5, 0.1, 0.1)]), frame_age_s=0.35)
        self.assertTrue(sp.stale)
        self.assertFalse(sp.target_locked)
        self.assertEqual(sp.linear_vel_m_s, 0.0)
        self.assertEqual(sp.yaw_rate_rad_s, 0.0)


class McuPacketTests(unittest.TestCase):
    def test_encode_packet_layout_and_crc(self) -> None:
        sp = RobotSetpoint(
            linear_vel_m_s=0.25,
            yaw_rate_rad_s=-0.50,
            leg_height_m=0.24,
            target_locked=True,
            stale=False,
        )
        pkt = encode_mcu_packet(sp)
        self.assertEqual(len(pkt), 10)
        h1, h2, flags, v_mm, yaw_mrad, h_mm, ck = struct.unpack(PACKET_FMT, pkt)
        self.assertEqual(h1, PACKET_HEADER_1)
        self.assertEqual(h2, PACKET_HEADER_2)
        self.assertEqual(flags, FLAG_TARGET_LOCKED)
        self.assertEqual(v_mm, 250)
        self.assertEqual(yaw_mrad, -500)
        self.assertEqual(h_mm, 240)
        self.assertEqual(ck, crc8(pkt[2:9]))

        stale_pkt = encode_mcu_packet(
            RobotSetpoint(0.0, 0.0, 0.24, target_locked=False, stale=True)
        )
        self.assertEqual(stale_pkt[2], FLAG_STALE)


class LoopbackIntegrationTests(unittest.TestCase):
    def test_vision_client_commands_and_reconnect(self) -> None:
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
            self.assertGreaterEqual(len(frame1.objs), 1)

            # Command round-trips
            self.assertTrue(client.send_command("PING"))
            self.assertTrue(client.send_command("SET_FPS 15"))
            self.assertTrue(client.send_command("SET_CONF 0.70"))
            self.assertTrue(client.send_command("SET_CLASSES 0"))

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and client.last_pong_monotonic == 0.0:
                time.sleep(0.02)
            self.assertGreater(client.last_pong_monotonic, 0.0)
            self.assertEqual(server.fps, 15)
            self.assertAlmostEqual(server.conf_thresh, 0.70, places=2)
            self.assertEqual(server.allowed_classes, {0})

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


class AndroidStaticSanityTests(unittest.TestCase):
    def test_manifest_strictly_offline_no_internet_permission(self) -> None:
        manifest = (REPO_ROOT / "android-app" / "app" / "src" / "main" / "AndroidManifest.xml").read_text(
            encoding="utf-8"
        )
        self.assertIn("android.permission.CAMERA", manifest)
        # Ensure INTERNET permission is never declared as a <uses-permission> element.
        self.assertIsNone(
            re.search(r'<uses-permission[^>]*android\.permission\.INTERNET', manifest),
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
