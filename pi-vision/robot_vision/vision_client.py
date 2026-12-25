"""Auto-reconnecting, low-latency TCP client for the Honor 8X ADB socket."""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Optional

from .adb_bridge import AdbBridge
from .protocol import VisionFrame, parse_ndjson_line


class VisionClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5000,
        adb_bridge: Optional[AdbBridge] = None,
        reconnect_delay_s: float = 0.5,
        auto_launch_app: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.adb_bridge = adb_bridge
        self.reconnect_delay_s = reconnect_delay_s
        self.auto_launch_app = auto_launch_app

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._sock_lock = threading.Lock()
        self._sock: Optional[socket.socket] = None

        self._state_lock = threading.Lock()
        self._connected = False
        self._latest_frame: Optional[VisionFrame] = None
        self._last_rx_monotonic: float = 0.0
        self._last_pong_monotonic: float = 0.0
        self._frame_count: int = 0
        self._connect_count: int = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="VisionClient", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._close_socket()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    @property
    def is_connected(self) -> bool:
        with self._state_lock:
            return self._connected

    @property
    def frame_count(self) -> int:
        with self._state_lock:
            return self._frame_count

    @property
    def connect_count(self) -> int:
        with self._state_lock:
            return self._connect_count

    @property
    def last_pong_monotonic(self) -> float:
        with self._state_lock:
            return self._last_pong_monotonic

    def get_latest(self, max_age_s: float = 0.35) -> Optional[VisionFrame]:
        with self._state_lock:
            if self._latest_frame is None:
                return None
            age = time.monotonic() - self._last_rx_monotonic
            if age > max_age_s:
                return None
            return self._latest_frame

    def get_frame_age_s(self) -> float:
        with self._state_lock:
            if self._last_rx_monotonic <= 0.0:
                return float("inf")
            return max(0.0, time.monotonic() - self._last_rx_monotonic)

    def send_command(self, cmd: str) -> bool:
        line = cmd.strip()
        if not line:
            return False
        payload = (line + "\n").encode("utf-8")
        with self._sock_lock:
            sock = self._sock
            if sock is None:
                return False
            try:
                sock.sendall(payload)
                return True
            except OSError:
                return False

    def _close_socket(self) -> None:
        with self._sock_lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def _set_connected(self, connected: bool) -> None:
        with self._state_lock:
            self._connected = connected
            if connected:
                self._connect_count += 1

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self.adb_bridge is not None:
                if not self.adb_bridge.is_device_connected():
                    self.adb_bridge.wait_for_device(timeout_s=2.0)
                    if self._stop_event.is_set():
                        break
                    if not self.adb_bridge.is_device_connected():
                        self._stop_event.wait(self.reconnect_delay_s)
                        continue
                self.adb_bridge.setup_forward()
                if self.auto_launch_app:
                    self.adb_bridge.launch_app()

            sock: Optional[socket.socket] = None
            try:
                sock = socket.create_connection((self.host, self.port), timeout=2.5)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(1.0)
                with self._sock_lock:
                    self._sock = sock
                self._set_connected(True)

                buf = b""
                while not self._stop_event.is_set():
                    try:
                        chunk = sock.recv(4096)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    if b"\n" not in buf:
                        # Guard against unbounded memory if sender misbehaves.
                        if len(buf) > 131072:
                            buf = b""
                        continue

                    lines = buf.split(b"\n")
                    buf = lines.pop()  # Keep trailing partial line

                    # Parse all complete lines; only the newest valid frame becomes latest.
                    newest_frame: Optional[VisionFrame] = None
                    now = time.monotonic()
                    saw_pong = False
                    for raw_line in lines:
                        text = raw_line.decode("utf-8", errors="ignore").strip()
                        if not text:
                            continue
                        if '"type":"pong"' in text or '"type": "pong"' in text:
                            try:
                                obj = json.loads(text)
                                if obj.get("type") == "pong":
                                    saw_pong = True
                                    continue
                            except ValueError:
                                pass
                        frame = parse_ndjson_line(text)
                        if frame is not None:
                            newest_frame = frame

                    if saw_pong or newest_frame is not None:
                        with self._state_lock:
                            if saw_pong:
                                self._last_pong_monotonic = now
                            if newest_frame is not None:
                                self._latest_frame = newest_frame
                                self._last_rx_monotonic = now
                                self._frame_count += 1
            except OSError:
                pass
            finally:
                self._set_connected(False)
                self._close_socket()
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

            if not self._stop_event.is_set():
                self._stop_event.wait(self.reconnect_delay_s)
