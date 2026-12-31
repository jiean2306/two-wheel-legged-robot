#!/usr/bin/env python3
"""Mock Honor 8X phone server for testing pi-vision without physical hardware."""

from __future__ import annotations

import argparse
import json
import math
import socket
import threading
import time
from typing import List, Optional, Set


class MockPhoneServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 5000, fps: int = 20) -> None:
        self.host = host
        self.port = port
        self.fps = max(1, min(60, fps))
        self.conf_thresh = 0.35
        self.allowed_classes: Optional[Set[int]] = None
        self.dimmed = False
        self.target_dist_m = 1.20
        self.dist_scale = 1.0
        self.cam_height_m = 0.0

        self.received_commands: List[str] = []
        self._cmd_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._server_sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(4)
        sock.settimeout(0.25)
        self._server_sock = sock
        self.port = sock.getsockname()[1]

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._accept_loop, name="MockPhoneAccept", daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set() and self._server_sock is not None:
            try:
                conn, _addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            t = threading.Thread(target=self._serve_client, args=(conn,), daemon=True)
            t.start()

    def _serve_client(self, conn: socket.socket) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(0.2)
        send_lock = threading.Lock()
        client_alive = threading.Event()
        client_alive.set()

        def _send_line(obj: dict) -> bool:
            raw = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
            with send_lock:
                try:
                    conn.sendall(raw)
                    return True
                except OSError:
                    client_alive.clear()
                    return False

        def _reader() -> None:
            buf = b""
            while client_alive.is_set() and not self._stop_event.is_set():
                try:
                    chunk = conn.recv(1024)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    cmd = raw_line.decode("utf-8", errors="ignore").strip()
                    if not cmd:
                        continue
                    with self._cmd_lock:
                        self.received_commands.append(cmd)
                    self._handle_command(cmd, _send_line)
            client_alive.clear()

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        seq = 0
        t0 = time.monotonic()
        try:
            while client_alive.is_set() and not self._stop_event.is_set():
                now = time.monotonic()
                t = now - t0
                seq += 1

                # Simulate a person walking smoothly between 0.65m and 3.0m and left/right.
                sim_dist_m = 1.825 + 1.175 * math.cos(t * 0.45)
                tan_half_v = math.tan(math.radians(67.0 * 0.5))
                tan_half_h = math.tan(math.radians(53.0 * 0.5))
                sim_h = min(0.95, 1.70 / (2.0 * sim_dist_m * tan_half_v))
                sim_w = min(0.80, 0.45 / (2.0 * sim_dist_m * tan_half_h))
                sim_cx = 0.5 + 0.25 * math.sin(t * 0.7)
                sim_yaw_deg = math.degrees(math.atan((sim_cx - 0.5) * 2.0 * tan_half_h))
                objs = [
                    {
                        "cls": 0,
                        "label": "person",
                        "conf": 0.91,
                        "cx": round(sim_cx, 4),
                        "cy": 0.52,
                        "w": round(sim_w, 4),
                        "h": round(sim_h, 4),
                        "dist_m": round(sim_dist_m * self.dist_scale, 2),
                        "yaw_deg": round(sim_yaw_deg, 1),
                    },
                    {
                        "cls": 56,
                        "label": "chair",
                        "conf": 0.62,
                        "cx": 0.18,
                        "cy": 0.68,
                        "w": 0.14,
                        "h": 0.24,
                    },
                ]
                filtered = [
                    o
                    for o in objs
                    if o["conf"] >= self.conf_thresh
                    and (self.allowed_classes is None or o["cls"] in self.allowed_classes)
                ]
                frame = {
                    "seq": seq,
                    "ts_ms": int(time.time() * 1000),
                    "fps": float(self.fps),
                    "inf_ms": 31.5,
                    "img_w": 480,
                    "img_h": 640,
                    "objs": filtered,
                }
                if not _send_line(frame):
                    break

                time.sleep(1.0 / max(1, self.fps))
        finally:
            client_alive.clear()
            try:
                conn.close()
            except OSError:
                pass
            reader_thread.join(timeout=1.0)

    def _handle_command(self, cmd_line: str, send_fn) -> None:
        parts = cmd_line.split(None, 1)
        cmd = parts[0].upper()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "PING":
            send_fn({"type": "pong", "ts_ms": int(time.time() * 1000)})
        elif cmd == "SET_FPS":
            try:
                self.fps = max(1, min(60, int(arg)))
            except ValueError:
                pass
        elif cmd == "SET_CONF":
            try:
                self.conf_thresh = max(0.05, min(0.95, float(arg)))
            except ValueError:
                pass
        elif cmd == "SET_CLASSES":
            if not arg or arg.lower() == "all":
                self.allowed_classes = None
            else:
                try:
                    self.allowed_classes = {int(x.strip()) for x in arg.split(",") if x.strip()}
                except ValueError:
                    pass
        elif cmd == "SET_DIM":
            self.dimmed = arg in ("1", "true", "True")
        elif cmd == "SET_DIST":
            toks = arg.split()
            if toks:
                try:
                    self.target_dist_m = max(0.4, min(8.0, float(toks[0])))
                except ValueError:
                    pass
            if len(toks) >= 2:
                try:
                    self.dist_scale = max(0.2, min(3.0, float(toks[1])))
                except ValueError:
                    pass
        elif cmd == "SET_CAM_HEIGHT":
            try:
                self.cam_height_m = max(0.0, min(2.5, float(arg)))
            except ValueError:
                pass


def main() -> int:
    p = argparse.ArgumentParser(description="Mock Honor 8X NDJSON detection stream server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()

    server = MockPhoneServer(host=args.host, port=args.port, fps=args.fps)
    bound_port = server.start()
    print(f"[mock-phone] Streaming synthetic detections on {args.host}:{bound_port} @ {args.fps} FPS (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[mock-phone] Stopping.")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
