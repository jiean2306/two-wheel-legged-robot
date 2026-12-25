#!/usr/bin/env bash
set -euo pipefail

echo "=== Raspberry Pi 3 B+ <-> Honor 8X USB Link Diagnostics ==="

echo "[1/5] Checking Pi power throttling..."
if command -v vcgencmd >/dev/null 2>&1; then
    vcgencmd get_throttled || true
else
    echo "  vcgencmd not available."
fi

echo "[2/5] Checking ADB devices..."
adb devices -l

echo "[3/5] Checking Honor 8X battery & temperature..."
adb shell dumpsys battery | grep -E "level:|temperature:|powered:" || true

echo "[4/5] Forwarding tcp:5000 -> localabstract:robot_vision..."
adb forward tcp:5000 localabstract:robot_vision
echo "  Forward OK."

echo "[5/5] Testing socket read (2s timeout)..."
python3 - <<'PY'
import socket
try:
    with socket.create_connection(("127.0.0.1", 5000), timeout=2.0) as s:
        s.settimeout(2.0)
        s.sendall(b"PING\n")
        data = s.recv(1024)
        print("  Received:", data.decode("utf-8", errors="replace").strip()[:200])
except OSError as exc:
    print(f"  Socket test skipped/failed (is the Android app open?): {exc}")
PY

echo "=== Diagnostics complete ==="
