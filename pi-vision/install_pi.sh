#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DST="/etc/systemd/system/robot-vision.service"

echo "[install] Installing adb and Python UART helper (optional)..."
sudo apt-get update
sudo apt-get install -y adb python3 python3-serial

echo "[install] Configuring udev rule for Honor/Huawei ADB USB vendor ID (12d1)..."
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="12d1", MODE="0666", GROUP="plugdev"' | sudo tee /etc/udev/rules.d/51-honor-adb.rules >/dev/null
sudo udevadm control --reload-rules
sudo udevadm trigger

echo "[install] Installing systemd service..."
sed "s|/home/pi/pi-vision|${SCRIPT_DIR}|g" "${SCRIPT_DIR}/systemd/robot-vision.service" | sudo tee "${SERVICE_DST}" >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable robot-vision.service

echo "[install] Done! Start now with: sudo systemctl start robot-vision.service"
echo "[install] View logs with:     journalctl -u robot-vision.service -f"
