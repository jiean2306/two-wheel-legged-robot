"""ADB USB bridge helper for Honor 8X <-> Raspberry Pi 3 B+."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PhoneHealth:
    battery_pct: Optional[int] = None
    temp_c: Optional[float] = None


class AdbBridge:
    def __init__(
        self,
        local_port: int = 5000,
        socket_name: str = "robot_vision",
        package_name: str = "com.robotvision.honor8x",
        activity: str = ".MainActivity",
        adb_bin: str = "adb",
    ) -> None:
        self.local_port = local_port
        self.socket_name = socket_name
        self.package_name = package_name
        self.activity = activity
        self.adb_bin = adb_bin

    def _run(self, *args: str, timeout_s: float = 5.0) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.adb_bin, *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

    def is_device_connected(self) -> bool:
        try:
            proc = self._run("devices", timeout_s=4.0)
        except (OSError, subprocess.SubprocessError):
            return False
        if proc.returncode != 0:
            return False
        for line in proc.stdout.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                return True
        return False

    def wait_for_device(self, timeout_s: float = 15.0) -> bool:
        try:
            proc = self._run("wait-for-device", timeout_s=timeout_s)
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def setup_forward(self) -> bool:
        try:
            proc = self._run(
                "forward",
                f"tcp:{self.local_port}",
                f"localabstract:{self.socket_name}",
                timeout_s=5.0,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def launch_app(self) -> bool:
        component = f"{self.package_name}/{self.activity}"
        try:
            proc = self._run("shell", "am", "start", "-n", component, timeout_s=5.0)
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def get_phone_health(self) -> PhoneHealth:
        try:
            proc = self._run("shell", "dumpsys", "battery", timeout_s=4.0)
        except (OSError, subprocess.SubprocessError):
            return PhoneHealth()
        if proc.returncode != 0:
            return PhoneHealth()

        level_match = re.search(r"^\s*level:\s*(\d+)\s*$", proc.stdout, re.MULTILINE)
        temp_match = re.search(r"^\s*temperature:\s*(\d+)\s*$", proc.stdout, re.MULTILINE)

        battery_pct = int(level_match.group(1)) if level_match else None
        temp_c = int(temp_match.group(1)) / 10.0 if temp_match else None
        return PhoneHealth(battery_pct=battery_pct, temp_c=temp_c)
