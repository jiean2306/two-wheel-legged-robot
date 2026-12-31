#!/usr/bin/env python3
"""One-step distance scale calibration helper for Honor 8X human tracking.

Usage (offline calculation):
  python tools/calibrate_distance.py --true-dist-m 2.0 --measured-dist-m 2.35

Usage (live via ADB forward tcp:5000 localabstract:robot_vision):
  python tools/calibrate_distance.py --true-dist-m 2.0 --samples 20 --target-dist-m 1.20
"""

from __future__ import annotations

import argparse
import socket
import statistics
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pi-vision"))

from robot_vision.protocol import estimate_human_distance, parse_ndjson_line


def compute_scale(true_dist_m: float, measured_dist_m: float) -> float:
    if true_dist_m <= 0.0 or measured_dist_m <= 0.0:
        raise ValueError("Distances must be positive numbers in meters.")
    return max(0.2, min(3.0, true_dist_m / measured_dist_m))


def sample_live_distances(
    host: str,
    port: int,
    num_samples: int,
    timeout_s: float,
    hfov_deg: float,
    vfov_deg: float,
    person_height_m: float,
    camera_height_m: float,
) -> List[float]:
    samples: List[float] = []
    deadline = time.monotonic() + timeout_s
    buf = b""
    with socket.create_connection((host, port), timeout=3.0) as sock:
        sock.settimeout(1.0)
        while len(samples) < num_samples and time.monotonic() < deadline:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf and len(samples) < num_samples:
                raw_line, buf = buf.split(b"\n", 1)
                frame = parse_ndjson_line(raw_line.decode("utf-8", errors="ignore"))
                if frame is None:
                    continue
                people = [o for o in frame.objs if o.class_id == 0]
                if not people:
                    continue
                best = max(people, key=lambda o: o.conf * max(o.w * o.h, 1e-4))
                if best.dist_m is not None:
                    samples.append(best.dist_m)
                else:
                    est = estimate_human_distance(
                        best,
                        hfov_deg=hfov_deg,
                        vfov_deg=vfov_deg,
                        assumed_person_height_m=person_height_m,
                        camera_height_m=camera_height_m,
                    )
                    samples.append(est.distance_m)
    return samples


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Calibrate monocular human distanceScale multiplier")
    p.add_argument("--true-dist-m", type=float, required=True, help="Measured tape distance to person (m)")
    p.add_argument("--measured-dist-m", type=float, default=None, help="Displayed app distance (m) for offline calc")
    p.add_argument("--host", default="127.0.0.1", help="ADB forwarded socket host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=5000, help="ADB forwarded TCP port (default: 5000)")
    p.add_argument("--samples", type=int, default=20, help="Live samples to collect (default: 20)")
    p.add_argument("--timeout-s", type=float, default=15.0, help="Live sampling timeout in seconds")
    p.add_argument("--target-dist-m", type=float, default=1.20, help="Robot stop distance to emit in SET_DIST")
    p.add_argument("--hfov-deg", type=float, default=53.0)
    p.add_argument("--vfov-deg", type=float, default=67.0)
    p.add_argument("--person-height-m", type=float, default=1.70)
    p.add_argument("--cam-height-m", type=float, default=0.0)
    args = p.parse_args(argv)

    if args.measured_dist_m is not None:
        measured = args.measured_dist_m
        print(f"[calibrate] Offline input: true={args.true_dist_m:.2f}m, measured={measured:.2f}m")
    else:
        print(f"[calibrate] Sampling {args.samples} person detections from {args.host}:{args.port} ...")
        samples = sample_live_distances(
            host=args.host,
            port=args.port,
            num_samples=args.samples,
            timeout_s=args.timeout_s,
            hfov_deg=args.hfov_deg,
            vfov_deg=args.vfov_deg,
            person_height_m=args.person_height_m,
            camera_height_m=args.cam_height_m,
        )
        if not samples:
            print("[calibrate] No human detections received before timeout.", file=sys.stderr)
            return 1
        measured = statistics.median(samples)
        print(f"[calibrate] Collected {len(samples)} samples | median={measured:.3f}m | true={args.true_dist_m:.3f}m")

    scale = compute_scale(args.true_dist_m, measured)
    print(f"[calibrate] Recommended distanceScale = {scale:.3f}")
    print(f"[calibrate] Live command: SET_DIST {args.target_dist_m:.2f} {scale:.3f}")
    print(f"[calibrate] Pi CLI flag:  --dist-scale {scale:.3f} --target-dist-m {args.target_dist_m:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
