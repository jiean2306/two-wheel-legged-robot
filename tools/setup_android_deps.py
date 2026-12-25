#!/usr/bin/env python3
"""Download Tencent NCNN Android prebuilt library and export a YOLO model to NCNN.

Usage:
  python tools/setup_android_deps.py
  python tools/setup_android_deps.py --model yolov8n.pt --imgsz 320
  python tools/setup_android_deps.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
NCNN_DEST = REPO_ROOT / "android-app" / "app" / "src" / "main" / "cpp" / "ncnn-android"
ASSETS_DEST = REPO_ROOT / "android-app" / "app" / "src" / "main" / "assets"
GITHUB_RELEASE_API = "https://api.github.com/repos/Tencent/ncnn/releases/latest"


def fetch_latest_ncnn_asset(use_vulkan: bool = False) -> tuple[str, str]:
    req = urllib.request.Request(
        GITHUB_RELEASE_API,
        headers={"User-Agent": "wheel-legged-vision-setup/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    assets = release.get("assets", [])
    if use_vulkan:
        pattern = re.compile(r"^ncnn-\d+-android-vulkan\.zip$")
    else:
        pattern = re.compile(r"^ncnn-\d+-android\.zip$")

    for asset in assets:
        name = asset.get("name", "")
        if pattern.match(name):
            return name, asset["browser_download_url"]

    # Fallback: match any android zip with matching vulkan preference.
    for asset in assets:
        name = asset.get("name", "")
        if not name.endswith(".zip") or "android" not in name:
            continue
        is_vk = "vulkan" in name
        if is_vk == use_vulkan:
            return name, asset["browser_download_url"]

    raise RuntimeError(f"Could not find suitable NCNN Android zip in release {release.get('tag_name')}")


def install_ncnn_from_zip(zip_path: Path, dest_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_path)

        # Locate the directory containing arm64-v8a/lib/cmake/ncnn/ncnnConfig.cmake
        found_root: Optional[Path] = None
        for cfg in tmp_path.rglob("ncnnConfig.cmake"):
            parts = cfg.parts
            if "arm64-v8a" in parts:
                idx = parts.index("arm64-v8a")
                found_root = Path(*parts[:idx])
                break

        if found_root is None:
            raise RuntimeError("Extracted archive does not contain arm64-v8a/lib/cmake/ncnn/ncnnConfig.cmake")

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(found_root, dest_dir)
        print(f"[setup] Installed NCNN Android SDK to: {dest_dir}")


def export_yolo_ncnn(model_name: str, imgsz: int, assets_dir: Path) -> None:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'ultralytics' package is required for model export.\n"
            "Install it with: pip install ultralytics ncnn"
        ) from exc

    with tempfile.TemporaryDirectory() as tmp:
        cwd_backup = Path.cwd()
        try:
            print(f"[setup] Exporting {model_name} to NCNN (imgsz={imgsz}, half=False)...")
            model = YOLO(model_name)
            export_path = Path(model.export(format="ncnn", imgsz=imgsz, half=False))
            param_src = export_path / "model.ncnn.param"
            bin_src = export_path / "model.ncnn.bin"
            if not param_src.exists() or not bin_src.exists():
                raise RuntimeError(f"Expected model.ncnn.param/.bin in {export_path}")

            assets_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(param_src, assets_dir / "model.ncnn.param")
            shutil.copy2(bin_src, assets_dir / "model.ncnn.bin")
            print(f"[setup] Copied NCNN model files to: {assets_dir}")
        finally:
            _ = cwd_backup


def export_yolo_onnx(model_name: str, imgsz: int, assets_dir: Path) -> None:
    try:
        import onnx  # type: ignore
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'ultralytics' and 'onnx' packages are required for ONNX export.\n"
            "Install them with: pip install ultralytics onnx onnxruntime"
        ) from exc

    print(f"[setup] Exporting {model_name} to ONNX (imgsz={imgsz}, opset=12, half=False)...")
    model = YOLO(model_name)
    export_path = Path(
        model.export(format="onnx", imgsz=imgsz, half=False, simplify=False, opset=12, dynamic=False)
    )
    if not export_path.exists():
        raise RuntimeError(f"Expected exported ONNX model at {export_path}")

    # Keep IR version <= 9 for compatibility with onnxruntime-android 1.20.0.
    m = onnx.load(str(export_path))
    if m.ir_version > 9:
        m.ir_version = 9
        onnx.save(m, str(export_path))

    assets_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(export_path, assets_dir / "model.onnx")
    print(f"[setup] Copied ONNX baseline model to: {assets_dir / 'model.onnx'}")


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Set up NCNN Android SDK and YOLO NCNN/ONNX model assets")
    p.add_argument("--model", default="yolo11n.pt", help="Ultralytics YOLO model to export (default: yolo11n.pt)")
    p.add_argument("--imgsz", type=int, default=320, help="Square input size (default: 320)")
    p.add_argument("--vulkan", action="store_true", help="Download NCNN Vulkan build instead of CPU-only")
    p.add_argument("--skip-ncnn", action="store_true", help="Skip downloading NCNN Android SDK")
    p.add_argument("--skip-model", action="store_true", help="Skip exporting YOLO NCNN model")
    p.add_argument("--skip-onnx", action="store_true", help="Skip exporting YOLO ONNX baseline model")
    p.add_argument("--dry-run", action="store_true", help="Print actions and target paths without downloading/exporting")
    args = p.parse_args(argv)

    print(f"[setup] Repo root:   {REPO_ROOT}")
    print(f"[setup] NCNN target: {NCNN_DEST}")
    print(f"[setup] Model dest:  {ASSETS_DEST}")
    print(f"[setup] Config:      model={args.model}, imgsz={args.imgsz}, vulkan={args.vulkan}")

    if args.dry_run:
        if not args.skip_ncnn:
            print(f"[dry-run] Would query {GITHUB_RELEASE_API} for {'ncnn-*-android-vulkan.zip' if args.vulkan else 'ncnn-*-android.zip'}")
        if not args.skip_model:
            print(f"[dry-run] Would run YOLO('{args.model}').export(format='ncnn', imgsz={args.imgsz}, half=False)")
        if not args.skip_onnx:
            print(f"[dry-run] Would run YOLO('{args.model}').export(format='onnx', imgsz={args.imgsz}, opset=12, half=False)")
        print("[dry-run] OK — no files modified.")
        return 0

    if not args.skip_ncnn:
        asset_name, url = fetch_latest_ncnn_asset(use_vulkan=args.vulkan)
        print(f"[setup] Downloading {asset_name} ...")
        with tempfile.TemporaryDirectory() as tmp:
            zip_file = Path(tmp) / asset_name
            urllib.request.urlretrieve(url, zip_file)
            install_ncnn_from_zip(zip_file, NCNN_DEST)

    if not args.skip_model:
        export_yolo_ncnn(args.model, args.imgsz, ASSETS_DEST)

    if not args.skip_onnx:
        export_yolo_onnx(args.model, args.imgsz, ASSETS_DEST)

    print("[setup] Complete! Open android-app/ in Android Studio or build with Gradle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
