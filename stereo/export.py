"""Penyimpanan hasil: snapshot PNG, data mentah, point cloud PLY, dan CSV."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .calibration import StereoCalibration
from .depth import DepthResult, StereoDepth
from .ui import colorize, COLORMAPS


def timestamped_dir(root: str | Path, prefix: str = "snapshot") -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(root) / f"{prefix}-{stamp}"
    suffix = 1
    while path.exists():
        path = Path(root) / f"{prefix}-{stamp}-{suffix}"
        suffix += 1
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_artifacts(
    out_dir: str | Path,
    calibration: StereoCalibration,
    engine: StereoDepth,
    left: np.ndarray,
    right: np.ndarray,
    result: DepthResult,
    canvas: np.ndarray | None = None,
    meta: dict | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out / "left_rectified.png"), left)
    cv2.imwrite(str(out / "right_rectified.png"), right)

    disp_lo, disp_hi = result.disparity_range()
    depth_lo, depth_hi = result.depth_range()
    cmap = COLORMAPS[0][1]
    cv2.imwrite(
        str(out / "disparity.png"),
        colorize(result.disparity, result.valid, disp_lo, disp_hi, cmap),
    )
    cv2.imwrite(
        str(out / "depth.png"),
        colorize(result.depth, result.valid, depth_lo, depth_hi, cmap, invert=True),
    )
    if canvas is not None:
        cv2.imwrite(str(out / "dashboard.png"), canvas)

    np.savez_compressed(
        out / "data.npz",
        disparity=result.disparity,
        depth=result.depth,
        valid=result.valid,
    )
    save_ply(out / "cloud.ply", calibration, engine, left, result)

    center_value, center_count = StereoDepth.center_measure(result)
    info = {
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "kalibrasi": calibration.name,
        "file_kalibrasi": str(calibration.path),
        "ukuran": [calibration.width, calibration.height],
        "baseline": calibration.baseline,
        "satuan_kedalaman": calibration.units,
        "fokus_px": calibration.focal,
        "config": asdict(result.config),
        "valid_ratio": result.valid_ratio,
        "jarak_tengah": {
            "nilai": _clean(center_value),
            "satuan": calibration.units,
            "piksel": center_count,
        },
        "meta": _clean(meta or {}),
    }
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), "utf-8")
    return out


def _clean(obj):
    if isinstance(obj, dict):
        return {key: _clean(value) for key, value in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    return obj


def save_ply(
    path: str | Path,
    calibration: StereoCalibration,
    engine: StereoDepth,
    left_bgr: np.ndarray,
    result: DepthResult,
    stride: int = 2,
) -> Path:
    """Simpan point cloud biner (meter, warna dari citra kiri)."""
    points, us, vs = engine.points_meters(result, stride=stride)
    colors = left_bgr[vs, us]  # BGR
    n = len(points)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment dibuat oleh pcv-proj-2 stereo depth\n"
        "comment satuan: meter, sumbu kamera kiri\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    vertices = np.empty(
        n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    )
    vertices["x"], vertices["y"], vertices["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertices["r"], vertices["g"], vertices["b"] = colors[:, 2], colors[:, 1], colors[:, 0]

    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        vertices.tofile(handle)
    return Path(path)


CSV_FIELDS = (
    "frame",
    "waktu_detik",
    "valid_ratio",
    "jarak_tengah_cm",
    "probe_u",
    "probe_v",
    "probe_cm",
    "probe_piksel",
)


def open_csv(path: str | Path):
    handle = open(path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
    writer.writeheader()
    return handle, writer


def format_cm(calibration: StereoCalibration, z: float | None) -> str:
    if z is None or not np.isfinite(z):
        return ""
    return f"{z * calibration.to_meters * 100:.1f}"
