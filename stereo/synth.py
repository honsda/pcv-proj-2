"""Citra stereo sintetis untuk demo & pengujian (tanpa kamera).

Tekstur ditempel pada bidang-bidang datar pada kedalaman tertentu, lalu
diproyeksikan ke kedua kamera memakai parameter kalibrasi (termasuk distorsi).
Hasilnya adalah pasangan citra seperti rekaman kamera sungguhan.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import StereoCalibration


@dataclass
class Layer:
    """Bidang bertekstur, koordinat kamera kiri dalam meter."""

    x: float
    y: float
    width: float
    height: float
    z: float
    texture: np.ndarray


def make_texture(width: int, height: int, seed: int = 0) -> np.ndarray:
    """Tekstur acak berfrekuensi tinggi agar stereo matching punya banyak fitur."""
    rng = np.random.default_rng(seed)
    w = max(64, int(width))
    h = max(64, int(height))
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    texture = cv2.GaussianBlur(base, (3, 3), 0)
    for _ in range(max(80, w * h // 1200)):
        color = tuple(int(c) for c in rng.integers(30, 225, 3))
        radius = int(rng.integers(2, 9))
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(texture, center, radius, color, -1)
    for _ in range(40):
        color = tuple(int(c) for c in rng.integers(20, 235, 3))
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(texture, p1, p2, color, int(rng.integers(1, 4)))
    return texture


def make_layer(
    x: float, y: float, width: float, height: float, z: float, seed: int = 0, ppm: int = 1000
):
    """Buat layer dengan tekstur beresolusi ``ppm`` piksel per meter."""
    texture = make_texture(int(width * ppm), int(height * ppm), seed)
    return Layer(x=x, y=y, width=width, height=height, z=z, texture=texture)


def _ray_grid(calib: StereoCalibration) -> np.ndarray:
    width, height = calib.image_size
    us, vs = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    return np.stack([us, vs], axis=-1)


def _render_camera(
    calib: StereoCalibration,
    layers: list[Layer],
    K: np.ndarray,
    dist: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Render satu kamera; semua layer sudah dalam satuan kalibrasi."""
    width, height = calib.image_size
    grid = _ray_grid(calib)
    points = grid.reshape(-1, 1, 2)
    normalized = cv2.undistortPoints(points, K, dist).reshape(height, width, 2)
    ones = np.ones((height, width, 1), np.float32)
    direction = np.concatenate([normalized.astype(np.float32), ones], axis=2)

    # Arah sinar & pusat kamera dinyatakan pada kerangka kamera kiri.
    direction_left = direction @ R.astype(np.float32)  # (R^T d)^T = d^T R
    origin = (-R.T @ t).reshape(3).astype(np.float32)

    image = np.full((height, width, 3), 18, np.uint8)
    covered = np.zeros((height, width), bool)

    for layer in sorted(layers, key=lambda item: item.z):
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = (layer.z - origin[2]) / direction_left[..., 2]
        px = origin[0] + distance * direction_left[..., 0]
        py = origin[1] + distance * direction_left[..., 1]
        inside = (
            (distance > 0)
            & (px >= layer.x)
            & (px < layer.x + layer.width)
            & (py >= layer.y)
            & (py < layer.y + layer.height)
            & ~covered
        )
        if not inside.any():
            continue

        th, tw = layer.texture.shape[:2]
        map_x = ((px - layer.x) / layer.width * (tw - 1)).astype(np.float32)
        map_y = ((py - layer.y) / layer.height * (th - 1)).astype(np.float32)
        sampled = cv2.remap(
            layer.texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )
        image[inside] = sampled[inside]
        covered |= inside

    return image


def render_scene(calib: StereoCalibration, layers: list[Layer]) -> tuple[np.ndarray, np.ndarray]:
    """Render pasangan citra kiri/kanan dari daftar layer (meter)."""
    scale = 1.0 / calib.to_meters  # meter -> satuan kalibrasi
    scaled = [
        Layer(
            x=layer.x * scale,
            y=layer.y * scale,
            width=layer.width * scale,
            height=layer.height * scale,
            z=layer.z * scale,
            texture=layer.texture,
        )
        for layer in layers
    ]
    left = _render_camera(
        calib, scaled, calib.mtx_left, calib.dist_left, np.eye(3), np.zeros(3, np.float64)
    )
    right = _render_camera(
        calib, scaled, calib.mtx_right, calib.dist_right, calib.R, calib.T
    )
    return left, right


def demo_layers(seed: int = 1) -> list[Layer]:
    """Susunan demo: dinding jauh + dua kotak pada jarak berbeda."""
    return [
        make_layer(-2.0, -1.4, 4.0, 2.8, 2.6, seed + 1, ppm=350),
        make_layer(-0.30, -0.26, 0.28, 0.36, 1.55, seed + 2),
        make_layer(0.14, -0.12, 0.22, 0.26, 1.05, seed + 3),
    ]


def demo_pair(calib: StereoCalibration, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    return render_scene(calib, demo_layers(seed))
