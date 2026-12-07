"""Perhitungan disparity & kedalaman dari pasangan citra yang sudah direktifikasi."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import StereoCalibration


@dataclass
class DepthConfig:
    """Pengaturan algoritma stereo matching."""

    algo: str = "sgbm"              # "sgbm" (lebih akurat) atau "bm" (lebih cepat)
    num_disparities: int = 0        # 0 = otomatis dari min_distance_cm (kelipatan 16)
    min_disparity: int = 0
    min_distance_cm: float = 100.0  # jarak terdekat yang mau diukur (menentukan rentang)
    block_size: int = 5
    uniqueness: int = 10
    speckle_window: int = 100
    speckle_range: int = 2
    median_filter: bool = True


@dataclass
class DepthResult:
    disparity: np.ndarray           # float32 piksel, NaN = tidak valid
    depth: np.ndarray               # float32 satuan kalibrasi, NaN = tidak valid
    valid: np.ndarray               # bool
    config: DepthConfig = field(repr=False)

    @property
    def valid_ratio(self) -> float:
        return float(self.valid.mean()) if self.valid.size else 0.0

    def depth_range(self) -> tuple[float, float]:
        """Persentil 2-98 kedalaman valid (untuk pewarnaan)."""
        values = self.depth[self.valid]
        if values.size == 0:
            return float("nan"), float("nan")
        lo, hi = np.percentile(values, (2, 98))
        return float(lo), float(hi)

    def disparity_range(self) -> tuple[float, float]:
        values = self.disparity[self.valid]
        if values.size == 0:
            return float("nan"), float("nan")
        lo, hi = np.percentile(values, (2, 98))
        return float(lo), float(hi)


class StereoDepth:
    """Pembungkus StereoBM/StereoSGBM + konversi disparity ke kedalaman."""

    def __init__(self, calibration: StereoCalibration, config: DepthConfig | None = None):
        self.calibration = calibration
        self.config = config or DepthConfig()
        self._matcher = None
        self._build_matcher()

    # ------------------------------------------------------------------ setup
    def reconfigure(self, **changes) -> None:
        for key, value in changes.items():
            if not hasattr(self.config, key):
                raise AttributeError(f"DepthConfig tidak punya field '{key}'")
            setattr(self.config, key, value)
        self._build_matcher()

    def _auto_disparities(self) -> int:
        """Rentang disparity dari jarak terdekat yang ingin diukur.

        Disparitas terbesar terjadi pada benda terdekat. Rentang dibuat sedikit
        lebih lebar (10%) supaya benda tepat di batas masih terukur, lalu
        dibulatkan ke kelipatan 16 sesuai syarat SGBM/BM.
        """
        calib = self.calibration
        z_min = max(float(self.config.min_distance_cm), 1.0) / 100.0 / calib.to_meters
        d_max = calib.focal * calib.baseline_effective / z_min + calib.range_delta
        num = int(np.ceil(max(d_max, 16.0) * 1.1 / 16.0) * 16)
        return int(np.clip(num, 16, 256))

    def _build_matcher(self) -> None:
        cfg = self.config
        width = self.calibration.width

        if cfg.num_disparities <= 0:
            cfg.num_disparities = self._auto_disparities()

        # SGBM/BM mensyaratkan numDisparities kelipatan 16 dan <= lebar citra.
        cfg.num_disparities = max(16, min(int(cfg.num_disparities), width // 16 * 16))
        cfg.num_disparities = (cfg.num_disparities + 15) // 16 * 16
        cfg.block_size = max(3, int(cfg.block_size) | 1)
        cfg.min_disparity = int(cfg.min_disparity)

        if cfg.algo == "bm":
            matcher = cv2.StereoBM_create(cfg.num_disparities, cfg.block_size)
            matcher.setMinDisparity(cfg.min_disparity)
            matcher.setUniquenessRatio(cfg.uniqueness)
            matcher.setSpeckleWindowSize(cfg.speckle_window)
            matcher.setSpeckleRange(cfg.speckle_range)
            matcher.setPreFilterCap(31)
            matcher.setTextureThreshold(10)
        else:
            bs = cfg.block_size
            matcher = cv2.StereoSGBM_create(
                minDisparity=cfg.min_disparity,
                numDisparities=cfg.num_disparities,
                blockSize=bs,
                P1=8 * bs * bs,
                P2=32 * bs * bs,
                disp12MaxDiff=1,
                uniquenessRatio=cfg.uniqueness,
                speckleWindowSize=cfg.speckle_window,
                speckleRange=cfg.speckle_range,
                preFilterCap=63,
                mode=getattr(
                    cv2, "STEREO_SGBM_MODE_SGBM_3WAY", cv2.STEREO_SGBM_MODE_SGBM
                ),
            )
        self._matcher = matcher

    # ---------------------------------------------------------------- compute
    def compute(self, left_gray: np.ndarray, right_gray: np.ndarray) -> DepthResult:
        if left_gray.shape != right_gray.shape:
            raise ValueError("citra kiri & kanan harus sama ukuran setelah rektifikasi")
        if left_gray.shape[:2] != (self.calibration.height, self.calibration.width):
            raise ValueError(
                f"ukuran citra {left_gray.shape[1]}x{left_gray.shape[0]} tidak sama "
                f"dengan kalibrasi {self.calibration.width}x{self.calibration.height}"
            )

        raw = self._matcher.compute(left_gray, right_gray)

        # SGBM/BM mengembalikan disparity 4-bit desimal. Piksel tak cocok
        # ditandai nilai <= minDisparity (biasanya minDisparity - 1).
        if self.config.median_filter:
            # medianBlur tidak menerima int16 -> ubah dulu ke float32.
            filtered = cv2.medianBlur(raw.astype(np.float32), 5)
        else:
            filtered = raw
        disparity = filtered.astype(np.float32) / 16.0

        valid = (raw > (self.config.min_disparity - 1) * 16) & (disparity > 0)
        valid &= self.calibration.valid_mask
        disparity[~valid] = np.nan

        depth = self.calibration.depth_from_disparity(np.nan_to_num(disparity, nan=0.0))
        depth[~valid] = np.nan
        # Buang hasil yang tidak masuk akal (di luar 1 cm - 10 m).
        limit = 10.0 / self.calibration.to_meters
        valid &= np.isfinite(depth) & (depth > 0.01 / self.calibration.to_meters) & (depth < limit)
        depth[~valid] = np.nan
        disparity[~valid] = np.nan

        return DepthResult(disparity=disparity, depth=depth, valid=valid, config=self.config)

    # ------------------------------------------------------------- pengukuran
    @staticmethod
    def measure(
        result: DepthResult, u: int, v: int, radius: int = 3
    ) -> tuple[float | None, int]:
        """Median kedalaman di sekitar piksel (u, v) pada citra rektifikasi kiri."""
        h, w = result.depth.shape
        u0, u1 = max(0, u - radius), min(w, u + radius + 1)
        v0, v1 = max(0, v - radius), min(h, v + radius + 1)
        roi = result.depth[v0:v1, u0:u1]
        mask = result.valid[v0:v1, u0:u1]
        if not mask.any():
            return None, 0
        values = roi[mask]
        return float(np.median(values)), int(values.size)

    @staticmethod
    def center_measure(result: DepthResult, fraction: float = 0.15) -> tuple[float | None, int]:
        """Kedalaman median di kotak tengah citra (indikator cepat)."""
        h, w = result.depth.shape
        du, dv = int(w * fraction), int(h * fraction)
        cx, cy = w // 2, h // 2
        roi = result.depth[cy - dv : cy + dv, cx - du : cx + du]
        mask = result.valid[cy - dv : cy + dv, cx - du : cx + du]
        if not mask.any():
            return None, 0
        values = roi[mask]
        return float(np.median(values)), int(values.size)

    # ------------------------------------------------------------- point cloud
    def points_meters(
        self, result: DepthResult, stride: int = 2, max_depth_m: float = 10.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ubah kedalaman valid menjadi titik 3D (meter) + warna + mask sampel."""
        calib = self.calibration
        fx, fy = float(calib.P1[0, 0]), float(calib.P1[1, 1])
        cx, cy = float(calib.P1[0, 2]), float(calib.P1[1, 2])

        vs, us = np.nonzero(result.valid)
        keep = (vs % stride == 0) & (us % stride == 0)
        vs, us = vs[keep], us[keep]
        z = result.depth[vs, us] * calib.to_meters
        keep = z <= max_depth_m
        vs, us, z = vs[keep], us[keep], z[keep]

        x = (us - cx) * z / fx
        y = (vs - cy) * z / fy
        points = np.column_stack([x, y, z]).astype(np.float32)
        return points, us, vs
