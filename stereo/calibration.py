"""Pembacaan & pemakaian parameter kalibrasi stereo (format YAML OpenCV).

File kalibrasi berisi matriks kamera kiri/kanan, koefisien distorsi, pose
relatif (R, T), dan hasil rektifikasi (R1, R2, P1, P2, Q). Semua perhitungan
kedalaman memakai parameter rektifikasi, jadi citra wajib direktifikasi dulu.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIB_DIR = ROOT / "calib"

MATRIX_KEYS = (
    "mtx_left",
    "dist_left",
    "mtx_right",
    "dist_right",
    "R",
    "T",
    "R1",
    "R2",
    "P1",
    "P2",
    "Q",
)


class CalibrationError(RuntimeError):
    """Parameter kalibrasi tidak ditemukan / tidak valid."""


def available_calibrations() -> list[Path]:
    """Daftar file kalibrasi di folder ``calib/``."""
    if not CALIB_DIR.is_dir():
        return []
    return sorted(CALIB_DIR.glob("stereo_calibration_*.yaml"))


def _display_name(path: Path) -> str:
    return path.stem.removeprefix("stereo_calibration_")


@dataclass
class StereoCalibration:
    """Parameter stereo + peta rektifikasi yang siap dipakai."""

    name: str
    path: Path
    mtx_left: np.ndarray
    dist_left: np.ndarray
    mtx_right: np.ndarray
    dist_right: np.ndarray
    R: np.ndarray
    T: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    image_size: tuple[int, int]
    units_hint: str | None = None
    _maps_left: tuple[np.ndarray, np.ndarray] = field(init=False, repr=False)
    _maps_right: tuple[np.ndarray, np.ndarray] = field(init=False, repr=False)
    _valid_left: np.ndarray = field(init=False, repr=False)
    _valid_right: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        w, h = self.image_size
        if w <= 0 or h <= 0:
            raise CalibrationError(f"{self.path.name}: image_size tidak valid ({w}x{h})")

        self._maps_left = cv2.initUndistortRectifyMap(
            self.mtx_left, self.dist_left, self.R1, self.P1[:, :3], (w, h), cv2.CV_32FC1
        )
        self._maps_right = cv2.initUndistortRectifyMap(
            self.mtx_right, self.dist_right, self.R2, self.P2[:, :3], (w, h), cv2.CV_32FC1
        )

        # Piksel yang peta rektifikasinya mengambil dari luar citra asli.
        ones = np.ones((h, w), np.uint8)
        self._valid_left = (
            cv2.remap(ones, *self._maps_left, cv2.INTER_NEAREST, borderValue=0) > 0
        )
        self._valid_right = (
            cv2.remap(ones, *self._maps_right, cv2.INTER_NEAREST, borderValue=0) > 0
        )

    # ---------------------------------------------------------------- properti
    @property
    def width(self) -> int:
        return self.image_size[0]

    @property
    def height(self) -> int:
        return self.image_size[1]

    @property
    def baseline(self) -> float:
        """Baseline (jarak antar kamera) dalam satuan file kalibrasi."""
        return float(abs(self.P2[0, 3] / self.P2[0, 0]))

    @property
    def focal(self) -> float:
        return float(self.P1[0, 0])

    @property
    def units(self) -> str:
        """Satuan translasi: dari metadata YAML, atau tebakan dari baseline."""
        if self.units_hint in ("m", "cm", "mm"):
            return self.units_hint
        b = float(np.linalg.norm(self.T))
        if b >= 50.0:
            return "mm"
        if b >= 1.0:
            return "cm"
        return "m"

    @property
    def to_meters(self) -> float:
        return {"mm": 0.001, "cm": 0.01, "m": 1.0}[self.units]

    @property
    def valid_mask(self) -> np.ndarray:
        """Gabungan area valid kedua citra rektifikasi."""
        return self._valid_left & self._valid_right

    def distance_text(self, z: float) -> str:
        """Format jarak (nilai kedalaman memakai satuan kalibrasi)."""
        z_m = z * self.to_meters
        if z_m < 1.0:
            return f"{z_m * 100:.1f} cm"
        return f"{z_m:.2f} m"

    # ------------------------------------------------------------------ proses
    def rectify_pair(
        self, left: np.ndarray, right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rektifikasi sepasang citra; ukuran otomatis disamakan ke kalibrasi."""
        left = _fit(left, self.image_size)
        right = _fit(right, self.image_size)
        return (
            cv2.remap(left, *self._maps_left, cv2.INTER_LINEAR),
            cv2.remap(right, *self._maps_right, cv2.INTER_LINEAR),
        )

    def depth_from_disparity(self, disparity: np.ndarray) -> np.ndarray:
        """Z = f * B / d (satuan mengikuti kalibrasi)."""
        d = np.asarray(disparity, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (self.focal * self.baseline) / d
        z[~np.isfinite(z)] = np.nan
        return z

    def check(self) -> dict[str, tuple[bool, str]]:
        """Pemeriksaan cepat konsistensi parameter (dipakai ``--check``)."""
        results: dict[str, tuple[bool, str]] = {}

        def add(label: str, ok: bool, detail: str) -> None:
            results[label] = (bool(ok), detail)

        add("ukuran citra", self.width > 0 and self.height > 0, f"{self.width}x{self.height}")
        add("baseline", self.baseline > 0, f"{self.baseline:.4f} ({self.units})")

        det_r = float(np.linalg.det(self.R))
        add("det(R) = 1", abs(det_r - 1.0) < 0.01, f"{det_r:.6f}")

        for label, rot in (("R1 ortogonal", self.R1), ("R2 ortogonal", self.R2)):
            err = float(np.abs(rot @ rot.T - np.eye(3)).max())
            add(label, err < 1e-3, f"error {err:.2e}")

        q_baseline = 1.0 / abs(float(self.Q[3, 2])) if self.Q[3, 2] else 0.0
        add(
            "Q konsisten dengan baseline",
            abs(q_baseline - self.baseline) < 0.01 * max(self.baseline, 1e-9),
            f"{q_baseline:.4f} vs {self.baseline:.4f}",
        )
        add(
            "Q fokus = fx rektifikasi",
            abs(float(self.Q[2, 3]) - self.focal) < 0.01 * self.focal,
            f"{float(self.Q[2, 3]):.3f} vs {self.focal:.3f}",
        )

        err_mean, err_max = self.epipolar_error()
        add("epipolar rata-rata < 0.5 px", err_mean < 0.5, f"{err_mean:.3f} px")
        add("epipolar maksimum < 2 px", err_max < 2.0, f"{err_max:.3f} px")
        return results

    def epipolar_error(self, samples: int = 300, z_range: tuple[float, float] = (0.5, 2.0)):
        """Ukur selisih baris titik 3D setelah direktifikasi (dalam piksel)."""
        rng = np.random.default_rng(0)
        z = rng.uniform(*z_range, samples) / self.to_meters  # meter -> satuan kalibrasi
        x = rng.uniform(-0.3, 0.3, samples) * z
        y = rng.uniform(-0.2, 0.2, samples) * z
        points = np.column_stack([x, y, z])

        left_px = self._project(points, self.mtx_left, self.dist_left, np.eye(3), np.zeros(3))
        right_px = self._project(points, self.mtx_right, self.dist_right, self.R, self.T)

        left_rect = self._rectify_points(left_px, self.mtx_left, self.dist_left, self.R1, self.P1)
        right_rect = self._rectify_points(right_px, self.mtx_right, self.dist_right, self.R2, self.P2)
        dy = np.abs(left_rect[:, 1] - right_rect[:, 1])
        return float(dy.mean()), float(dy.max())

    @staticmethod
    def _project(points, K, dist, R, t):
        cam = (R @ points.T + t.reshape(3, 1)).T
        px = (K @ cam.T).T
        px = px[:, :2] / px[:, 2:3]
        return cv2.undistortPoints(
            px.reshape(-1, 1, 2).astype(np.float32), K.astype(np.float32), dist.astype(np.float32)
        ).reshape(-1, 2)

    @staticmethod
    def _rectify_points(undistorted, K, dist, R_rect, P_rect):
        norm = undistorted.astype(np.float64)
        hom = np.c_[norm, np.ones(len(norm))]
        rect = (P_rect[:, :3] @ R_rect @ hom.T).T
        return rect[:, :2] / rect[:, 2:3]


def _fit(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Samakan ukuran citra ke ukuran kalibrasi (tanpa mengubah rasio)."""
    if image is None:
        raise CalibrationError("citra kosong")
    h, w = image.shape[:2]
    tw, th = size
    if (w, h) == (tw, th):
        return image
    return cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)


def load(source: str | Path) -> StereoCalibration:
    """Muat kalibrasi dari nama (``abrar``) atau path file YAML."""
    path = resolve_path(source)
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise CalibrationError(f"Tidak bisa membuka file kalibrasi: {path}")

    try:
        data: dict[str, np.ndarray] = {}
        for key in MATRIX_KEYS + ("image_size",):
            node = storage.getNode(key)
            if node.empty():
                raise CalibrationError(f"{path.name}: node '{key}' tidak ditemukan")
            data[key] = np.asarray(node.mat(), dtype=np.float64)
        units_node = storage.getNode("units")
        units_hint = None if units_node.empty() else units_node.string().strip().lower()
    finally:
        storage.release()

    size = data["image_size"].reshape(-1)
    if size.size < 2:
        raise CalibrationError(f"{path.name}: image_size tidak lengkap")

    return StereoCalibration(
        name=_display_name(path),
        path=path,
        mtx_left=data["mtx_left"],
        dist_left=data["dist_left"],
        mtx_right=data["mtx_right"],
        dist_right=data["dist_right"],
        R=data["R"],
        T=data["T"].reshape(3, 1),
        R1=data["R1"],
        R2=data["R2"],
        P1=data["P1"],
        P2=data["P2"],
        Q=data["Q"],
        image_size=(int(size[0]), int(size[1])),
        units_hint=units_hint,
    )


def resolve_path(source: str | Path) -> Path:
    """Cari file kalibrasi dari nama pendek atau path lengkap."""
    candidate = Path(source)
    if candidate.is_file():
        return candidate
    if candidate.suffix.lower() in (".yaml", ".yml"):
        raise CalibrationError(f"File kalibrasi tidak ditemukan: {candidate}")
    named = CALIB_DIR / f"stereo_calibration_{source}.yaml"
    if named.is_file():
        return named
    available = ", ".join(_display_name(p) for p in available_calibrations()) or "(kosong)"
    raise CalibrationError(
        f"Kalibrasi '{source}' tidak dikenal. Pilihan: {available}. "
        f"Atau berikan path file YAML."
    )
