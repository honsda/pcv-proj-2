"""Pembacaan & pemakaian parameter kalibrasi stereo (format YAML OpenCV).

File kalibrasi berisi matriks kamera kiri/kanan, koefisien distorsi, pose
relatif (R, T), dan hasil rektifikasi (R1, R2, P1, P2, Q). Semua perhitungan
kedalaman memakai parameter rektifikasi, jadi citra wajib direktifikasi dulu.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIB_DIR = ROOT / "calib"
UNIT_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0}

# Batas bawah luas citra rektifikasi yang masih dianggap sehat. Di bawah ini
# bingkai hitam mendominasi dan disparity hampir kosong.
MIN_VALID_AREA = 0.6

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


def content_mask(maps, size) -> np.ndarray:
    """Piksel rektifikasi yang benar-benar mengambil isi citra asli.

    Tepi 2 piksel dan bingkai hasil erosi dibuang karena di situ remap masih
    menyeret piksel luar (disparity-nya ngawur). Sama seperti repo pembanding.
    """
    w, h = size
    ones = np.ones((h, w), np.uint8)
    mask = cv2.remap(ones, *maps, cv2.INTER_NEAREST, borderValue=0)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    mask[:2, :] = 0
    mask[-2:, :] = 0
    mask[:, :2] = 0
    mask[:, -2:] = 0
    return mask > 0


def select_alpha(
    K1,
    D1,
    K2,
    D2,
    size,
    R,
    T,
    min_area: float = MIN_VALID_AREA,
    step: float = 0.05,
):
    """Alpha terbesar yang rektifikasinya masih wajar.

    ``stereoRectify`` bisa menghasilkan fokus negatif (citra tercermin) atau
    menyusut ekstrem kalau baseline antar kamera miring. Fungsi ini menurunkan
    alpha bertahap sampai fokus positif dan area isinya cukup.
    """
    flags = cv2.CALIB_ZERO_DISPARITY
    steps = int(round(1.0 / step))
    for index in range(steps, -1, -1):
        alpha = index * step
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K1, D1, K2, D2, size, R, T, flags=flags, alpha=float(alpha)
        )
        if P1[0, 0] <= 0:
            continue
        maps_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1[:, :3], size, cv2.CV_32FC1)
        maps_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2[:, :3], size, cv2.CV_32FC1)
        area = float((content_mask(maps_l, size) & content_mask(maps_r, size)).mean())
        if area >= min_area:
            return float(alpha), (R1, R2, P1, P2, Q)
    return None, None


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
    # Nilai fokus kamera saat kalibrasi (opsional). Dipakai lagi saat merekam
    # supaya fokus tidak berubah dan matriks K tetap berlaku.
    focus_value: int | None = None
    # Koreksi jarak (opsional). Lihat tools/kalibrasi_jarak.py.
    # Z = f * B' / (d + delta) dengan B' = range_baseline.
    range_delta: float = 0.0
    range_baseline: float | None = None
    range_samples: list[dict] = field(default_factory=list, repr=False)
    _maps_left: tuple[np.ndarray, np.ndarray] = field(init=False, repr=False)
    _maps_right: tuple[np.ndarray, np.ndarray] = field(init=False, repr=False)
    _valid_left: np.ndarray = field(init=False, repr=False)
    _valid_right: np.ndarray = field(init=False, repr=False)
    # Hasil pemilihan alpha saat rektifikasi dinilai terlalu sempit / rusak.
    alpha_effective: float | None = field(default=None, init=False)
    rectify_warning: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        w, h = self.image_size
        if w <= 0 or h <= 0:
            raise CalibrationError(f"{self.path.name}: image_size tidak valid ({w}x{h})")

        self._build_maps()

        # Seperti repo pembanding: rektifikasi yang menyusut drastis (atau bahkan
        # menghasilkan fokus negatif) membuat mayoritas frame jadi bingkai hitam
        # dan disparity nyaris kosong. Kalau terdeteksi, alpha dipilih ulang.
        area = self.valid_area
        if self.focal <= 0 or area < MIN_VALID_AREA:
            fokus_lama = self.focal
            alpha, rect = select_alpha(
                self.mtx_left,
                self.dist_left,
                self.mtx_right,
                self.dist_right,
                self.image_size,
                self.R,
                self.T,
            )
            if rect is not None:
                R1, R2, P1, P2, Q = rect
                self.R1, self.R2 = R1, R2
                self.P1, self.P2, self.Q = P1, P2, Q
                self.alpha_effective = alpha
                self.rectify_warning = (
                    f"rektifikasi dihitung ulang dengan alpha {alpha:.2f} "
                    f"(semula fokus {fokus_lama:.1f} px / area {area * 100:.1f}%); "
                    "kalibrasi ulang disarankan"
                )
                self._build_maps()

    def _build_maps(self) -> None:
        """Hitung peta rektifikasi & masker area yang benar-benar berisi citra."""
        w, h = self.image_size
        self._maps_left = cv2.initUndistortRectifyMap(
            self.mtx_left, self.dist_left, self.R1, self.P1[:, :3], (w, h), cv2.CV_32FC1
        )
        self._maps_right = cv2.initUndistortRectifyMap(
            self.mtx_right, self.dist_right, self.R2, self.P2[:, :3], (w, h), cv2.CV_32FC1
        )
        self._valid_left = content_mask(self._maps_left, (w, h))
        self._valid_right = content_mask(self._maps_right, (w, h))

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
    def focal_y(self) -> float:
        """Fokus vertikal rektifikasi (untuk mengukur tinggi objek)."""
        return float(self.P1[1, 1])

    @property
    def baseline_effective(self) -> float:
        """Baseline yang dipakai menghitung kedalaman (sudah dikoreksi bila ada)."""
        return self.baseline if self.range_baseline is None else float(self.range_baseline)

    @property
    def has_range_correction(self) -> bool:
        return self.range_baseline is not None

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
        return UNIT_TO_M[self.units]

    @property
    def valid_mask(self) -> np.ndarray:
        """Gabungan area valid kedua citra rektifikasi."""
        return self._valid_left & self._valid_right

    @property
    def valid_area(self) -> float:
        """Bagian citra rektifikasi yang masih berisi citra asli (0..1)."""
        mask = self.valid_mask
        return float(mask.mean()) if mask.size else 0.0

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
        """Rektifikasi sepasang citra; ukuran disamakan ke kalibrasi."""
        left = _fit(left, self.image_size, "kiri")
        right = _fit(right, self.image_size, "kanan")
        return (
            cv2.remap(left, *self._maps_left, cv2.INTER_LINEAR),
            cv2.remap(right, *self._maps_right, cv2.INTER_LINEAR),
        )

    def depth_from_disparity(self, disparity: np.ndarray) -> np.ndarray:
        """Z = f * B' / (d + delta); tanpa koreksi delta = 0 dan B' = B."""
        d = np.asarray(disparity, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (self.focal * self.baseline_effective) / (d + self.range_delta)
        return np.where(np.isfinite(z), z, np.nan)

    def check(self) -> dict[str, tuple[bool, str]]:
        """Pemeriksaan cepat konsistensi parameter (dipakai ``--check``)."""
        results: dict[str, tuple[bool, str]] = {}

        def add(label: str, ok: bool, detail: str) -> None:
            results[label] = (bool(ok), detail)

        add("ukuran citra", self.width > 0 and self.height > 0, f"{self.width}x{self.height}")
        add("baseline", self.baseline > 0, f"{self.baseline:.4f} ({self.units})")
        if self.focus_value is not None:
            add(
                "fokus kamera tercatat",
                True,
                f"{self.focus_value} (dipakai lagi otomatis saat merekam)",
            )

        # Kesehatan rektifikasi: kalau distorsi overfit, stereoRectify memperkecil
        # citra sehingga sebagian besar frame jadi bingkai hitam dan disparity
        # hampir kosong. Rasio P1/fx mentah yang jauh di bawah 1 adalah tandanya.
        area = float(self.valid_mask.mean()) if self.valid_mask.size else 0.0
        add("area valid rektifikasi ≥ 70%", area >= 0.7, f"{area * 100:.1f}% piksel")
        fx_mentah = float(self.mtx_left[0, 0])
        rasio = self.focal / fx_mentah if fx_mentah else 0.0
        add(
            "fx rektifikasi / fx mentah",
            0.7 <= rasio <= 1.5,
            f"{self.focal:.1f} / {fx_mentah:.1f} = {rasio:.2f}",
        )
        if self.rectify_warning:
            add(
                "alpha rektifikasi otomatis",
                bool(self.alpha_effective is not None and self.alpha_effective >= 0.5),
                self.rectify_warning,
            )
        if self.has_range_correction:
            ratio = self.baseline_effective / self.baseline if self.baseline else 0.0
            add(
                "koreksi jarak aktif",
                abs(self.range_delta) < 20 and 0.5 < ratio < 1.5,
                f"B' {self.baseline_effective:.4f} {self.units}, "
                f"delta {self.range_delta:+.3f} px ({len(self.range_samples)} titik ukur)",
            )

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


def rectify_area(K1, D1, K2, D2, R1, R2, P1, P2, size) -> float:
    """Bagian citra rektifikasi yang masih berisi citra asli (0..1)."""
    maps_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1[:, :3], size, cv2.CV_32FC1)
    maps_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2[:, :3], size, cv2.CV_32FC1)
    return float((content_mask(maps_l, size) & content_mask(maps_r, size)).mean())


def _fit(image: np.ndarray, size: tuple[int, int], sisi: str = "citra") -> np.ndarray:
    """Samakan ukuran citra ke ukuran kalibrasi.

    Resolusi boleh berbeda asal rasio aspeknya sama (mis. rekaman 1280x960 untuk
    kalibrasi 640x480): penskalaan seragam tidak mengubah proyeksi. Rasio yang
    berbeda berarti kamera mengabaikan permintaan resolusi -> rektifikasi pasti
    ngawur, jadi lebih baik berhenti dengan pesan jelas.
    """
    if image is None:
        raise CalibrationError("citra kosong")
    h, w = image.shape[:2]
    tw, th = size
    if (w, h) == (tw, th):
        return image
    rasio_citra, rasio_kalib = w / h, tw / th
    if abs(rasio_citra - rasio_kalib) > 0.01 * rasio_kalib:
        raise CalibrationError(
            f"citra {sisi} {w}x{h} (rasio {rasio_citra:.3f}) tidak sama dengan "
            f"kalibrasi {tw}x{th} (rasio {rasio_kalib:.3f}). Kamera mengabaikan "
            f"permintaan resolusi; rekam ulang dengan --width {tw} --height {th}."
        )
    return cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)


def range_path(name: str) -> Path:
    """Lokasi file koreksi jarak untuk satu kalibrasi (sidecar JSON)."""
    return CALIB_DIR / f"range_{name}.json"


def load_range_correction(calibration: "StereoCalibration") -> None:
    """Terapkan sidecar ``calib/range_<nama>.json`` bila ada (tanpa error bila tidak)."""
    path = range_path(calibration.name)
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return

    baseline = float(data.get("baseline_corrected", 0.0) or 0.0)
    delta = float(data.get("delta_px", 0.0) or 0.0)
    units = str(data.get("satuan", calibration.units)).strip().lower()
    if baseline > 0:
        factor = UNIT_TO_M.get(units, 1.0) / calibration.to_meters
        calibration.range_baseline = baseline * factor
    calibration.range_delta = delta
    samples = data.get("samples") or []
    calibration.range_samples = [item for item in samples if isinstance(item, dict)]


def save_range_correction(
    name: str, baseline_corrected: float, delta_px: float, units: str, samples: list[dict]
) -> Path:
    """Simpan koreksi jarak ke sidecar JSON (kalibrasi YAML tidak diubah)."""
    path = range_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kalibrasi": name,
        "baseline_corrected": float(baseline_corrected),
        "delta_px": float(delta_px),
        "satuan": units,
        "samples": samples,
        "rumus": "Z = f * B' / (d + delta_px)",
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    return path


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
        focus_node = storage.getNode("focus_value")
        focus_value = None
        if not focus_node.empty():
            try:
                focus_value = int(round(focus_node.real()))
            except Exception:
                focus_value = None
    finally:
        storage.release()

    size = data["image_size"].reshape(-1)
    if size.size < 2:
        raise CalibrationError(f"{path.name}: image_size tidak lengkap")

    calib = StereoCalibration(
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
        focus_value=focus_value,
    )
    load_range_correction(calib)
    return calib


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
