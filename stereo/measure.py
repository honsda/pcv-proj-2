"""Pengukuran ukuran sebenarnya (cm) dari citra stereo yang sudah direktifikasi.

Dua jenis pengukuran yang dibutuhkan proyek:

1. **Subjek** - tinggi orang. Segmentasi memakai background subtraction
   (``cv2.createBackgroundSubtractorMOG2``) dari beberapa detik pertama video
   yang berisi ruangan kosong. Tinggi piksel diubah ke cm memakai kedalaman
   subjek: ``h_cm = h_px * Z / fy``.
2. **Objek** - panjang/lebar/tinggi benda yang dipegang. Segmentasi memakai
   threshold HSV (warna objek dipilih lewat ``tools/pilih_warna.py``), lalu
   ``cv2.minAreaRect`` memberi dua sisi persegi panjang terkecil.
   ``s_cm = s_px * Z / f``.

Semua fungsi di sini bekerja pada citra **kiri hasil rektifikasi** dan
``DepthResult`` dari frame yang sama.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .calibration import StereoCalibration
from .depth import DepthResult

# --------------------------------------------------------------- struktur data
@dataclass
class SubjectMeasurement:
    """Hasil pengukuran satu orang pada satu frame."""

    bbox: tuple[int, int, int, int]          # x0, y0, x1, y1 (piksel kiri)
    height_px: float
    distance_cm: float                        # Z median badan
    height_cm: float
    area_px: int
    depth_px: int                             # jumlah piksel kedalaman valid
    depth_spread_cm: float = 0.0              # p10..p90 kedalaman badan

@dataclass
class ObjectMeasurement:
    """Hasil pengukuran satu objek pada satu frame."""

    bbox: tuple[int, int, int, int]
    rect: tuple[tuple[float, float], tuple[float, float], float]  # minAreaRect
    width_px: float
    height_px: float
    distance_cm: float
    width_cm: float
    height_cm: float
    area_px: int
    depth_px: int

@dataclass
class SegmentSummary:
    """Ringkasan satu segmen waktu (gabungan banyak frame)."""

    nama: str
    frame: int
    tinggi_cm: float | None = None
    tinggi_std_cm: float | None = None
    jarak_subjek_cm: float | None = None
    objek_panjang_cm: float | None = None
    objek_pendek_cm: float | None = None
    objek_panjang_std_cm: float | None = None
    objek_pendek_std_cm: float | None = None
    jarak_objek_cm: float | None = None
    valid_ratio: float = 0.0

    def as_dict(self) -> dict:
        return {
            key: (round(value, 2) if isinstance(value, float) else value)
            for key, value in self.__dict__.items()
        }

# ------------------------------------------------------------------ konversi
def pixel_to_cm(calib: StereoCalibration, z_units: float, pixels: float, axis: str = "x") -> float:
    """Ubah panjang piksel menjadi cm pada kedalaman tertentu.

    ``axis="x"`` memakai fokus horizontal (lebar), ``axis="y"`` vertikal (tinggi).
    """
    f = calib.focal if axis == "x" else calib.focal_y
    if f <= 0 or not np.isfinite(z_units) or z_units <= 0:
        return float("nan")
    return float(pixels * z_units / f) * calib.to_meters * 100.0

def _median_depth(
    result: DepthResult, mask: np.ndarray, rows: tuple[int, int] | None = None
) -> tuple[float | None, int, float]:
    """Median kedalaman (satuan kalibrasi) di dalam mask; opsional batasi baris."""
    valid = result.valid & mask
    if rows is not None:
        band = np.zeros_like(valid)
        y0, y1 = max(0, rows[0]), min(valid.shape[0], rows[1])
        band[y0:y1] = True
        valid &= band
    count = int(valid.sum())
    if count == 0:
        return None, 0, 0.0
    values = result.depth[valid]
    lo, hi = np.percentile(values, (10, 90))
    return float(np.median(values)), count, float(hi - lo)

# ------------------------------------------------------------- segmentasi orang
class BackgroundModel:
    """Background subtraction MOG2 untuk memisahkan orang dari latar.

    Pakai ``learn()`` untuk beberapa detik pertama video (ruangan kosong), lalu
    ``foreground()``. Model dibekukan setelah warm-up supaya orang yang berdiri
    diam tidak ikut dianggap latar.
    """

    def __init__(
        self,
        history: int = 300,
        var_threshold: float = 24.0,
        detect_shadows: bool = True,
        warmup_frames: int = 60,
    ):
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=int(history), varThreshold=float(var_threshold), detectShadows=detect_shadows
        )
        self.warmup_frames = max(1, int(warmup_frames))
        self.frames = 0

    def reset(self, history: int = 300, var_threshold: float = 24.0) -> None:
        """Lupakan latar yang sudah dipelajari (mis. ruangan berubah)."""
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=int(history), varThreshold=float(var_threshold), detectShadows=True
        )
        self.frames = 0

    @property
    def ready(self) -> bool:
        return self.frames >= self.warmup_frames

    def learn(self, frame_bgr: np.ndarray) -> None:
        rate = 0.2 if self.frames < self.warmup_frames else -1
        self.mog.apply(frame_bgr, learningRate=rate)
        self.frames += 1

    def foreground(self, frame_bgr: np.ndarray) -> np.ndarray:
        raw = self.mog.apply(frame_bgr, learningRate=0)
        # Bayangan diberi nilai 127; ambang 200 membuangnya.
        return ((raw > 200) * 255).astype(np.uint8)

def clean_mask(mask: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Bersihkan mask biner: buka-tutup morfologi + komponen terbesar."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    out = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=2)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((out > 0).astype(np.uint8), 8)
    if count <= 1:
        return np.zeros_like(mask)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == index) * 255).astype(np.uint8)

def robust_bbox(mask: np.ndarray, min_column_fraction: float = 0.5):
    """Kotak pembatas yang tahan terhadap benda pendek menempel di samping badan.

    Kolom yang tingginya kurang dari ``min_column_fraction`` x kolom tertinggi
    (misalnya kursi di samping orang) diabaikan.
    """
    cols = np.nonzero(mask.any(axis=0))[0]
    if cols.size == 0:
        return None
    heights = (mask > 0).sum(axis=0)
    keep = cols[heights[cols] >= max(1, heights[cols].max() * min_column_fraction)]
    if keep.size == 0:
        keep = cols
    tops, bottoms = [], []
    binary = mask > 0
    for x in keep:
        rows = np.nonzero(binary[:, x])[0]
        if rows.size:
            tops.append(int(rows[0]))
            bottoms.append(int(rows[-1]))
    if not tops:
        return None
    return int(keep.min()), int(min(tops)), int(keep.max()) + 1, int(max(bottoms)) + 1

def _trim_floor_shadow(
    mask: np.ndarray,
    result: DepthResult,
    z_units: float,
    max_fraction: float = 0.25,
    z_tolerance: float = 0.10,
    min_valid: float = 0.25,
) -> np.ndarray:
    """Potong baris bawah yang hanya bayangan/lantai, bukan tubuh.

    Bayangan di lantai (atau pantulan di lantai mengkilap) ikut terdeteksi
    sebagai foreground dan membuat kotak subjek turun melewati kaki. Baris
    bayangan umumnya tidak punya disparity valid atau berada lebih jauh dari
    subjek (``Z > z_subjek + 10%``), jadi baris seperti itu dibuang dari bawah.
    Hanya ``max_fraction`` bawah kotak yang diperiksa agar kaki yang sah tidak
    ikut terpotong.
    """
    ys, _ = np.nonzero(mask)
    if ys.size == 0:
        return mask
    y_top, y_bottom = int(ys.min()), int(ys.max()) + 1
    window = max(1, int((y_bottom - y_top) * max_fraction))

    bottom = y_bottom
    for _ in range(window):
        row = bottom - 1
        if row <= y_top:
            break
        band = mask[row] > 0
        count = int(band.sum())
        if count == 0:
            bottom = row
            continue
        valid = result.valid[row] & band
        if valid.sum() < count * min_valid:
            bottom = row
            continue
        row_z = float(np.median(result.depth[row][valid]))
        if row_z > z_units * (1.0 + z_tolerance):
            bottom = row
            continue
        break

    trimmed = mask.copy()
    trimmed[bottom:] = 0
    return trimmed

def measure_subject(
    frame_bgr: np.ndarray,
    result: DepthResult,
    calib: StereoCalibration,
    background: BackgroundModel | None = None,
    min_area_fraction: float = 0.01,
    torso_band: tuple[float, float] = (0.15, 0.75),
) -> SubjectMeasurement | None:
    """Ukur tinggi orang pada satu frame (``None`` bila tidak ada orang)."""
    if background is not None:
        mask = clean_mask(background.foreground(frame_bgr))
    else:
        mask = clean_mask(_person_fallback_mask(frame_bgr))

    area = int((mask > 0).sum())
    if area < frame_bgr.shape[0] * frame_bgr.shape[1] * min_area_fraction:
        return None

    box = robust_bbox(mask)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    height_px = float(y1 - y0)
    if height_px < 10:
        return None

    band = (int(y0 + height_px * torso_band[0]), int(y0 + height_px * torso_band[1]))
    z, count, spread = _median_depth(result, mask > 0, rows=band)
    if z is None:
        z, count, spread = _median_depth(result, mask > 0)
    if z is None:
        return None

    # Buang bayangan lantai di bawah kaki, lalu hitung ulang kotak & kedalaman.
    trimmed = _trim_floor_shadow(mask, result, z)
    box = robust_bbox(trimmed) or box
    x0, y0, x1, y1 = box
    height_px = float(y1 - y0)
    if height_px < 10:
        return None
    band = (int(y0 + height_px * torso_band[0]), int(y0 + height_px * torso_band[1]))
    z, count, spread = _median_depth(result, mask > 0, rows=band)
    if z is None:
        z, count, spread = _median_depth(result, mask > 0)
    if z is None:
        return None

    return SubjectMeasurement(
        bbox=box,
        height_px=height_px,
        distance_cm=z * calib.to_meters * 100.0,
        height_cm=pixel_to_cm(calib, z, height_px, axis="y"),
        area_px=area,
        depth_px=count,
        depth_spread_cm=spread * calib.to_meters * 100.0,
    )

def _person_fallback_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Cadangan tanpa background: deteksi tepi + tutup morfologi (kasar)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=3)

# ------------------------------------------------------------------ objek HSV
def load_hsv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Baca batas HSV dari JSON (``{"h_min": .., "h_max": .., ...}``)."""
    data = json.loads(Path(path).read_text("utf-8"))
    lower = np.array([data["h_min"], data["s_min"], data["v_min"]], np.uint8)
    upper = np.array([data["h_max"], data["s_max"], data["v_max"]], np.uint8)
    return lower, upper

def save_hsv(path: str | Path, lower: np.ndarray, upper: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "h_min": int(lower[0]), "h_max": int(upper[0]),
        "s_min": int(lower[1]), "s_max": int(upper[1]),
        "v_min": int(lower[2]), "v_max": int(upper[2]),
    }
    path.write_text(json.dumps(payload, indent=2), "utf-8")
    return path

def hsv_mask(frame_bgr: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    return clean_mask(mask, kernel=7)

def measure_object(
    frame_bgr: np.ndarray,
    result: DepthResult,
    calib: StereoCalibration,
    lower: np.ndarray,
    upper: np.ndarray,
    min_area_fraction: float = 0.002,
) -> ObjectMeasurement | None:
    """Ukur dua sisi utama objek (persegi panjang terkecil) pada satu frame."""
    mask = hsv_mask(frame_bgr, lower, upper)
    area = int((mask > 0).sum())
    if area < frame_bgr.shape[0] * frame_bgr.shape[1] * min_area_fraction:
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 50:
        return None

    (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
    inside = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(inside, [contour], -1, 255, -1)
    z, count, _ = _median_depth(result, inside > 0)
    if z is None:
        return None

    x, y, bw, bh = cv2.boundingRect(contour)
    return ObjectMeasurement(
        bbox=(x, y, x + bw, y + bh),
        rect=((float(cx), float(cy)), (float(w), float(h)), float(angle)),
        width_px=float(w),
        height_px=float(h),
        distance_cm=z * calib.to_meters * 100.0,
        width_cm=pixel_to_cm(calib, z, w, axis="x"),
        height_cm=pixel_to_cm(calib, z, h, axis="x"),
        area_px=area,
        depth_px=count,
    )

# ------------------------------------------------------------------ ringkasan
def summarize(
    nama: str,
    frames: int,
    subjects: list[SubjectMeasurement],
    objects: list[ObjectMeasurement],
    valid_ratios: list[float],
) -> SegmentSummary:
    """Gabungkan banyak frame satu segmen menjadi satu angka (median)."""
    summary = SegmentSummary(nama=nama, frame=frames)
    if valid_ratios:
        summary.valid_ratio = float(np.mean(valid_ratios))

    if subjects:
        heights = np.array([m.height_cm for m in subjects], float)
        dists = np.array([m.distance_cm for m in subjects], float)
        summary.tinggi_cm = float(np.median(heights))
        summary.tinggi_std_cm = float(np.std(heights))
        summary.jarak_subjek_cm = float(np.median(dists))

    if objects:
        long_side = np.array([max(m.width_cm, m.height_cm) for m in objects], float)
        short_side = np.array([min(m.width_cm, m.height_cm) for m in objects], float)
        dists = np.array([m.distance_cm for m in objects], float)
        summary.objek_panjang_cm = float(np.median(long_side))
        summary.objek_pendek_cm = float(np.median(short_side))
        summary.objek_panjang_std_cm = float(np.std(long_side))
        summary.objek_pendek_std_cm = float(np.std(short_side))
        summary.jarak_objek_cm = float(np.median(dists))
    return summary

# ------------------------------------------------------------------- gambar
def draw_subject(frame: np.ndarray, m: SubjectMeasurement, calib: StereoCalibration) -> None:
    x0, y0, x1, y1 = m.bbox
    cv2.rectangle(frame, (x0, y0), (x1, y1), (80, 220, 130), 2)
    cv2.line(frame, (x0, y0), (x1, y0), (80, 220, 130), 1)
    label = f"{m.height_cm:.1f} cm  ({m.distance_cm:.0f} cm dari kamera)"
    _tag(frame, label, (x0, max(14, y0 - 8)), (80, 220, 130))

def draw_object(frame: np.ndarray, m: ObjectMeasurement, calib: StereoCalibration) -> None:
    box = cv2.boxPoints(m.rect).astype(np.int32)
    cv2.drawContours(frame, [box], 0, (70, 220, 235), 2)
    label = f"{m.width_cm:.1f} x {m.height_cm:.1f} cm  (Z {m.distance_cm:.0f} cm)"
    x, y, _, _ = m.bbox
    _tag(frame, label, (x, max(14, y - 8)), (70, 220, 235))

def _tag(frame: np.ndarray, text: str, org: tuple[int, int], color) -> None:
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x, y = org
    cv2.rectangle(frame, (x - 3, y - size[1] - 3), (x + size[0] + 3, y + 3), (25, 27, 31), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
