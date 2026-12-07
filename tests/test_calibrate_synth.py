"""Kalibrasi ujung-ke-ujung pada chessboard sintetis (tanpa kamera).

Tujuannya menjaga dua hal yang dulu sempat rusak:

1. urutan sudut chessboard konsisten antara kamera kiri dan kanan
   (``findChessboardCornersSB`` bisa memberi urutan terbalik 180 derajat),
2. penyaringan pasangan (``max_reproj``) benar-benar memakai pose hasil
   kalibrasi, bukan memproyeksikan grid di titik nol.

Dataset dibuat dengan memproyeksikan papan 9x7 kotak (8x6 sudut dalam, sisi
2,5 cm) memakai kalibrasi contoh ``calib/examples`` yang baseline-nya sudah
diketahui, lalu diproyeksikan balik lewat homografi. Kalau alur kalibrasi
benar, baseline hasil kalibrasi harus kembali ke baseline asli.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import calibrate_stereo  # noqa: E402
from stereo.calibration import load  # noqa: E402

CONTOH = ROOT / "calib" / "examples" / "stereo_calibration_abrar.yaml"
SQ_MM = 25.0
PATTERN = (8, 6)          # sudut dalam
KOTAK = (9, 7)            # kotak pada papan
MARGIN = 0.7              # quiet zone (satuan kotak)


def papan_template(ppm: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Citra papan + empat sudut luar papan (mm) untuk homografi."""
    cols, rows = KOTAK
    lebar = int((cols + 2 * MARGIN) * SQ_MM * ppm)
    tinggi = int((rows + 2 * MARGIN) * SQ_MM * ppm)
    tex = np.full((tinggi, lebar), 240, np.uint8)
    x0 = y0 = int(MARGIN * SQ_MM * ppm)
    sisi = int(SQ_MM * ppm)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                tex[y0 + r * sisi : y0 + (r + 1) * sisi,
                    x0 + c * sisi : x0 + (c + 1) * sisi] = 15
    tepi = np.float32([[0, 0], [lebar, 0], [lebar, tinggi], [0, tinggi]])
    dunia = np.float32([
        [-MARGIN * SQ_MM, -MARGIN * SQ_MM, 0],
        [(cols + MARGIN) * SQ_MM, -MARGIN * SQ_MM, 0],
        [(cols + MARGIN) * SQ_MM, (rows + MARGIN) * SQ_MM, 0],
        [-MARGIN * SQ_MM, (rows + MARGIN) * SQ_MM, 0],
    ])
    return tex, tepi, dunia


def buat_dataset(folder: Path, jumlah: int = 14, seed: int = 3) -> list[tuple[Path, Path]]:
    """Tulis ``jumlah`` pasangan gambar kiri/kanan papan yang dimiringkan."""
    calib = load(CONTOH)
    tex, tepi, dunia = papan_template()
    lebar, tinggi = calib.image_size
    kiri_dir, kanan_dir = folder / "left", folder / "right"
    kiri_dir.mkdir(parents=True)
    kanan_dir.mkdir(parents=True)

    rng = np.random.default_rng(seed)
    pasangan: list[tuple[Path, Path]] = []
    dibuat = 0
    while dibuat < jumlah:
        rvec = np.radians(rng.uniform(-28, 28, 3))
        tvec = np.float32([
            rng.uniform(-60, 60), rng.uniform(-45, 45), rng.uniform(480, 900)
        ])
        gambar: dict[str, np.ndarray] = {}
        for sisi, mtx, dist, R, T in (
            ("left", calib.mtx_left, calib.dist_left, np.eye(3), np.zeros(3)),
            ("right", calib.mtx_right, calib.dist_right, calib.R, calib.T),
        ):
            Rk = np.asarray(R, np.float64).reshape(3, 3)
            rv, _ = cv2.Rodrigues(Rk @ cv2.Rodrigues(rvec.reshape(3, 1))[0])
            tv = (Rk @ tvec.reshape(3, 1)
                  + np.asarray(T, np.float64).reshape(3, 1) * 1000.0).ravel()
            sudut, _ = cv2.projectPoints(dunia, rv, tv, mtx, dist)
            sudut = sudut.reshape(-1, 2).astype(np.float32)
            if sudut.min() < 6 or sudut[:, 0].max() > lebar - 6 or sudut[:, 1].max() > tinggi - 6:
                break
            H = cv2.getPerspectiveTransform(tepi, sudut)
            kanvas = cv2.warpPerspective(tex, H, (lebar, tinggi), borderValue=70)
            kanvas = cv2.GaussianBlur(kanvas, (3, 3), 0)
            kanvas = kanvas.astype(np.float32) + rng.normal(0, 3, kanvas.shape)
            gambar[sisi] = np.clip(kanvas, 0, 255).astype(np.uint8)
        else:
            kiri = kiri_dir / f"pair_{dibuat:04d}.png"
            kanan = kanan_dir / f"pair_{dibuat:04d}.png"
            cv2.imwrite(str(kiri), gambar["left"])
            cv2.imwrite(str(kanan), gambar["right"])
            pasangan.append((kiri, kanan))
            dibuat += 1
    return pasangan


def test_canonical_order_membalik_urutan_terbalik():
    """Urutan sudut yang terbalik 180 derajat harus dinormalkan."""
    cols, rows = PATTERN
    grid = np.array(
        [[c * 10.0, r * 10.0] for r in range(rows) for c in range(cols)], np.float32
    )
    normal = calibrate_stereo.canonical_order(grid, PATTERN)
    terbalik = calibrate_stereo.canonical_order(grid[::-1].copy(), PATTERN)
    assert np.allclose(normal, grid)
    assert np.allclose(terbalik, grid)


def test_find_corners_urutan_sama_untuk_kiri_dan_kanan(tmp_path):
    """Sudut papan yang sama harus terurut sama di kedua kamera."""
    pasangan = buat_dataset(tmp_path, jumlah=4)
    for kiri, kanan in pasangan:
        sudut_l, _ = calibrate_stereo.find_corners(
            cv2.imread(str(kiri), cv2.IMREAD_GRAYSCALE), PATTERN
        )
        sudut_r, _ = calibrate_stereo.find_corners(
            cv2.imread(str(kanan), cv2.IMREAD_GRAYSCALE), PATTERN
        )
        assert sudut_l is not None and sudut_r is not None
        # Selisih sepasang sudut yang sama harus kecil: hanya beda baris
        # beberapa piksel dan disparitas yang selalu positif. Kalau urutannya
        # terbalik, |dy| akan melompat ke puluhan piksel.
        selisih = sudut_l - sudut_r
        assert np.abs(selisih[:, 1]).max() < 12.0
        assert selisih[:, 0].min() > 0


def test_calibrate_memulihkan_baseline(tmp_path):
    """Kalibrasi sintetis harus mengembalikan baseline rig asli."""
    calib = load(CONTOH)
    pasangan = buat_dataset(tmp_path, jumlah=14)
    hasil = calibrate_stereo.calibrate(
        pasangan, PATTERN, SQ_MM, min_pairs=8, alpha=1.0, max_reproj=1.0
    )

    # tidak ada pasangan yang dibuang berlebihan
    assert hasil.used >= 12
    assert hasil.rms_stereo < 0.5
    # T dalam meter (grid memakai square_mm / 1000)
    baseline_cm = float(np.linalg.norm(hasil.T)) * 100.0
    assert baseline_cm == pytest.approx(calib.baseline * 100.0, rel=0.03)
    # R harus mendekati identitas: rig hanya bergeser sedikit
    assert np.allclose(hasil.R, np.eye(3), atol=0.05)
    # sisa baris epipolar kecil setelah rektifikasi
    assert hasil.epipolar_mean < 0.5