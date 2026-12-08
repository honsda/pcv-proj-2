"""Kalibrasi stereo dari pasangan gambar chessboard.

Alur:
  1. deteksi sudut chessboard di tiap pasangan gambar kiri/kanan
  2. kalibrasi intrinsik + distorsi tiap kamera (cv2.calibrateCamera)
  3. kalibrasi stereo: R, T, E, F (cv2.stereoCalibrate)
  4. rektifikasi: R1, R2, P1, P2, Q (cv2.stereoRectify)
  5. simpan YAML format OpenCV yang langsung dibaca main.py

Contoh:
    python tools/calibrate_stereo.py --left-dir data/left --right-dir data/right `
        --pattern 9 6 --square-mm 25 --name rig-lab

Setelah selesai:
    python main.py --check --calib rig-lab
    python main.py --calib rig-lab --left 0 --right 1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.calibration import (  # noqa: E402  (setelah sys.path diatur)
    MIN_VALID_AREA,
    rectify_area,
    select_alpha,
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class StereoResult:
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    E: np.ndarray
    F: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    image_size: tuple[int, int]
    rms_left: float
    rms_right: float
    rms_stereo: float
    epipolar_mean: float
    epipolar_max: float
    used: int
    alpha: float = 1.0
    fix_k3: bool = True
    valid_area: float = 1.0
    skipped: list[str] = field(default_factory=list)
    first_pair: tuple[Path, Path] | None = None


# --------------------------------------------------------------------- berkas
def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {directory}")
    files = sorted(
        path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise SystemExit(f"Tidak ada gambar di {directory}")
    return files


def pair_files(left_dir: Path, right_dir: Path) -> list[tuple[Path, Path]]:
    left = list_images(left_dir)
    right = list_images(right_dir)
    right_by_stem = {path.stem: path for path in right}
    common = sorted(set(path.stem for path in left) & set(right_by_stem))

    if common:
        return [(path, right_by_stem[path.stem]) for path in left if path.stem in right_by_stem]

    if len(left) != len(right):
        raise SystemExit(
            f"Nama file tidak cocok dan jumlahnya berbeda: {len(left)} kiri vs "
            f"{len(right)} kanan. Samakan nama (mis. left_01.png / right_01.png)."
        )
    print("[peringatan] nama file tidak sama; memasangkan berdasarkan urutan.")
    return list(zip(left, right))


# -------------------------------------------------------------------- deteksi
def canonical_order(corners: np.ndarray, pattern: tuple[int, int]) -> np.ndarray:
    """Samakan urutan sudut antar citra kiri/kanan.

    ``findChessboardCornersSB`` mengembalikan urutan yang bisa terbalik 180
    derajat tergantung citra, sedangkan ``findChessboardCorners`` selalu
    memulai dari sudut kiri-atas. Urutan yang berbeda antar kamera membuat
    ``stereoCalibrate`` gagal (RMS besar, baseline salah), jadi urutan
    dinormalkan: baris harus mengarah ke kanan dan kolom ke bawah.
    """
    cols, rows = pattern
    grid = corners.reshape(rows, cols, 2)
    arah_baris = grid[0, -1] - grid[0, 0]
    arah_kolom = grid[-1, 0] - grid[0, 0]
    if arah_baris[0] < 0 or arah_kolom[1] < 0:
        return corners[::-1].copy()
    return corners


def find_corners(gray: np.ndarray, pattern: tuple[int, int], use_sb: bool = True):
    flags_sb = 0
    if hasattr(cv2, "CALIB_CB_EXHAUSTIVE"):
        flags_sb |= cv2.CALIB_CB_EXHAUSTIVE
    if hasattr(cv2, "CALIB_CB_ACCURACY"):
        flags_sb |= cv2.CALIB_CB_ACCURACY

    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags_sb)
        if found:
            corners = corners.reshape(-1, 2).astype(np.float32)
            return canonical_order(corners, pattern), "SB"

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    found, corners = cv2.findChessboardCorners(
        gray,
        pattern,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        return None, None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    corners = corners.reshape(-1, 2).astype(np.float32)
    return canonical_order(corners, pattern), "klasik"


def draw_detection(left: np.ndarray, right: np.ndarray, pattern, corners_l, corners_r):
    left_view = left.copy()
    right_view = right.copy()
    cv2.drawChessboardCorners(left_view, pattern, corners_l.reshape(-1, 1, 2), True)
    cv2.drawChessboardCorners(right_view, pattern, corners_r.reshape(-1, 1, 2), True)
    return np.hstack([left_view, right_view])


# ---------------------------------------------------------------- matematika
def object_grid(pattern: tuple[int, int], square_size: float) -> np.ndarray:
    """Koordinat 3D sudut dalam satuan yang sama dengan ``square_size``.

    Alat ini memakai meter, sehingga translasi ``T`` langsung terbaca sebagai
    meter oleh ``stereo/calibration.py``.
    """
    cols, rows = pattern
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size
    return points


def rectify_points(points, K, D, R_rect, P):
    undistorted = cv2.undistortPoints(
        points.reshape(-1, 1, 2).astype(np.float32), K, D
    ).reshape(-1, 2)
    homogeneous = np.c_[undistorted, np.ones(len(undistorted))]
    projected = (P[:, :3] @ R_rect @ homogeneous.T).T
    return projected[:, :2] / projected[:, 2:3]


def epipolar_residual(img_l, img_r, result: StereoResult):
    left = rectify_points(img_l, result.K1, result.D1, result.R1, result.P1)
    right = rectify_points(img_r, result.K2, result.D2, result.R2, result.P2)
    dy = np.abs(left[:, 1] - right[:, 1])
    return float(dy.mean()), float(dy.max()), float(np.median(dy))


# ------------------------------------------------------------------- kalibrasi
def calibrate(
    pairs: list[tuple[Path, Path]],
    pattern: tuple[int, int],
    square_mm: float,
    min_pairs: int = 8,
    alpha: float = 1.0,
    max_reproj: float = 1.0,
    fix_k3: bool = True,
) -> StereoResult:
    cols, rows = pattern
    # Simpan koordinat dalam meter agar satuan YAML tidak ambigu.
    grid = object_grid(pattern, square_mm / 1000.0)

    object_points = []
    left_points = []
    right_points = []
    skipped: list[str] = []
    first_pair = None

    for index, (left_path, right_path) in enumerate(pairs, start=1):
        left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            skipped.append(f"{left_path.name}: gagal dibaca")
            continue
        if left.shape != right.shape:
            skipped.append(
                f"{left_path.name}: ukuran kiri {left.shape[::-1]} != kanan {right.shape[::-1]}"
            )
            continue

        corners_l, method_l = find_corners(left, pattern)
        corners_r, method_r = find_corners(right, pattern)
        if corners_l is None or corners_r is None:
            missing = "kiri" if corners_l is None else "kanan"
            skipped.append(f"{left_path.stem}: sudut tidak ditemukan di {missing}")
            print(f"  [{index:02d}] {left_path.stem}: GAGAL ({missing})")
            continue

        object_points.append(grid.copy())
        left_points.append(corners_l)
        right_points.append(corners_r)
        if first_pair is None:
            first_pair = (left_path, right_path)
        print(
            f"  [{index:02d}] {left_path.stem}: OK ({method_l}/{method_r}), "
            f"{len(corners_l)} sudut"
        )

    if len(object_points) < min_pairs:
        raise SystemExit(
            f"Hanya {len(object_points)} pasangan valid, minimal {min_pairs}. "
            f"Periksa pola ({cols}x{rows} sudut dalam), pencahayaan, dan fokus."
        )

    width, height = cv2.imread(str(first_pair[0])).shape[1::-1]
    size = (width, height)
    print(f"\n[info] {len(object_points)} pasangan dipakai, resolusi {width}x{height}")

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    # k3 dibiarkan bebas bisa overfit (k3 ~ 1) dan membuat stereoRectify
    # memperkecil citra drastis -> mayoritas frame jadi hitam dan disparity
    # kosong. Seperti repo pembanding, k3 dipatok 0 secara default.
    mono_flags = cv2.CALIB_FIX_K3 if fix_k3 else 0

    # Buang pasangan dengan error reproyeksi besar, lalu kalibrasi ulang.
    keep = list(range(len(object_points)))
    while True:
        objects = [object_points[i] for i in keep]
        lefts = [left_points[i] for i in keep]
        rights = [right_points[i] for i in keep]
        rms_left, K1, D1, rvecs_l, tvecs_l = cv2.calibrateCamera(
            objects, lefts, size, None, None, criteria=criteria, flags=mono_flags
        )
        rms_right, K2, D2, rvecs_r, tvecs_r = cv2.calibrateCamera(
            objects, rights, size, None, None, criteria=criteria, flags=mono_flags
        )
        if max_reproj <= 0 or len(keep) <= min_pairs:
            break
        # Error per pasangan: proyeksikan grid dengan pose (rvec, tvec) hasil
        # kalibrasi kamera masing-masing, lalu bandingkan dengan sudut terdeteksi.
        errors = []
        for index, grid, pts_l, pts_r, rv_l, tv_l, rv_r, tv_r in zip(
            keep, objects, lefts, rights, rvecs_l, tvecs_l, rvecs_r, tvecs_r
        ):
            worst = 0.0
            for K, D, pts, rvec, tvec in (
                (K1, D1, pts_l, rv_l, tv_l),
                (K2, D2, pts_r, rv_r, tv_r),
            ):
                projected, _ = cv2.projectPoints(grid, rvec, tvec, K, D)
                residual = np.linalg.norm(
                    projected.reshape(-1, 2) - pts, axis=1
                ).mean()
                worst = max(worst, float(residual))
            errors.append((worst, index))
        worst_error, worst_index = max(errors)
        if worst_error <= max_reproj:
            break
        skipped.append(
            f"{pairs[worst_index][0].stem}: error reproyeksi {worst_error:.2f} px "
            f"> {max_reproj} px"
        )
        print(f"[info] buang {pairs[worst_index][0].stem} (error {worst_error:.2f} px)")
        keep.remove(worst_index)

    print(f"[info] {len(keep)} pasangan dipakai setelah penyaringan")
    print(f"[info] RMS intrinsik kiri : {rms_left:.3f} px")
    print(f"[info] RMS intrinsik kanan: {rms_right:.3f} px")

    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objects,
        lefts,
        rights,
        K1,
        D1,
        K2,
        D2,
        size,
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=criteria,
    )
    print(f"[info] RMS stereo         : {rms_stereo:.3f} px")

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1,
        D1,
        K2,
        D2,
        size,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=alpha,
    )
    alpha_used = float(alpha)
    valid_area = rectify_area(K1, D1, K2, D2, R1, R2, P1, P2, size)

    # Baseline yang miring membuat stereoRectify memperkecil/mencerminkan citra
    # (fokus negatif). Kalau begitu, alpha diturunkan otomatis.
    if P1[0, 0] <= 0 or valid_area < MIN_VALID_AREA:
        alpha_baru, rect = select_alpha(K1, D1, K2, D2, size, R, T)
        if rect is not None:
            print(
                f"[info] alpha {alpha_used:.2f} menghasilkan fokus {P1[0, 0]:.1f} px "
                f"dengan area {valid_area * 100:.1f}% -> pakai alpha {alpha_baru:.2f}"
            )
            R1, R2, P1, P2, Q = rect
            alpha_used = alpha_baru
            valid_area = rectify_area(K1, D1, K2, D2, R1, R2, P1, P2, size)

    print(f"[info] area valid rektifikasi: {valid_area * 100:.1f}% piksel (alpha {alpha_used:.2f})")

    result = StereoResult(
        K1=np.asarray(K1, np.float64),
        D1=np.asarray(D1, np.float64).reshape(1, -1),
        K2=np.asarray(K2, np.float64),
        D2=np.asarray(D2, np.float64).reshape(1, -1),
        R=np.asarray(R, np.float64),
        T=np.asarray(T, np.float64).reshape(3, 1),
        E=np.asarray(E, np.float64),
        F=np.asarray(F, np.float64),
        R1=np.asarray(R1, np.float64),
        R2=np.asarray(R2, np.float64),
        P1=np.asarray(P1, np.float64),
        P2=np.asarray(P2, np.float64),
        Q=np.asarray(Q, np.float64),
        image_size=size,
        rms_left=float(rms_left),
        rms_right=float(rms_right),
        rms_stereo=float(rms_stereo),
        epipolar_mean=0.0,
        epipolar_max=0.0,
        used=len(keep),
        alpha=alpha_used,
        fix_k3=fix_k3,
        valid_area=valid_area,
        skipped=skipped,
        first_pair=first_pair,
    )
    mean_dy, max_dy, median_dy = epipolar_residual(
        np.vstack(lefts), np.vstack(rights), result
    )
    result.epipolar_mean = mean_dy
    result.epipolar_max = max_dy
    print(f"[info] sisa |dy| rektifikasi: rata-rata {mean_dy:.3f} px, "
          f"median {median_dy:.3f} px, maks {max_dy:.3f} px")
    return result


# ---------------------------------------------------------------------- tulis
def write_yaml(
    path: Path,
    result: StereoResult,
    pattern,
    square_mm: float,
    name: str,
    alpha: float = 1.0,
    focus_value: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    if not fs.isOpened():
        raise SystemExit(f"Tidak bisa menulis {path}")
    try:
        matrices = {
            "mtx_left": result.K1,
            "dist_left": result.D1,
            "mtx_right": result.K2,
            "dist_right": result.D2,
            "R": result.R,
            "T": result.T,
            "E": result.E,
            "F": result.F,
            "R1": result.R1,
            "R2": result.R2,
            "P1": result.P1,
            "P2": result.P2,
            "Q": result.Q,
            "image_size": np.array(
                [[result.image_size[0]], [result.image_size[1]]], np.float64
            ),
        }
        for key, value in matrices.items():
            fs.write(key, np.asarray(value, np.float64))
        fs.write("rms_left", float(result.rms_left))
        fs.write("rms_right", float(result.rms_right))
        fs.write("rms_stereo", float(result.rms_stereo))
        fs.write("pattern_cols", int(pattern[0]))
        fs.write("pattern_rows", int(pattern[1]))
        fs.write("square_mm", float(square_mm))
        fs.write("units", "m")  # koordinat objek & translasi ditulis dalam meter
        fs.write("nama", name)
        fs.write("alpha", float(result.alpha))
        fs.write("fix_k3", 1 if result.fix_k3 else 0)
        fs.write("valid_area", float(result.valid_area))
        fs.write("used_pairs", int(result.used))
        if focus_value is not None:
            fs.write("focus_value", int(focus_value))
    finally:
        fs.release()


def save_previews(out_dir: Path, result: StereoResult, pattern) -> None:
    if result.first_pair is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    left_raw = cv2.imread(str(result.first_pair[0]))
    right_raw = cv2.imread(str(result.first_pair[1]))
    if left_raw is None or right_raw is None:
        return

    corners_l, _ = find_corners(cv2.cvtColor(left_raw, cv2.COLOR_BGR2GRAY), pattern)
    corners_r, _ = find_corners(cv2.cvtColor(right_raw, cv2.COLOR_BGR2GRAY), pattern)
    if corners_l is not None and corners_r is not None:
        cv2.imwrite(
            str(out_dir / "deteksi_chessboard.png"),
            draw_detection(left_raw, right_raw, pattern, corners_l, corners_r),
        )

    map_l = cv2.initUndistortRectifyMap(
        result.K1, result.D1, result.R1, result.P1[:, :3], result.image_size, cv2.CV_32FC1
    )
    map_r = cv2.initUndistortRectifyMap(
        result.K2, result.D2, result.R2, result.P2[:, :3], result.image_size, cv2.CV_32FC1
    )
    left = cv2.remap(left_raw, *map_l, cv2.INTER_LINEAR)
    right = cv2.remap(right_raw, *map_r, cv2.INTER_LINEAR)
    canvas = np.hstack([left, right])
    for y in range(20, canvas.shape[0], 40):
        cv2.line(canvas, (0, y), (canvas.shape[1], y), (60, 200, 210), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "rectified_preview.png"), canvas)


# ------------------------------------------------------------------------ CLI
def slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_")
    return cleaned or "kamera"


def read_focus_file(path: Path) -> int | None:
    """Ambil satu nilai fokus dari ``focus.json`` hasil capture_pairs.py."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if str(data.get("mode", "")).lower() == "auto":
        # Fokus yang masih bergerak tidak boleh dipakai ulang.
        return None
    values = []
    for key in ("kiri", "kanan", "kamera"):
        value = data.get(key)
        if isinstance(value, (int, float)) and value >= 0:
            values.append(int(value))
    if not values:
        return None
    if len(set(values)) == 1:
        return values[0]
    # Kedua kamera sempat berhenti di nilai berbeda: pakai satu nilai tengah
    # supaya kalibrasi dan perekaman tetap memakai fokus yang sama.
    return int(round(sum(values) / len(values)))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Kalibrasi stereo dari pasangan gambar chessboard.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--left-dir", required=True, help="folder gambar kamera kiri")
    parser.add_argument("--right-dir", required=True, help="folder gambar kamera kanan")
    parser.add_argument(
        "--pattern", nargs=2, type=int, default=(8, 6), metavar=("COLS", "ROWS"),
        help="jumlah sudut DALAM chessboard (default: 8 6 = papan 9x7 kotak)",
    )
    parser.add_argument(
        "--square-mm", type=float, default=25.0,
        help="ukuran sisi kotak chessboard dalam mm (default: 25)",
    )
    parser.add_argument("--name", default="kamera", help="nama kalibrasi (default: kamera)")
    parser.add_argument("--out", default="calib", help="folder YAML keluaran")
    parser.add_argument(
        "--focus-file",
        default=None,
        help="focus.json hasil capture_pairs.py (default: <folder induk left-dir>/focus.json)",
    )
    parser.add_argument("--min-pairs", type=int, default=8)
    parser.add_argument(
        "--max-reproj", type=float, default=1.0,
        help="buang pasangan dengan error reproyeksi di atas N px (0 = jangan buang)",
    )
    parser.add_argument(
        "--alpha", type=float, default=1.0,
        help="alpha stereoRectify: 1 = tampak penuh (ada tepi hitam), 0 = crop",
    )
    parser.add_argument(
        "--fix-k3", action=argparse.BooleanOptionalAction, default=True,
        help="patok k3 = 0 saat kalibrasi intrinsik (default: aktif; --no-fix-k3 untuk membandingkan)",
    )
    parser.add_argument("--no-preview", action="store_true", help="jangan simpan pratinjau")
    args = parser.parse_args()

    pattern = (args.pattern[0], args.pattern[1])
    if pattern[0] < 2 or pattern[1] < 2:
        raise SystemExit("--pattern minimal 2 2")

    name = slug(args.name)
    print(f"[info] pola {pattern[0]}x{pattern[1]} sudut dalam, kotak {args.square_mm} mm")
    focus_path = (
        Path(args.focus_file)
        if args.focus_file
        else Path(args.left_dir).parent / "focus.json"
    )
    focus_value = read_focus_file(focus_path)
    if focus_value is not None:
        print(f"[info] fokus dari {focus_path}: {focus_value}")
    pairs = pair_files(Path(args.left_dir), Path(args.right_dir))
    print(f"[info] {len(pairs)} pasangan gambar ditemukan\n")

    result = calibrate(
        pairs,
        pattern,
        args.square_mm,
        args.min_pairs,
        alpha=args.alpha,
        max_reproj=args.max_reproj,
        fix_k3=args.fix_k3,
    )

    yaml_path = Path(args.out) / f"stereo_calibration_{name}.yaml"
    write_yaml(yaml_path, result, pattern, args.square_mm, name, focus_value=focus_value)
    print(f"\n[hasil] kalibrasi disimpan: {yaml_path.resolve()}")

    if not args.no_preview:
        preview_dir = Path("out") / "kalibrasi"
        save_previews(preview_dir, result, pattern)
        print(f"[hasil] pratinjau rektifikasi: {(preview_dir / 'rectified_preview.png').resolve()}")

    baseline_m = float(np.linalg.norm(result.T))
    print(
        f"[hasil] baseline {baseline_m * 100:.2f} cm, "
        f"f kiri {result.K1[0, 0]:.1f} px, f rektifikasi {result.P1[0, 0]:.1f} px "
        f"(rasio {result.P1[0, 0] / result.K1[0, 0]:.2f})"
    )

    if max(result.rms_left, result.rms_right) > 0.5:
        print(
            f"[peringatan] RMS intrinsik {result.rms_left:.2f} / {result.rms_right:.2f} px "
            "(idealnya < 0.5). Penyebab paling sering: papan terlalu kecil/jauh di "
            "frame (<20% lebar) sehingga fokus & distorsi tidak terikat dan fx bisa "
            "meleset puluhan persen. Ulangi ambil gambar dengan papan mengisi "
            "30-60% lebar frame."
        )
    if result.rms_stereo > 1.0:
        print("[peringatan] RMS stereo > 1 px. Sebaiknya ulangi ambil gambar "
              "(lebih variatif, lebih tajam, chessboard rata).")
    if result.valid_area < 0.7:
        print(
            f"[peringatan] area valid rektifikasi hanya {result.valid_area * 100:.1f}%. "
            "Disparitas akan hampir kosong; ambil ulang gambar kalibrasi dengan "
            "kemiringan papan lebih bervariasi (\u00b130-40\u00b0) dan sudut frame terisi."
        )
    if result.skipped:
        print(f"[info] {len(result.skipped)} pasangan dilewati:")
        for item in result.skipped[:10]:
            print(f"  - {item}")

    print("\nLangkah berikutnya:")
    print(f"  python main.py --check --calib {name}")
    print(f"  python tools/rectify_check.py --calib {name} --left data/left/pair_0001.png "
          f"--right data/right/pair_0001.png")
    print(f"  python tools/rekam_video.py --sbs 0 --out video/rekaman.mp4")
    print(f"  python tools/ukur_video.py --calib {name} --sbs video/rekaman.mp4 --bg-seconds 3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
