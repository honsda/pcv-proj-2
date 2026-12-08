"""Cari nilai fokus terbaik untuk kedua kamera pada jarak kerja.

Alat ini menyapu nilai ``CAP_PROP_FOCUS`` (0-1000 pada webcam UVC), mengukur
ketajaman tiap kamera, lalu menyarankan satu nilai yang dipakai untuk
kalibrasi **dan** perekaman. Fokus yang berubah di antara keduanya membuat
matriks ``K`` tidak berlaku lagi.

Contoh:
    # dua kamera, papan/subjek di jarak kerja (mis. 1,5-2,5 m)
    python tools/cek_fokus.py --left 0 --right 1

    # satu kamera stereo (kiri|kanan dalam satu frame)
    python tools/cek_fokus.py --sbs 0

    # tanpa jendela (hanya tabel di terminal)
    python tools/cek_fokus.py --left 0 --right 1 --no-gui

Tekan q / Esc untuk berhenti. Hasil juga disimpan ke ``out/fokus.csv``.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.sources import resolve_camera_index  # noqa: E402

WINDOW = "Cek fokus - stereo"


def open_cam(spec: int | str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    index = resolve_camera_index(spec)
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {spec} tidak bisa dibuka.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def grab(cap: cv2.VideoCapture, frames: int = 8) -> np.ndarray | None:
    frame = None
    for _ in range(max(frames, 1)):
        ok, value = cap.read()
        if ok:
            frame = value
    return frame


def sharpness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def board_info(frame: np.ndarray, pattern: tuple[int, int]) -> tuple[bool, float]:
    """Apakah papan terdeteksi, dan berapa persen lebar frame yang dipakainya."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners = None
    if hasattr(cv2, "findChessboardCornersSB"):
        found, points = cv2.findChessboardCornersSB(gray, pattern)
        if found:
            corners = points
    if corners is None:
        found, points = cv2.findChessboardCorners(
            gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if found:
            corners = points
    if corners is None:
        return False, 0.0
    points = corners.reshape(-1, 2)
    width = float(points[:, 0].max() - points[:, 0].min())
    return True, width / frame.shape[1]


def set_focus(caps, value: int, settle: float) -> None:
    for cap in caps:
        cap.set(cv2.CAP_PROP_FOCUS, int(value))
    time.sleep(max(settle, 0.0))


def read_focus(cap: cv2.VideoCapture) -> int | None:
    value = float(cap.get(cv2.CAP_PROP_FOCUS))
    return int(round(value)) if np.isfinite(value) and value >= 0 else None


def show(caps, frames, extra: str, enabled: bool) -> None:
    if not enabled:
        return
    tiles = []
    for frame in frames:
        if frame is None:
            continue
        view = frame.copy()
        cv2.putText(
            view, extra, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 220, 120), 2, cv2.LINE_AA
        )
        tiles.append(view)
    if not tiles:
        return
    cv2.imshow(WINDOW, np.hstack(tiles))
    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        raise KeyboardInterrupt


def sweep(caps, values, pattern, settle, frames_n, gui) -> list[dict]:
    rows = []
    for value in values:
        set_focus(caps, value, settle)
        frames = [grab(cap, frames_n) for cap in caps]
        if any(frame is None for frame in frames):
            continue
        scores = [sharpness(frame) for frame in frames]
        info = [board_info(frame, pattern) for frame in frames]
        boards = [found for found, _ in info]
        coverages = [coverage for _, coverage in info]
        rows.append(
            {
                "nilai": int(value),
                "skor": scores,
                "papan": boards,
                "cakupan": coverages,
            }
        )
        detail = "  ".join(
            f"{name} {score:8.1f}{'*' if board else ' '}{cov * 100:3.0f}%"
            for name, score, board, cov in zip(
                ("kiri", "kanan"), scores, boards, coverages
            )
        )
        print(f"  fokus {value:4d} | {detail}")
        show(caps, frames, f"fokus {value}", gui)
    return rows


def best_value(rows: list[dict]) -> tuple[int | None, list[float]]:
    """Nilai dengan ketajaman seimbang untuk semua kamera."""
    if not rows:
        return None, []
    count = len(rows[0]["skor"])
    peaks = [max(row["skor"][i] for row in rows) or 1.0 for i in range(count)]
    best, best_score = None, -1.0
    for row in rows:
        normalized = [row["skor"][i] / peaks[i] for i in range(count)]
        score = min(normalized)  # kamera paling lemah menentukan
        if score > best_score:
            best, best_score = row["nilai"], score
    return best, peaks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sapu nilai fokus kamera dan pilih yang paling tajam.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--left", help="kamera kiri (index atau nama)")
    parser.add_argument("--right", help="kamera kanan")
    parser.add_argument("--sbs", help="satu kamera berisi kiri|kanan (hanya untuk pratinjau)")
    parser.add_argument("--pattern", nargs=2, type=int, default=(8, 6), metavar=("COLS", "ROWS"),
                        help="jumlah sudut dalam chessboard (default: 8 6)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--tunggu", type=float, default=5.0,
                        help="detik untuk menaruh papan/subjek sebelum menyapu (default: 5)")
    parser.add_argument("--settle", type=float, default=0.35,
                        help="jeda setelah mengganti fokus (default: 0.35 s)")
    parser.add_argument("--langkah", type=int, default=50,
                        help="langkah sapuan kasar 0-1000 (default: 50)")
    parser.add_argument("--halus", type=int, default=10,
                        help="langkah penghalusan di sekitar puncak (default: 10)")
    parser.add_argument("--frames", type=int, default=8,
                        help="frame yang dibaca per nilai fokus (default: 8)")
    parser.add_argument("--no-gui", action="store_true", help="tanpa jendela pratinjau")
    args = parser.parse_args()

    if args.sbs:
        specs = [args.sbs]
        names = ["kamera"]
    elif args.left and args.right:
        specs = [args.left, args.right]
        names = ["kiri", "kanan"]
    else:
        raise SystemExit("Gunakan --left 0 --right 1 atau --sbs 0.")

    pattern = (args.pattern[0], args.pattern[1])
    caps = []
    try:
        for spec in specs:
            caps.append(open_cam(spec, args.width, args.height, args.fps))
    except SystemExit:
        for cap in caps:
            cap.release()
        raise

    gui = not args.no_gui
    if gui:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    try:
        af = [cap.get(cv2.CAP_PROP_AUTOFOCUS) for cap in caps]
        awal = [read_focus(cap) for cap in caps]
        print(f"[info] autofokus: {af}  nilai fokus awal: {awal}")
        print(f"[info] taruh papan/subjek di jarak kerja; mulai dalam {args.tunggu:.0f} detik ...")
        t0 = time.time()
        while time.time() - t0 < args.tunggu:
            frames = [grab(cap, 2) for cap in caps]
            if any(frame is not None for frame in frames):
                show(caps, frames, "siapkan papan / subjek", gui)

        for cap in caps:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

        coarse = list(range(0, 1001, max(args.langkah, 1)))
        print("\n[1/2] sapuan kasar")
        rows = sweep(caps, coarse, pattern, args.settle, args.frames, gui)
        peak, _ = best_value(rows)
        if peak is None:
            raise SystemExit("[error] tidak ada frame yang terbaca.")

        fine_step = max(args.halus, 1)
        fine = [value for value in range(peak - args.langkah, peak + args.langkah + 1, fine_step)
                if 0 <= value <= 1000]
        fine = sorted(set(fine) - set(coarse))
        if fine:
            print(f"\n[2/2] penghalusan di sekitar {peak}")
            rows += sweep(caps, fine, pattern, args.settle, args.frames, gui)
    except KeyboardInterrupt:
        print("\n[info] dihentikan pengguna")
        return 1
    finally:
        for cap in caps:
            cap.release()
        if gui:
            cv2.destroyAllWindows()

    rows.sort(key=lambda row: row["nilai"])
    peak, peaks = best_value(rows)
    if peak is None:
        return 1

    print("\n[hasil] nilai fokus per kamera (skor maksimum):")
    for name, score in zip(names, peaks):
        print(f"  {name:6s} {score:8.1f}")
    print(f"\n[hasil] nilai fokus yang seimbang untuk semua kamera: {peak}")
    print(f"[saran] python tools/capture_pairs.py --fokus {peak} ...")
    print("        (pakai nilai yang sama untuk kalibrasi dan merekam)")

    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "fokus.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["nilai_fokus"] + [f"ketajaman_{name}" for name in names]
                        + [f"papan_{name}" for name in names]
                        + [f"cakupan_{name}" for name in names])
        for row in rows:
            writer.writerow([row["nilai"]] + [f"{v:.2f}" for v in row["skor"]]
                            + [int(v) for v in row["papan"]]
                            + [f"{v:.3f}" for v in row["cakupan"]])
    print(f"[hasil] tabel lengkap: {csv_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
