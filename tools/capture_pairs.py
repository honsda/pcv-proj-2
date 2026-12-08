"""Ambil pasangan gambar chessboard untuk kalibrasi stereo.

Alat ini membuka dua kamera (atau satu kamera/video yang berisi kiri|kanan),
menampilkan deteksi chessboard, lalu menyimpan pasangan gambar saat Anda
menekan tombol. Nama file kiri & kanan selalu sama agar
``tools/calibrate_stereo.py`` bisa memasangkannya.

Contoh:
    # dua kamera USB
    python tools/capture_pairs.py --left 0 --right 1 --out data

    # satu kamera stereo (gambar kiri|kanan dalam satu frame)
    python tools/capture_pairs.py --sbs 0 --out data

    # dari video stereo yang sudah direkam
    python tools/capture_pairs.py --sbs video_stereo.mp4 --out data --frames 300

Tombol:
    s / spasi   simpan pasangan (hanya jika chessboard terdeteksi di keduanya)
    q / Esc     keluar
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.sources import (  # noqa: E402
    PairSource,
    SourceError,
    SplitSource,
    Stream,
    parse_focus,
)

WINDOW = "Capture chessboard - stereo"

# Papan yang terlalu kecil di frame membuat fokus & distorsi tidak terikat (fx
# bisa meleset 30-50%), sehingga baseline hasil kalibrasi jadi miring. Ukuran
# papan diukur sebagai lebar sudut terluar dibanding lebar frame.
MIN_COVERAGE = 0.20
GOOD_COVERAGE = 0.35


def coverage(corners, pattern: tuple[int, int], width: int) -> float:
    """Lebar papan (piksel) / lebar frame."""
    cols, rows = pattern
    grid = np.asarray(corners, np.float32).reshape(rows, cols, 2)
    span = np.linalg.norm(grid[0, -1] - grid[0, 0])
    return float(span / max(width, 1))


def detect(gray: np.ndarray, pattern: tuple[int, int]):
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = 0
        if hasattr(cv2, "CALIB_CB_EXHAUSTIVE"):
            flags |= cv2.CALIB_CB_EXHAUSTIVE
        if hasattr(cv2, "CALIB_CB_ACCURACY"):
            flags |= cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
        if found:
            return corners
    found, corners = cv2.findChessboardCorners(
        gray,
        pattern,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    return corners if found else None


def next_index(left_dir: Path, prefix: str) -> int:
    existing = list(left_dir.glob(f"{prefix}_*.png"))
    highest = 0
    for path in existing:
        tail = path.stem.removeprefix(f"{prefix}_")
        if tail.isdigit():
            highest = max(highest, int(tail))
    return highest + 1


def add_label(image: np.ndarray, text: str, color) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (25, 27, 31), -1)
    cv2.putText(
        out,
        text,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        1,
        cv2.LINE_AA,
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ambil pasangan gambar chessboard untuk kalibrasi stereo.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--left", help="kamera kiri (index atau nama)")
    parser.add_argument("--right", help="kamera kanan (index atau nama)")
    parser.add_argument("--sbs", help="satu kamera/video berisi kiri|kanan")
    parser.add_argument("--layout", choices=("h", "v"), default="h")
    parser.add_argument("--pattern", nargs=2, type=int, default=(8, 6), metavar=("COLS", "ROWS"),
                        help="jumlah sudut DALAM chessboard (default: 8 6 = papan 9x7 kotak)")
    parser.add_argument("--out", default="data", help="folder keluaran (default: data)")
    parser.add_argument("--prefix", default="pair", help="awalan nama file (default: pair)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fokus", type=parse_focus, default="lock",
                        help="auto (biarkan autofokus), lock (autofokus lalu dikunci, "
                             "default), atau angka fokus manual")
    parser.add_argument("--frames", type=int, default=0, help="berhenti setelah N frame (0 = terus)")
    parser.add_argument("--min-coverage", type=float, default=MIN_COVERAGE,
                        metavar="0-1",
                        help=f"cakupan minimum papan sebagai fraksi lebar frame "
                             f"(default: {MIN_COVERAGE:.2f}); turunkan mis. 0.15 untuk "
                             "papan 25 mm di 1,5 m")
    parser.add_argument("--no-check", action="store_true",
                        help="izinkan simpan walau chessboard tidak terdeteksi / terlalu kecil")
    args = parser.parse_args()

    if args.sbs and (args.left or args.right):
        raise SystemExit("--sbs tidak bisa digabung dengan --left/--right")
    if not args.sbs and not (args.left and args.right):
        raise SystemExit(
            "Gunakan --left 0 --right 1 untuk dua kamera, "
            "atau --sbs 0 untuk satu kamera stereo."
        )
    if not 0.0 <= args.min_coverage <= 1.0:
        parser.error("--min-coverage harus antara 0 dan 1 (mis. 0.15)")
    min_coverage = args.min_coverage

    try:
        focus = args.fokus
        if args.sbs:
            source = SplitSource(
                Stream(args.sbs, args.width, args.height, args.fps, loop=False, focus=focus),
                args.layout,
            )
        else:
            source = PairSource(
                Stream(args.left, args.width, args.height, args.fps, loop=False, focus=focus),
                Stream(args.right, args.width, args.height, args.fps, loop=False, focus=focus),
            )
    except SourceError as exc:
        raise SystemExit(str(exc)) from exc

    out = Path(args.out)
    left_dir = out / "left"
    right_dir = out / "right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    # Catat fokus yang dipakai. tools/calibrate_stereo.py menyalin nilainya ke
    # YAML, lalu main.py / rekam_video.py memakainya lagi supaya fokus saat
    # kalibrasi dan saat merekam benar-benar sama.
    if isinstance(args.fokus, int):
        # Nilai manual adalah yang diminta, bukan hasil baca driver yang bisa
        # berbeda karena pembulatan.
        focus_info = {"kiri": args.fokus, "kanan": args.fokus}
        if isinstance(source, SplitSource):
            focus_info = {"kamera": args.fokus}
    elif args.fokus == "auto":
        # Autofokus bisa melaporkan 0 sebagai placeholder; jangan sampai nilai
        # itu ikut tersimpan dan dipakai lagi sebagai fokus manual.
        focus_info = {"kiri": None, "kanan": None}
        if isinstance(source, SplitSource):
            focus_info = {"kamera": None}
    elif isinstance(source, PairSource):
        focus_info = {"kiri": source.left.focus_value, "kanan": source.right.focus_value}
    elif isinstance(source, SplitSource):
        focus_info = {"kamera": source.stream.focus_value}
    else:
        focus_info = {}
    mode = "manual" if isinstance(args.fokus, int) else (args.fokus or "manual")
    focus_info["mode"] = mode
    focus_file = out / "focus.json"
    focus_file.write_text(json.dumps(focus_info, indent=2) + "\n", encoding="utf-8")
    index = next_index(left_dir, args.prefix)
    pattern = (args.pattern[0], args.pattern[1])
    saved = 0
    frame_index = 0

    print(f"[info] sumber: {source.label}")
    print(f"[info] pola {pattern[0]}x{pattern[1]} sudut dalam")
    print(f"[info] simpan ke: {out.resolve()}")
    nilai_fokus = {
        k: v for k, v in focus_info.items() if k != "mode" and v is not None
    }
    print(f"[info] fokus: {focus_info['mode']} {nilai_fokus if nilai_fokus else ''}".rstrip())
    print("[info] s/spasi simpan, q/Esc keluar")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            pair = source.read()
            if pair is None:
                break
            left, right = pair
            frame_index += 1

            corners_l = detect(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), pattern)
            corners_r = detect(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), pattern)
            both = corners_l is not None and corners_r is not None

            cover_l = coverage(corners_l, pattern, left.shape[1]) if corners_l is not None else 0.0
            cover_r = coverage(corners_r, pattern, right.shape[1]) if corners_r is not None else 0.0
            cover = min(cover_l, cover_r)
            too_small = both and cover < min_coverage

            view_l = left.copy()
            view_r = right.copy()
            for view, corners in ((view_l, corners_l), (view_r, corners_r)):
                if corners is not None:
                    cv2.drawChessboardCorners(view, pattern, corners, True)

            if not both:
                status = "chessboard belum terdeteksi di kedua kamera"
                color = (80, 80, 230)
            elif too_small:
                status = f"papan {cover * 100:.0f}% frame - TERLALU KECIL, dekatkan"
                color = (60, 170, 250)
            elif cover < GOOD_COVERAGE:
                status = f"OK - papan {cover * 100:.0f}% frame, siap simpan"
                color = (80, 220, 130)
            else:
                status = f"OK - papan {cover * 100:.0f}% frame (bagus)"
                color = (80, 220, 130)
            view_l = add_label(view_l, f"KIRI  |  {status}", color)
            view_r = add_label(view_r, f"KANAN |  {status}", color)
            canvas = np.hstack([view_l, view_r])
            cv2.putText(
                canvas,
                f"tersimpan: {saved}   frame: {frame_index}   "
                f"papan {cover * 100:.0f}% (min {min_coverage * 100:.0f}%)   s=simpan  q=keluar",
                (10, canvas.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key in (ord("s"), ord(" ")):
                if not both and not args.no_check:
                    print("[info] belum disimpan: chessboard harus terdeteksi di kiri & kanan")
                    continue
                if too_small and not args.no_check:
                    print(
                        f"[info] belum disimpan: papan hanya {cover * 100:.0f}% lebar frame "
                        f"(minimal {min_coverage * 100:.0f}%). Dekatkan papan / pakai kotak "
                        "yang lebih besar, kalau tidak fx & baseline tidak akan stabil."
                    )
                    continue
                stem = f"{args.prefix}_{index:04d}"
                cv2.imwrite(str(left_dir / f"{stem}.png"), left)
                cv2.imwrite(str(right_dir / f"{stem}.png"), right)
                print(f"[simpan] {left_dir / f'{stem}.png'} + {right_dir / f'{stem}.png'}")
                index += 1
                saved += 1

            if args.frames and frame_index >= args.frames:
                break

            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        source.release()
        cv2.destroyAllWindows()

    print(f"[hasil] {saved} pasangan tersimpan di {out.resolve()}")
    if nilai_fokus:
        print(f"[hasil] fokus dicatat di {focus_file.name}: {nilai_fokus}")
    if saved:
        print("Langkah berikutnya:")
        print(
            f"  python tools/calibrate_stereo.py --left-dir {left_dir} "
            f"--right-dir {right_dir} --pattern {pattern[0]} {pattern[1]} "
            f"--square-mm 25 --name kamera"
        )
        print(
            "  (nilai fokus dari focus.json otomatis ikut disimpan ke YAML, "
            "lalu dipakai lagi saat merekam)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
