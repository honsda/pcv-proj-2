"""Rekam video stereo untuk pengukuran subjek & objek.

Video ditulis sebagai satu frame berisi kiri|kanan (side by side) supaya satu
berkas cukup. Cara ini yang dipakai ``tools/ukur_video.py`` dan
``tools/capture_pairs.py``.

Contoh:
    # kamera stereo tunggal (satu frame sudah berisi kiri|kanan)
    python tools/rekam_video.py --sbs 0

    # dua kamera USB, digabung jadi satu video
    python tools/rekam_video.py --left 0 --right 1

    # mulai merekam otomatis, berhenti setelah 60 detik
    python tools/rekam_video.py --sbs 0 --auto --duration 60

Tombol:
    r           mulai / berhenti merekam
    q / Esc     keluar (file ditutup dengan rapi)
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.calibration import available_calibrations, load  # noqa: E402
from stereo.sources import (  # noqa: E402
    PairSource,
    SourceError,
    SplitSource,
    Stream,
    parse_focus,
)

WINDOW = "Rekam video stereo"
MAX_PREVIEW_W = 1280


def latest_focus() -> int | None:
    """Fokus yang tercatat di kalibrasi terbaru (kalau ada)."""
    files = available_calibrations()
    if not files:
        return None
    newest = max(files, key=lambda path: path.stat().st_mtime)
    try:
        return load(newest).focus_value
    except Exception:
        return None


def open_source(args):
    focus = getattr(args, "fokus", None)
    if focus is None:
        focus = latest_focus()
        if focus is not None:
            print(f"[info] memakai fokus dari kalibrasi: {focus}")
    if args.sbs is not None:
        spec = int(args.sbs) if str(args.sbs).isdigit() else args.sbs
        return SplitSource(
            Stream(spec, args.width, args.height, args.fps, loop=False, focus=focus),
            args.layout,
        )
    if args.left is not None and args.right is not None:
        left = int(args.left) if str(args.left).isdigit() else args.left
        right = int(args.right) if str(args.right).isdigit() else args.right
        return PairSource(
            Stream(left, args.width, args.height, args.fps, loop=False, focus=focus),
            Stream(right, args.width, args.height, args.fps, loop=False, focus=focus),
        )
    raise SystemExit(
        "Gunakan --sbs 0 untuk kamera stereo tunggal, "
        "atau --left 0 --right 1 untuk dua kamera."
    )


def fit_preview(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= MAX_PREVIEW_W:
        return image
    scale = MAX_PREVIEW_W / w
    return cv2.resize(image, (MAX_PREVIEW_W, int(h * scale)), interpolation=cv2.INTER_AREA)


def label(image: np.ndarray, text: str, color=(240, 240, 240)) -> np.ndarray:
    cv2.rectangle(image, (0, 0), (image.shape[1], 30), (25, 27, 31), -1)
    cv2.putText(image, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return image


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rekam video stereo (kiri|kanan) untuk pengukuran.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--sbs", help="kamera stereo berisi kiri|kanan")
    parser.add_argument("--left", help="kamera kiri")
    parser.add_argument("--right", help="kamera kanan")
    parser.add_argument("--layout", choices=("h", "v"), default="h")
    parser.add_argument("--out", default=None, help="path video (default: video/rekaman_<waktu>.mp4)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fokus", type=parse_focus, default=None,
                        help="auto (biarkan autofokus), lock (autofokus lalu dikunci), "
                             "atau angka fokus manual (default: nilai dari kalibrasi)")
    parser.add_argument("--duration", type=float, default=0.0, help="berhenti otomatis setelah N detik")
    parser.add_argument("--auto", action="store_true", help="langsung merekam")
    parser.add_argument("--no-gui", action="store_true", help="rekam tanpa jendela (butuh --duration)")
    args = parser.parse_args()

    try:
        source = open_source(args)
    except SourceError as exc:
        raise SystemExit(str(exc)) from exc

    out_path = Path(
        args.out
        or Path("video") / f"rekaman_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    recording = args.auto or args.no_gui
    started = time.perf_counter()
    recorded = 0
    frames = 0

    if args.no_gui and args.duration <= 0:
        raise SystemExit("--no-gui butuh --duration")

    def open_writer(sample: np.ndarray) -> cv2.VideoWriter:
        h, w = sample.shape[:2]
        handle = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (w, h)
        )
        if not handle.isOpened():
            raise SystemExit(f"Tidak bisa menulis video ke {out_path}")
        return handle

    print(f"[info] sumber: {source.label}")
    print(f"[info] keluaran: {out_path.resolve()}")
    print("[info] r mulai/berhenti, q keluar")

    if not args.no_gui:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            pair = source.read()
            if pair is None:
                print("[info] sumber habis")
                break
            left, right = pair
            if args.layout == "v" and args.sbs is not None:
                canvas = np.vstack([left, right])
            else:
                canvas = np.hstack([left, right])

            if recording:
                if writer is None:
                    writer = open_writer(canvas)
                    started = time.perf_counter()
                    print("[rekam] mulai")
                writer.write(canvas)
                recorded += 1

            elapsed = time.perf_counter() - started
            frames += 1

            if args.duration > 0 and elapsed >= args.duration:
                print(f"[rekam] durasi {args.duration:.0f} detik tercapai")
                break

            if not args.no_gui:
                view = fit_preview(canvas.copy())
                if recording:
                    status = (
                        f"MEREKAM  {elapsed:5.1f} s  |  {recorded} frame  |  "
                        f"-> {out_path.name}"
                    )
                    color = (70, 90, 240)
                else:
                    status = f"SIAP  |  r mulai merekam  |  -> {out_path.name}"
                    color = (80, 220, 130)
                view = label(view, status, color)
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("r"):
                    if recording:
                        recording = False
                        print(f"[rekam] berhenti, {recorded} frame")
                    else:
                        recording = True
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    except KeyboardInterrupt:
        print("\n[info] dihentikan pengguna")
    finally:
        source.release()
        if writer is not None:
            writer.release()
        if not args.no_gui:
            cv2.destroyAllWindows()

    if recorded == 0:
        print("[error] tidak ada frame yang direkam")
        return 1
    print(f"[hasil] {recorded} frame ({recorded / max(args.fps, 1):.1f} detik) -> {out_path}")
    print("[info] lanjut: python tools/pilih_warna.py " + str(out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
