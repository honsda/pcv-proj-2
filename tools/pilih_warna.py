"""Pilih rentang warna HSV objek yang akan diukur.

Program membuka satu frame dari video/kamera, menampilkan mask HSV secara
langsung, dan menyimpan batas bawah/atas ke ``calib/warna_objek.json``.
Berkas itu dipakai ``tools/ukur_video.py --warna``.

Contoh:
    python tools/pilih_warna.py video/rekaman.mp4 --frame 300
    python tools/pilih_warna.py --sbs 0

Tombol:
    s       simpan rentang HSV
    q/Esc   keluar
Klik pada citra untuk mengambil warna di titik itu (rentang otomatis diisi).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.measure import hsv_mask, save_hsv  # noqa: E402
from stereo.sources import SourceError, SplitSource, Stream  # noqa: E402

WINDOW = "Pilih warna objek (HSV)"
DEFAULT_OUT = Path("calib") / "warna_objek.json"

# Batas awal: merah/kardus kecoklatan.
DEFAULT_RANGE = (0, 120, 70, 20, 255, 255)


def grab_frame(args) -> np.ndarray:
    if args.image:
        frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if frame is None:
            raise SystemExit(f"Gambar tidak bisa dibaca: {args.image}")
        return frame

    if not args.sbs:
        raise SystemExit("Gunakan --sbs video.mp4 (atau --sbs 0) atau --image foto.png")

    spec = int(args.sbs) if str(args.sbs).isdigit() else args.sbs
    source = SplitSource(Stream(spec, args.width, args.height, args.fps, loop=False), args.layout)
    frame = None
    try:
        for _ in range(args.frame + 1):
            pair = source.read()
            if pair is None:
                break
            frame = pair[0]
    finally:
        source.release()
    if frame is None:
        raise SystemExit("Tidak ada frame yang bisa dibaca")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pilih rentang warna HSV objek.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--sbs", help="video/kamera stereo berisi kiri|kanan")
    parser.add_argument("--image", help="satu citra (lebih cepat untuk eksperimen)")
    parser.add_argument("--layout", choices=("h", "v"), default="h")
    parser.add_argument("--frame", type=int, default=0, help="frame yang dipakai")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="berkas JSON keluaran")
    args = parser.parse_args()

    frame = grab_frame(args)
    state = {"range": list(DEFAULT_RANGE), "click": None}

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    for name, value, limit in (
        ("H min", DEFAULT_RANGE[0], 179),
        ("H max", DEFAULT_RANGE[3], 179),
        ("S min", DEFAULT_RANGE[1], 255),
        ("S max", DEFAULT_RANGE[4], 255),
        ("V min", DEFAULT_RANGE[2], 255),
        ("V max", DEFAULT_RANGE[5], 255),
    ):
        cv2.createTrackbar(name, WINDOW, value, limit, lambda _v: None)

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= y < frame.shape[0]:
            state["click"] = (x, y)

    cv2.setMouseCallback(WINDOW, on_mouse)
    print(f"[info] frame {frame.shape[1]}x{frame.shape[0]}, klik objek untuk ambil warna")
    print("[info] s simpan, q keluar")

    while True:
        lower = np.array(
            [
                cv2.getTrackbarPos("H min", WINDOW),
                cv2.getTrackbarPos("S min", WINDOW),
                cv2.getTrackbarPos("V min", WINDOW),
            ],
            np.uint8,
        )
        upper = np.array(
            [
                cv2.getTrackbarPos("H max", WINDOW),
                cv2.getTrackbarPos("S max", WINDOW),
                cv2.getTrackbarPos("V max", WINDOW),
            ],
            np.uint8,
        )

        if state["click"] is not None:
            x, y = state["click"]
            hsv = cv2.cvtColor(frame[y : y + 1, x : x + 1], cv2.COLOR_BGR2HSV)[0, 0]
            h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
            cv2.setTrackbarPos("H min", WINDOW, max(0, h - 8))
            cv2.setTrackbarPos("H max", WINDOW, min(179, h + 8))
            cv2.setTrackbarPos("S min", WINDOW, max(0, s - 60))
            cv2.setTrackbarPos("V min", WINDOW, max(0, v - 60))
            cv2.setTrackbarPos("S max", WINDOW, 255)
            cv2.setTrackbarPos("V max", WINDOW, 255)
            state["click"] = None
            continue

        mask = hsv_mask(frame, lower, upper)
        overlay = frame.copy()
        overlay[mask > 0] = (0, 0, 255)
        view = cv2.addWeighted(frame, 0.65, overlay, 0.35, 0)
        view[mask > 0] = frame[mask > 0] // 3 + np.array([0, 0, 160], np.uint8)

        coverage = float((mask > 0).mean() * 100)
        text = (
            f"H {lower[0]}-{upper[0]}  S {lower[1]}-{upper[1]}  V {lower[2]}-{upper[2]}"
            f"   |   cakupan {coverage:.1f}%   |   s simpan, q keluar"
        )
        cv2.rectangle(view, (0, 0), (view.shape[1], 26), (25, 27, 31), -1)
        cv2.putText(view, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("s"):
            path = save_hsv(args.out, lower, upper)
            print(f"[hasil] rentang HSV disimpan: {path.resolve()}")
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
