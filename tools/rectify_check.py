"""Bukti rektifikasi: titik yang sama harus berada pada baris yang sama.

Mencocokkan fitur ORB pada citra kiri & kanan hasil rektifikasi, lalu
menghitung selisih vertikal (dy) tiap pasangan. Keluaran berupa gambar
pembanding dengan garis bantu horizontal + statistik dy.

Contoh:
    python tools/rectify_check.py --calib abrar --left kiri.png --right kanan.png
    python tools/rectify_check.py --calib abrar --sbs video.mp4 --frame 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.calibration import available_calibrations, load  # noqa: E402
from stereo.sources import SplitSource, Stream  # noqa: E402


def grab_pair(args):
    if args.sbs:
        source = SplitSource(Stream(args.sbs, loop=False), args.layout)
        grabbed = None
        try:
            for _ in range(args.frame + 1):
                pair = source.read()
                if pair is None:
                    break
                grabbed = pair
        finally:
            source.release()
        if grabbed is None:
            raise SystemExit("Tidak ada frame yang bisa dibaca")
        return grabbed

    if args.left and args.right:
        left = cv2.imread(args.left)
        right = cv2.imread(args.right)
        if left is None or right is None:
            raise SystemExit("Citra kiri/kanan tidak bisa dibaca")
        return left, right

    raise SystemExit("Gunakan --sbs, atau --left dan --right")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib", help="nama kalibrasi atau path YAML (default: terbaru)")
    parser.add_argument("--left")
    parser.add_argument("--right")
    parser.add_argument("--sbs", help="video/gambar kiri|kanan")
    parser.add_argument("--layout", choices=("h", "v"), default="h")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out", default="out/rectify_check.png")
    args = parser.parse_args()

    if args.calib:
        calib = load(args.calib)
    else:
        files = available_calibrations()
        if not files:
            raise SystemExit(
                "Belum ada kalibrasi di calib/. Jalankan tools/calibrate_stereo.py dulu."
            )
        calib = load(max(files, key=lambda path: path.stat().st_mtime))
    left_raw, right_raw = grab_pair(args)
    left, right = calib.rectify_pair(left_raw, right_raw)
    gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(4000)
    kp_l, des_l = orb.detectAndCompute(gray_l, None)
    kp_r, des_r = orb.detectAndCompute(gray_r, None)
    if des_l is None or des_r is None:
        raise SystemExit("Fitur ORB tidak ditemukan")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des_l, des_r, k=2)
    good = []
    for candidate in pairs:
        if len(candidate) < 2:
            continue
        first, second = candidate
        if first.distance < 0.75 * second.distance:
            good.append(first)

    points_l = np.float32([kp_l[m.queryIdx].pt for m in good])
    points_r = np.float32([kp_r[m.trainIdx].pt for m in good])
    dy = np.abs(points_l[:, 1] - points_r[:, 1])
    dx = points_l[:, 0] - points_r[:, 0]

    keep = (dx > 0) & (dx < calib.width * 0.5) & (dy < 5)
    points_l, points_r, dy, dx = points_l[keep], points_r[keep], dy[keep], dx[keep]

    if len(dy) == 0:
        raise SystemExit("Tidak ada pasangan fitur yang valid")

    print(f"Kalibrasi   : {calib.name}")
    print(f"Pasangan    : {len(dy)}")
    print(f"dy median   : {np.median(dy):.3f} px")
    print(f"dy rata-rata: {dy.mean():.3f} px")
    print(f"dy p95      : {np.percentile(dy, 95):.3f} px")
    print(f"dy maks     : {dy.max():.3f} px")
    print(f"disparitas  : median {np.median(dx):.1f} px")

    canvas = np.hstack([left, right])
    for y in range(20, canvas.shape[0], 40):
        cv2.line(canvas, (0, y), (canvas.shape[1], y), (60, 190, 200), 1, cv2.LINE_AA)
    rng = np.random.default_rng(0)
    for index in range(min(len(points_l), 150)):
        color = tuple(int(c) for c in rng.integers(60, 255, 3))
        pl = (int(points_l[index][0]), int(points_l[index][1]))
        pr = (int(points_r[index][0] + left.shape[1]), int(points_r[index][1]))
        cv2.circle(canvas, pl, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, pr, 3, color, -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (28, 30, 34), -1)
    cv2.putText(
        canvas,
        f"{calib.name}: {len(dy)} pasangan ORB, median |dy| = {np.median(dy):.3f} px",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (90, 220, 170),
        1,
        cv2.LINE_AA,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print(f"Gambar bukti: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
