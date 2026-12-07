"""Bukti rektifikasi: titik yang sama harus berada pada baris yang sama.

Mencocokkan fitur ORB pada citra kiri & kanan, sebelum dan sesudah
rektifikasi, lalu menghitung selisih vertikal (dy) tiap pasangan. Keluaran:
statistik dy "sebelum vs sesudah" + gambar bukti (citra mentah di atas,
citra rektifikasi di bawah) dengan garis bantu horizontal.

Contoh:
    python tools/rectify_check.py --calib kamera --left data/left/pair_0001.png ^
        --right data/right/pair_0001.png
    python tools/rectify_check.py --calib kamera --sbs video/rekaman.mp4 --frame 10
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


def match_features(left: np.ndarray, right: np.ndarray, max_dy: float = 5.0):
    """Cocokkan ORB kiri-kanan, kembalikan titik pasangan (setelah filter)."""
    orb = cv2.ORB_create(4000)
    kp_l, des_l = orb.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), None)
    kp_r, des_r = orb.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), None)
    if des_l is None or des_r is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for candidate in matcher.knnMatch(des_l, des_r, k=2):
        if len(candidate) < 2:
            continue
        first, second = candidate
        if first.distance < 0.75 * second.distance:
            good.append(first)
    if not good:
        return None

    points_l = np.float32([kp_l[m.queryIdx].pt for m in good])
    points_r = np.float32([kp_r[m.trainIdx].pt for m in good])
    dy = np.abs(points_l[:, 1] - points_r[:, 1])
    dx = points_l[:, 0] - points_r[:, 0]
    keep = (dx > 0) & (dx < left.shape[1] * 0.5) & (dy < max_dy)
    if not keep.any():
        return None
    return points_l[keep], points_r[keep]


def stats(points) -> dict:
    if points is None:
        return {"pasangan": 0}
    points_l, points_r = points
    dy = np.abs(points_l[:, 1] - points_r[:, 1])
    dx = points_l[:, 0] - points_r[:, 0]
    return {
        "pasangan": len(dy),
        "median": float(np.median(dy)),
        "rata": float(dy.mean()),
        "p95": float(np.percentile(dy, 95)),
        "maks": float(dy.max()),
        "disparitas": float(np.median(dx)),
    }


def draw_matches(left: np.ndarray, right: np.ndarray, points, seed: int = 0) -> np.ndarray:
    canvas = np.hstack([left, right])
    for y in range(20, canvas.shape[0], 40):
        cv2.line(canvas, (0, y), (canvas.shape[1], y), (60, 190, 200), 1, cv2.LINE_AA)
    if points is None:
        return canvas
    points_l, points_r = points
    rng = np.random.default_rng(seed)
    for index in range(min(len(points_l), 150)):
        color = tuple(int(c) for c in rng.integers(60, 255, 3))
        pl = (int(points_l[index][0]), int(points_l[index][1]))
        pr = (int(points_r[index][0] + left.shape[1]), int(points_r[index][1]))
        cv2.circle(canvas, pl, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, pr, 3, color, -1, cv2.LINE_AA)
    return canvas


def banner(image: np.ndarray, text_line: str, width: int) -> np.ndarray:
    cv2.rectangle(image, (0, 0), (width, 34), (28, 30, 34), -1)
    cv2.putText(
        image,
        text_line,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (90, 220, 170),
        1,
        cv2.LINE_AA,
    )
    return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bukti rektifikasi sebelum vs sesudah.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--calib", help="nama kalibrasi atau path YAML (default: terbaru)")
    parser.add_argument("--left")
    parser.add_argument("--right")
    parser.add_argument("--sbs", help="video/gambar kiri|kanan")
    parser.add_argument("--layout", choices=("h", "v"), default="h")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out", default="out/rectify_check.png")
    args = parser.parse_args(argv)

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
    left_rect, right_rect = calib.rectify_pair(left_raw, right_raw)

    before_points = match_features(left_raw, right_raw)
    after_points = match_features(left_rect, right_rect)
    if after_points is None:
        raise SystemExit("Tidak ada pasangan fitur yang valid setelah rektifikasi")
    before = stats(before_points)
    after = stats(after_points)

    print(f"Kalibrasi          : {calib.name}")
    print(f"{'':19}{'sebelum':>10}{'sesudah':>10}")
    print(f"{'pasangan fitur':<19}{before['pasangan']:>10}{after['pasangan']:>10}")
    for label, key in (("dy median", "median"), ("dy rata-rata", "rata"),
                       ("dy p95", "p95"), ("dy maks", "maks")):
        nilai = f"{before.get(key, float('nan')):.3f}" if before["pasangan"] else "-"
        print(f"{label:<19}{nilai:>10}{after[key]:>10.3f}")
    print(f"{'disparitas median':<19}{'-':>10}{after['disparitas']:>10.1f} px")
    if before["pasangan"]:
        turun = (1 - after["median"] / before["median"]) * 100 if before["median"] else 0.0
        print(f"[hasil] dy median turun {turun:.1f}% setelah rektifikasi")

    atas = banner(
        draw_matches(left_raw, right_raw, before_points),
        f"SEBELUM rektifikasi: {before['pasangan']} pasangan, median |dy| = "
        f"{before.get('median', float('nan')):.3f} px",
        left_raw.shape[1] * 2,
    )
    bawah = banner(
        draw_matches(left_rect, right_rect, after_points, seed=1),
        f"SESUDAH rektifikasi: {after['pasangan']} pasangan, median |dy| = "
        f"{after['median']:.3f} px",
        left_rect.shape[1] * 2,
    )
    canvas = np.vstack([atas, bawah]) if atas.shape[1] == bawah.shape[1] else bawah

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print(f"Gambar bukti: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())