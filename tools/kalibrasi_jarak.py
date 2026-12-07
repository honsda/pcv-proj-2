"""Koreksi bias jarak: cari delta disparity dan baseline efektif B'.

Rumus ``Z = f B / d`` dari kalibrasi chessboard jarak dekat biasanya masih
meleset di jarak jauh (bias disparity beberapa piksel). Bias itu dikoreksi
dengan regresi pada beberapa jarak yang diukur manual:

    Z = f * B' / (d + delta)

Cara pakai (interaktif, butuh video/kamera):
    python tools/kalibrasi_jarak.py --calib kamera --sbs video/kalibrasi.mp4 ^
        --jarak 100,150,200,250

Cara pakai (dari CSV hasil ukur manual):
    python tools/kalibrasi_jarak.py --calib kamera --csv data/jarak.csv

Format CSV: kolom ``jarak_cm`` dan ``disparity_px``.

Hasil disimpan ke ``calib/range_<nama>.json`` dan otomatis dipakai semua
program (main.py, tools/ukur_video.py) saat kalibrasi dimuat.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.calibration import (  # noqa: E402
    CalibrationError,
    StereoCalibration,
    available_calibrations,
    load,
    save_range_correction,
)
from stereo.depth import DepthConfig, StereoDepth  # noqa: E402
from stereo.range import fit_range  # noqa: E402
from stereo.sources import SourceError, SplitSource, Stream  # noqa: E402

WINDOW = "Kalibrasi jarak"


def center_disparity(
    engine: StereoDepth, calib: StereoCalibration, pair, fraction: float = 0.35
) -> float | None:
    """Median disparity di kotak tengah citra rektifikasi."""
    left, right = calib.rectify_pair(*pair)
    result = engine.compute(
        cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    )
    h, w = result.disparity.shape
    du, dv = int(w * fraction / 2), int(h * fraction / 2)
    roi = result.disparity[h // 2 - dv : h // 2 + dv, w // 2 - du : w // 2 + du]
    valid = np.isfinite(roi)
    if valid.sum() < 50:
        return None
    return float(np.median(roi[valid]))


def collect_interactive(
    args, calib: StereoCalibration, engine: StereoDepth
) -> list[dict]:
    spec = int(args.sbs) if str(args.sbs).isdigit() else args.sbs
    source = SplitSource(Stream(spec, args.width, args.height, args.fps, loop=False), args.layout)
    targets = [float(v) for v in args.jarak.split(",") if v.strip()]
    samples: list[dict] = []
    print("[info] untuk setiap jarak: arahkan papan/objek datar ke tengah, tekan SPASI")
    print("[info] q membatalkan")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        for target in targets:
            while True:
                pair = source.read()
                if pair is None:
                    print("[error] sumber habis")
                    return samples
                left, right = calib.rectify_pair(*pair)
                view = np.hstack([left, right])
                h, w = view.shape[:2]
                cv2.rectangle(
                    view,
                    (w // 2 - int(w * 0.17), h // 2 - int(h * 0.17)),
                    (w // 2 + int(w * 0.17), h // 2 + int(h * 0.17)),
                    (70, 220, 235),
                    1,
                )
                text = f"jarak {target:.0f} cm - SPASI ambil sampel, q batal"
                cv2.rectangle(view, (0, 0), (w, 28), (25, 27, 31), -1)
                cv2.putText(view, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (240, 240, 240), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    return samples
                if key in (ord(" "), ord("s")):
                    value = center_disparity(engine, calib, pair)
                    if value is None:
                        print("[info] disparity di tengah tidak valid, coba lagi")
                        continue
                    z = target / 100.0 / calib.to_meters
                    samples.append({"jarak": z, "jarak_cm": target, "disparity_px": value})
                    print(f"[sampel] {target:.0f} cm -> disparity {value:.2f} px")
                    break
    finally:
        source.release()
        cv2.destroyAllWindows()
    return samples


def read_csv(path: Path, calib: StereoCalibration) -> list[dict]:
    samples = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            jarak_cm = float(row["jarak_cm"])
            samples.append(
                {
                    "jarak": jarak_cm / 100.0 / calib.to_meters,
                    "jarak_cm": jarak_cm,
                    "disparity_px": float(row["disparity_px"]),
                }
            )
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Koreksi bias jarak (delta disparity + baseline efektif).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--calib", help="nama kalibrasi atau path YAML")
    parser.add_argument("--sbs", help="video/kamera stereo untuk sampling interaktif")
    parser.add_argument("--layout", choices=("h", "v"), default="h")
    parser.add_argument("--csv", help="CSV berisi jarak_cm,disparity_px")
    parser.add_argument("--jarak", default="100,150,200,250", help="daftar jarak manual (cm)")
    parser.add_argument("--out", default="out/kalibrasi_jarak.csv", help="CSV hasil")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-save", action="store_true", help="jangan simpan sidecar JSON")
    args = parser.parse_args()

    try:
        if args.calib:
            calib = load(args.calib)
        else:
            files = available_calibrations()
            if not files:
                raise CalibrationError("Belum ada kalibrasi di calib/.")
            calib = load(max(files, key=lambda p: p.stat().st_mtime))
    except CalibrationError as exc:
        raise SystemExit(f"[error] {exc}") from exc

    engine = StereoDepth(calib, DepthConfig())

    if args.csv:
        samples = read_csv(Path(args.csv), calib)
    elif args.sbs:
        try:
            samples = collect_interactive(args, calib, engine)
        except SourceError as exc:
            raise SystemExit(f"[error] {exc}") from exc
    else:
        raise SystemExit("Gunakan --sbs video.mp4 (interaktif) atau --csv data.csv")

    if len(samples) < 3:
        raise SystemExit(f"Butuh minimal 3 sampel, hanya ada {len(samples)}.")

    try:
        fit = fit_range(samples, calib.focal, calib.baseline)
    except ValueError as exc:
        raise SystemExit(f"[error] {exc}") from exc

    print(f"\n[hasil] f = {calib.focal:.2f} px, baseline awal {calib.baseline:.4f} {calib.units}")
    print(f"[hasil] B' = {fit.baseline_corrected:.4f} {calib.units}, "
          f"delta = {fit.delta_px:+.3f} px")
    print(f"[hasil] galat rata-rata: tanpa koreksi {fit.rel_error_before:.2f}%, "
          f"dengan koreksi {fit.rel_error_after:.2f}%")

    def cm(value: float) -> float:
        """Nilai kedalaman (satuan kalibrasi) -> cm."""
        return value * calib.to_meters * 100.0

    print(f"\n{'jarak asli':>10} {'d (px)':>8} {'tanpa':>9} {'galat':>7} {'dengan':>9} {'galat':>7}")
    print(f"{'':>10} {'':>8} {'(cm)':>9} {'':>7} {'(cm)':>9}")
    for row in fit.rows():
        print(
            f"{row['jarak_cm']:>10.1f} {row['disparity_px']:>8.2f} "
            f"{cm(row['tanpa_koreksi']):>9.1f} {row['galat_tanpa']:>6.1f}% "
            f"{cm(row['dengan_koreksi']):>9.1f} {row['galat_dengan']:>6.1f}%"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["jarak_cm", "disparity_px"])
        for row in samples:
            writer.writerow([f"{row['jarak_cm']:.1f}", f"{row['disparity_px']:.3f}"])
    print(f"\n[hasil] sampel disimpan: {out.resolve()}")

    if not args.no_save:
        path = save_range_correction(
            calib.name,
            fit.baseline_corrected,
            fit.delta_px,
            calib.units,
            [
                {
                    "jarak_cm": round(row["jarak_cm"], 2),
                    "disparity_px": round(row["disparity_px"], 3),
                }
                for row in samples
            ],
        )
        print(f"[hasil] koreksi jarak disimpan: {path.resolve()}")
        print(f"[info] cek ulang: python main.py --check --calib {calib.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
