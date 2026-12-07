"""Program utama: ukur tinggi subjek dan ukuran objek dari video stereo.

Alur per frame:
  1. rektifikasi kiri/kanan memakai kalibrasi
  2. disparity + kedalaman (SGBM)
  3. tinggi orang (background subtraction) dan/atau ukuran objek (HSV)
  4. semua ukuran piksel diubah ke cm memakai kedalaman: s_cm = s_px * Z / f
  5. hasil tiap segmen diringkas dengan median

Contoh:
    # subjek + objek, 3 detik pertama video = latar kosong
    python tools/ukur_video.py --calib kamera --sbs video/rekaman.mp4 ^
        --bg-seconds 3 --warna calib/warna_objek.json ^
        --segmen "berdiri:8.3-23.5,depan:31.9-35.1,samping:35.5-37.6"

    # hanya tinggi subjek, seluruh video setelah latar
    python tools/ukur_video.py --calib kamera --sbs video/rekaman.mp4 --bg-seconds 3

    # dua video terpisah
    python tools/ukur_video.py --calib kamera --left kiri.mp4 --right kanan.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.calibration import CalibrationError, StereoCalibration, load  # noqa: E402
from stereo.depth import DepthConfig, StereoDepth  # noqa: E402
from stereo.measure import (  # noqa: E402
    BackgroundModel,
    draw_object,
    draw_subject,
    load_hsv,
    measure_object,
    measure_subject,
    summarize,
)
from stereo.sources import (  # noqa: E402
    PairSource,
    SourceError,
    SplitSource,
    StereoSource,
    Stream,
)
from stereo.ui import colorize  # noqa: E402

CSV_FIELDS = (
    "frame",
    "waktu_detik",
    "segmen",
    "valid_ratio",
    "subjek_tinggi_cm",
    "subjek_jarak_cm",
    "subjek_piksel",
    "objek_panjang_cm",
    "objek_pendek_cm",
    "objek_jarak_cm",
)


def parse_segments(text: str | None) -> list[tuple[str, float, float]] | None:
    """'depan:4-9,samping:11-15' -> [('depan', 4, 9), ('samping', 11, 15)]."""
    if not text:
        return None
    segments = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item or "-" not in item.split(":", 1)[1]:
            raise SystemExit(
                f"Segmen tidak valid: '{item}'. Format: nama:mulai-akhir (detik), "
                f"mis. depan:4-9"
            )
        name, span = item.split(":", 1)
        start, end = span.split("-", 1)
        try:
            segments.append((name.strip() or f"segmen{len(segments) + 1}", float(start), float(end)))
        except ValueError as exc:
            raise SystemExit(f"Segmen tidak valid: '{item}'") from exc
    if not segments:
        raise SystemExit("--segmen kosong")
    return segments


def video_fps(path: str | Path | None) -> float | None:
    if path is None or not Path(path).is_file():
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        value = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()
    return value if value > 1.0 else None


def open_source(args) -> StereoSource:
    if args.sbs is not None:
        spec = int(args.sbs) if str(args.sbs).isdigit() else args.sbs
        return SplitSource(Stream(spec, args.width, args.height, args.fps, loop=False), args.layout)
    if args.left is not None and args.right is not None:
        left = int(args.left) if str(args.left).isdigit() else args.left
        right = int(args.right) if str(args.right).isdigit() else args.right
        return PairSource(
            Stream(left, args.width, args.height, args.fps, loop=False),
            Stream(right, args.width, args.height, args.fps, loop=False),
        )
    raise SystemExit("Gunakan --sbs video.mp4, atau --left dan --right")


def segment_of(t: float, segments: list[tuple[str, float, float]] | None) -> str | None:
    if segments is None:
        return "semua"
    for name, start, end in segments:
        if start <= t < end:
            return name
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ukur subjek & objek dari video stereo.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--calib", help="nama kalibrasi atau path YAML (default: terbaru)")
    parser.add_argument("--sbs", help="video/kamera stereo berisi kiri|kanan")
    parser.add_argument("--left", help="video/kamera kiri")
    parser.add_argument("--right", help="video/kamera kanan")
    parser.add_argument("--layout", choices=("h", "v"), default="h")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0, help="fps bila tidak terbaca dari video")
    parser.add_argument("--out", default="hasil", help="folder hasil (default: hasil)")
    parser.add_argument("--bg-seconds", type=float, default=3.0,
                        help="detik pertama video dianggap latar kosong (0 = tanpa latar)")
    parser.add_argument("--segmen", help='segmen waktu, mis. "berdiri:8-23,depan:32-35"')
    parser.add_argument("--warna", default="calib/warna_objek.json",
                        help="rentang HSV objek (dari tools/pilih_warna.py)")
    parser.add_argument("--tanpa-objek", action="store_true", help="jangan ukur objek")
    parser.add_argument("--tanpa-subjek", action="store_true", help="jangan ukur orang")
    parser.add_argument("--stride", type=int, default=1, help="proses setiap N frame (default 1)")
    parser.add_argument("--no-video", action="store_true", help="jangan tulis video hasil")
    parser.add_argument("--frames", type=int, default=0, help="batas jumlah frame (0 = semua)")
    parser.add_argument("--algo", choices=("sgbm", "bm"), default="sgbm")
    parser.add_argument("--num-disparities", type=int, default=0,
                        help="kelipatan 16; 0 = otomatis dari --min-jarak")
    parser.add_argument("--min-jarak", type=float, default=100.0,
                        help="jarak terdekat yang diukur, cm (default 100)")
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--no-median", action="store_true")
    args = parser.parse_args(argv)

    try:
        calib = load(args.calib) if args.calib else load_latest()
        source = open_source(args)
    except (CalibrationError, SourceError) as exc:
        raise SystemExit(f"[error] {exc}") from exc

    engine = StereoDepth(
        calib,
        DepthConfig(
            algo=args.algo,
            num_disparities=args.num_disparities,
            block_size=args.block_size,
            min_distance_cm=args.min_jarak,
            median_filter=not args.no_median,
        ),
    )

    fps = video_fps(args.sbs) or video_fps(args.left) or args.fps
    segments = parse_segments(args.segmen)

    hsv = None
    if not args.tanpa_objek:
        color_path = Path(args.warna)
        if color_path.is_file():
            hsv = load_hsv(color_path)
        else:
            print(f"[info] {color_path} belum ada: objek tidak diukur. "
                  f"Jalankan tools/pilih_warna.py dulu.")

    background = None
    if not args.tanpa_subjek and args.bg_seconds > 0:
        warmup = max(5, int(round(args.bg_seconds * fps)))
        background = BackgroundModel(warmup_frames=warmup)
    elif not args.tanpa_subjek:
        print("[info] --bg-seconds 0: memakai deteksi tepi (kurang akurat)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.sbs).stem if args.sbs and not str(args.sbs).isdigit() else "rekaman"
    csv_handle = open(out_dir / f"{stem}_per_frame.csv", "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_handle, fieldnames=CSV_FIELDS)
    writer.writeheader()

    video_writer = None
    per_segment: dict[str, dict[str, list]] = {}

    def bucket(name: str) -> dict[str, list]:
        return per_segment.setdefault(
            name, {"subjects": [], "objects": [], "valid": [], "frames": 0}
        )

    print(f"[info] sumber: {source.label}")
    print(f"[info] kalibrasi: {calib.name} | baseline {calib.baseline:.4f} {calib.units} | "
          f"f {calib.focal:.1f} px")
    if calib.has_range_correction:
        print(f"[info] koreksi jarak aktif: B' {calib.baseline_effective:.4f} {calib.units}, "
              f"delta {calib.range_delta:+.3f} px")
    print(f"[info] fps {fps:.1f} | latar {args.bg_seconds:.1f} s | segmen "
          f"{args.segmen or 'seluruh video'}")

    frame_index = 0
    processed = 0
    try:
        while True:
            pair = source.read()
            if pair is None:
                break
            if args.frames and frame_index >= args.frames:
                break
            t = frame_index / fps

            left, right = calib.rectify_pair(*pair)

            # Latar dipelajari pada frame berurutan (tanpa lompat) supaya
            # waktu pemanasan sesuai --bg-seconds.
            if background is not None and not background.ready:
                background.learn(left)
                frame_index += 1
                if background.ready:
                    print(f"[info] latar selesai dipelajari ({background.frames} frame)")
                continue

            if frame_index % max(1, args.stride) != 0:
                frame_index += 1
                continue

            result = engine.compute(
                cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(right, cv2.COLOR_BGR2GRAY),
            )
            name = segment_of(t, segments)
            subject = None
            obj = None
            if name is not None:
                if not args.tanpa_subjek:
                    subject = measure_subject(left, result, calib, background)
                if hsv is not None:
                    obj = measure_object(left, result, calib, hsv[0], hsv[1])

                data = bucket(name)
                data["frames"] += 1
                data["valid"].append(result.valid_ratio)
                if subject is not None:
                    data["subjects"].append(subject)
                if obj is not None:
                    data["objects"].append(obj)

            writer.writerow(
                {
                    "frame": frame_index,
                    "waktu_detik": f"{t:.3f}",
                    "segmen": name or "",
                    "valid_ratio": f"{result.valid_ratio:.4f}",
                    "subjek_tinggi_cm": f"{subject.height_cm:.1f}" if subject else "",
                    "subjek_jarak_cm": f"{subject.distance_cm:.1f}" if subject else "",
                    "subjek_piksel": f"{subject.height_px:.0f}" if subject else "",
                    "objek_panjang_cm": f"{max(obj.width_cm, obj.height_cm):.1f}" if obj else "",
                    "objek_pendek_cm": f"{min(obj.width_cm, obj.height_cm):.1f}" if obj else "",
                    "objek_jarak_cm": f"{obj.distance_cm:.1f}" if obj else "",
                }
            )

            if not args.no_video:
                view = left.copy()
                if subject is not None:
                    draw_subject(view, subject, calib)
                if obj is not None:
                    draw_object(view, obj, calib)
                depth_lo, depth_hi = result.depth_range()
                depth_view = colorize(
                    result.depth, result.valid, depth_lo, depth_hi, cv2.COLORMAP_TURBO, invert=True
                )
                canvas = np.hstack([view, depth_view])
                if video_writer is None:
                    video_writer = cv2.VideoWriter(
                        str(out_dir / f"{stem}_hasil.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (canvas.shape[1], canvas.shape[0]),
                    )
                video_writer.write(canvas)

            processed += 1
            frame_index += 1
            if processed % 30 == 0:
                print(f"[info] {processed} frame diproses (t={t:.1f} s)")
    except KeyboardInterrupt:
        print("\n[info] dihentikan pengguna")
    finally:
        csv_handle.close()
        source.release()
        if video_writer is not None:
            video_writer.release()

    if processed == 0:
        print("[error] tidak ada frame yang diproses")
        return 1

    summaries = []
    for name, data in per_segment.items():
        summary = summarize(name, data["frames"], data["subjects"], data["objects"], data["valid"])
        summaries.append(summary)

    payload = {
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "kalibrasi": calib.name,
        "file_kalibrasi": str(calib.path),
        "sumber": source.label,
        "fps": fps,
        "bg_detik": args.bg_seconds,
        "koreksi_jarak": {
            "aktif": calib.has_range_correction,
            "delta_px": round(calib.range_delta, 3),
            "baseline": round(calib.baseline, 4),
            "baseline_efektif": round(calib.baseline_effective, 4),
            "satuan": calib.units,
        },
        "config": {
            "algo": engine.config.algo,
            "num_disparities": engine.config.num_disparities,
            "block_size": engine.config.block_size,
            "median": engine.config.median_filter,
        },
        "segmen": {s.nama: s.as_dict() for s in summaries},
    }
    summary_path = out_dir / f"{stem}_ringkasan.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")

    print("\n=== HASIL ===")
    header = f"{'segmen':<12} {'frame':>6} {'tinggi':>9} {'jarak':>8} {'panjang':>9} {'pendek':>8} {'jarak obj':>10}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.nama:<12} {s.frame:>6} "
            f"{fmt(s.tinggi_cm, s.tinggi_std_cm):>9} "
            f"{fmt(s.jarak_subjek_cm):>8} "
            f"{fmt(s.objek_panjang_cm, s.objek_panjang_std_cm):>9} "
            f"{fmt(s.objek_pendek_cm, s.objek_pendek_std_cm):>8} "
            f"{fmt(s.jarak_objek_cm):>10}"
        )
    print("\n(satuan cm; angka dalam kurung = simpangan baku antar frame)")
    print(f"[hasil] ringkasan: {summary_path.resolve()}")
    print(f"[hasil] per frame: {(out_dir / f'{stem}_per_frame.csv').resolve()}")
    if not args.no_video:
        print(f"[hasil] video     : {(out_dir / f'{stem}_hasil.mp4').resolve()}")
    print(f"[info] evaluasi   : python tools/evaluasi.py --ringkasan {summary_path}")
    return 0


def fmt(value: float | None, std: float | None = None) -> str:
    if value is None:
        return "-"
    if std is None:
        return f"{value:.1f}"
    return f"{value:.1f}+-{std:.1f}"


def load_latest() -> StereoCalibration:
    from stereo.calibration import CALIB_DIR, available_calibrations

    files = available_calibrations()
    if not files:
        raise CalibrationError(
            f"Belum ada kalibrasi di {CALIB_DIR}. Jalankan tools/calibrate_stereo.py dulu."
        )
    newest = max(files, key=lambda path: path.stat().st_mtime)
    return load(newest)


if __name__ == "__main__":
    sys.exit(main())
