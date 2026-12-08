"""PCV Project 2 - stereo depth camera.

Mulai dari nol:
    python tools/capture_pairs.py --left 0 --right 1 --out data
    python tools/calibrate_stereo.py --left-dir data/left --right-dir data/right ^
        --pattern 9 6 --square-mm 25 --name kamera
    python main.py --check --calib kamera

Contoh pemakaian:
    python main.py --list
    python main.py --check
    python main.py --calib kamera           # kamera 0 (kiri) + kamera 1 (kanan)
    python main.py --calib kamera --sbs 0   # satu kamera, kiri|kanan
    python main.py --calib kamera --sbs video.mp4
    python main.py --calib kamera --left kiri.mp4 --right kanan.mp4
    python main.py --calib kamera --sbs video.mp4 --no-gui --frames 120 --out hasil
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from stereo.calibration import (
    CALIB_DIR,
    CalibrationError,
    StereoCalibration,
    available_calibrations,
    load,
)
from stereo.depth import DepthConfig, StereoDepth
from stereo.measure import (
    BackgroundModel,
    load_hsv,
    measure_object,
    measure_subject,
)
from stereo.export import (
    format_cm,
    open_csv,
    save_artifacts,
    timestamped_dir,
)
from stereo.sources import (
    PairSource,
    SourceError,
    SplitSource,
    StereoSource,
    Stream,
    list_cameras,
    parse_focus,
)
from stereo.ui import COLORMAPS, Dashboard, ViewState

WINDOW = "Stereo Depth - PCV Project 2"


# --------------------------------------------------------------------- argumen
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stereo camera: rektifikasi, disparity, dan kedalaman.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--calib", help="nama kalibrasi hasil kalibrasi sendiri, atau path YAML")
    parser.add_argument("--left", help="kamera/berkas kiri (index, nama kamera, atau path)")
    parser.add_argument("--right", help="kamera/berkas kanan")
    parser.add_argument("--sbs", help="satu sumber berisi kiri|kanan (kamera atau video)")
    parser.add_argument(
        "--sbs-layout", choices=("h", "v"), default="h", help="arah split (default: h)"
    )
    parser.add_argument("--width", type=int, default=640, help="lebar minta ke kamera")
    parser.add_argument("--height", type=int, default=480, help="tinggi minta ke kamera")
    parser.add_argument("--fps", type=int, default=30, help="fps kamera / timestamp CSV")
    parser.add_argument("--fokus", type=parse_focus, default=None,
                        help="auto (biarkan autofokus), lock (autofokus lalu dikunci), "
                             "atau angka fokus manual (default: nilai dari kalibrasi)")
    parser.add_argument("--frames", type=int, default=0, help="batas frame (0 = semua)")
    parser.add_argument("--loop", action="store_true", help="ulang video saat habis")
    parser.add_argument("--probe", nargs=2, type=int, metavar=("U", "V"),
                        help="titik ukur (piksel citra kiri) untuk mode tanpa GUI")
    parser.add_argument("--out", default="out", help="folder hasil (default: out)")
    parser.add_argument("--no-gui", action="store_true", help="proses tanpa jendela")
    parser.add_argument("--list", action="store_true", help="daftar kalibrasi & kamera")
    parser.add_argument("--check", action="store_true", help="validasi parameter kalibrasi")

    ukur = parser.add_argument_group("pengukuran subjek & objek")
    ukur.add_argument("--ukur", action="store_true",
                      help="ukur tinggi orang + objek langsung di GUI")
    ukur.add_argument("--bg-seconds", type=float, default=3.0,
                      help="detik awal untuk mempelajari latar kosong (default 3)")
    ukur.add_argument("--warna", default="calib/warna_objek.json",
                      help="rentang HSV objek dari tools/pilih_warna.py")

    group = parser.add_argument_group("stereo matching")
    group.add_argument("--algo", choices=("sgbm", "bm"), default="sgbm")
    group.add_argument("--num-disparities", type=int, default=0,
                       help="kelipatan 16; 0 = otomatis dari --min-jarak (default 0)")
    group.add_argument("--min-jarak", type=float, default=100.0,
                       help="jarak terdekat yang diukur, cm (menentukan rentang disparity)")
    group.add_argument("--min-disparity", type=int, default=0)
    group.add_argument("--block-size", type=int, default=5)
    group.add_argument("--no-median", action="store_true", help="matikan filter median")
    return parser


def spec_value(text):
    """'0' -> int 0, selain itu biarkan sebagai nama/path."""
    text = str(text)
    return int(text) if text.isdigit() else text


def make_stream(args, spec, loop=None) -> Stream:
    return Stream(
        spec,
        width=args.width,
        height=args.height,
        fps=args.fps,
        loop=args.loop if loop is None else loop,
        focus=getattr(args, "fokus", None),
    )


def build_measurer(args):
    """Siapkan pengukur subjek (latar MOG2) & objek (HSV) untuk mode --ukur."""
    warmup = max(5, int(round(args.bg_seconds * args.fps)))
    background = BackgroundModel(warmup_frames=warmup) if args.bg_seconds > 0 else None
    hsv = None
    color_path = Path(args.warna)
    if color_path.is_file():
        hsv = load_hsv(color_path)
    else:
        print(f"[info] {color_path} tidak ada: hanya tinggi orang yang diukur")
    if background is None:
        print("[info] --bg-seconds 0: latar tidak dipelajari, akurasi turun")
    print(f"[info] ukur aktif: latar {args.bg_seconds:.1f} s ({warmup} frame)")
    return background, hsv


def update_measurement(state, left, result, calib, background, hsv) -> None:
    """Isi ``state.overlay`` / ``state.measure_text`` dari satu frame."""
    overlay = []
    parts = []
    if background is not None:
        subject = measure_subject(left, result, calib, background)
        if subject is not None:
            overlay.append((subject.bbox, f"{subject.height_cm:.0f} cm", (80, 210, 160)))
            parts.append(f"orang {subject.height_cm:.0f} cm @ {subject.distance_cm:.0f} cm")
        elif not background.ready:
            parts.append(f"pelajari latar {background.frames}/{background.warmup_frames}")
    if hsv is not None:
        obj = measure_object(left, result, calib, hsv[0], hsv[1])
        if obj is not None:
            panjang = max(obj.width_cm, obj.height_cm)
            pendek = min(obj.width_cm, obj.height_cm)
            overlay.append((obj.bbox, f"{panjang:.0f}x{pendek:.0f} cm", (70, 220, 235)))
            parts.append(f"objek {panjang:.0f}x{pendek:.0f} cm @ {obj.distance_cm:.0f} cm")
    state.overlay = tuple(overlay)
    state.measure_text = "  |  ".join(parts)


def build_source(args) -> StereoSource:
    loop = args.loop or not args.no_gui

    if args.sbs is not None:
        if args.left or args.right:
            raise SystemExit("--sbs tidak bisa digabung dengan --left/--right")
        return SplitSource(make_stream(args, spec_value(args.sbs), loop), args.sbs_layout)

    if args.left or args.right:
        if not (args.left and args.right):
            raise SystemExit("--left dan --right harus dipakai bersama")
        return PairSource(
            make_stream(args, spec_value(args.left), loop),
            make_stream(args, spec_value(args.right), loop),
        )

    print("[info] tidak ada sumber diberikan, mencoba kamera 0 & 1 ...")
    try:
        return PairSource(make_stream(args, 0, loop), make_stream(args, 1, loop))
    except SourceError as exc:
        raise SystemExit(
            f"{exc}\n\nUntuk kamera stereo tunggal (kiri|kanan):\n"
            f"  python main.py --sbs 0\nUntuk video: python main.py --sbs video.mp4"
        ) from exc


def choose_calibration(name: str | None) -> StereoCalibration:
    if name:
        return load(name)
    files = available_calibrations()
    if not files:
        raise CalibrationError(
            f"Belum ada kalibrasi di {CALIB_DIR}.\n\n"
            "Mulai dari nol:\n"
            "  1) python tools/capture_pairs.py --left 0 --right 1 --out data\n"
            "  2) python tools/calibrate_stereo.py --left-dir data/left "
            "--right-dir data/right --pattern 9 6 --square-mm 25 --name kamera\n\n"
            "Atau lihat panduan 'Kalibrasi dari nol' di README.md."
        )
    # Pakai kalibrasi terbaru jika pengguna tidak memilih nama.
    newest = max(files, key=lambda path: path.stat().st_mtime)
    return load(newest)


# ------------------------------------------------------------------- utilitas
def print_calibration_checks(targets: list[StereoCalibration]) -> None:
    for calib in targets:
        print(f"\n=== Kalibrasi '{calib.name}' ({calib.path}) ===")
        print(
            f"    citra {calib.width}x{calib.height}, baseline {calib.baseline:.4f} "
            f"{calib.units}, f {calib.focal:.2f} px, satuan kedalaman: {calib.units}"
        )
        for label, (ok, detail) in calib.check().items():
            status = "[OK]  " if ok else "[FAIL]"
            print(f"    {status} {label}: {detail}")
        err_mean, err_max = calib.epipolar_error()
        print(f"    selisih baris epipolar: rata-rata {err_mean:.3f} px, maks {err_max:.3f} px")


def print_inventory() -> None:
    print("Kalibrasi tersedia:")
    files = available_calibrations()
    if not files:
        print("  (kosong - jalankan tools/calibrate_stereo.py dulu)")
    for path in files:
        print(f"  - {path.stem.removeprefix('stereo_calibration_')}  ({path.name})")
    print("\nKamera terdeteksi:")
    cameras = list_cameras()
    if not cameras:
        print("  (tidak ada / pygrabber belum terpasang)")
    for index, name in cameras:
        print(f"  {index}  {name}")


def side_by_side(left: np.ndarray, right: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    l = cv2.resize(left, (w // 2, h), interpolation=cv2.INTER_AREA)
    r = cv2.resize(right, (w // 2, h), interpolation=cv2.INTER_AREA)
    return np.hstack([l, r])


# ------------------------------------------------------------------ mode GUI
def run_gui(
    args, calib: StereoCalibration, source: StereoSource, engine: StereoDepth
) -> int:
    dashboard = Dashboard(calib)
    state = ViewState()
    probe: tuple[int, int] | None = tuple(args.probe) if args.probe else None
    background = hsv = None
    if args.ukur:
        background, hsv = build_measurer(args)
    frozen = False
    frame_index = 0
    fps = 0.0
    left = right = None
    result = None
    canvas = None
    last_time = time.perf_counter()

    def window_to_canvas(x: int, y: int) -> tuple[int, int]:
        """Samakan koordinat klik saat jendela diperbesar/diperkecil."""
        if canvas is None:
            return x, y
        try:
            wx, wy, ww, wh = cv2.getWindowImageRect(WINDOW)
        except Exception:
            return x, y
        if ww <= 0 or wh <= 0:
            return x, y
        return (
            int((x - wx) * canvas.shape[1] / ww),
            int((y - wy) * canvas.shape[0] / wh),
        )

    def on_mouse(event, x, y, _flags, _param):
        nonlocal probe
        if event == cv2.EVENT_LBUTTONDOWN:
            cx, cy = window_to_canvas(x, y)
            point = dashboard.screen_to_image(cx, cy)
            if point is not None:
                probe = point

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1200, 990)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(f"[info] sumber: {source.label}")
    print(f"[info] kalibrasi: {calib.name}, baseline {calib.baseline:.4f} {calib.units}")
    print("[info] q/ESC keluar, klik untuk ukur, s simpan, spasi beku")

    try:
        while True:
            if not frozen or result is None:
                pair = source.read()
                if pair is None:
                    if result is None:
                        print("[error] tidak ada frame yang bisa dibaca")
                        return 1
                    break
                left, right = calib.rectify_pair(*pair)
                result = engine.compute(
                    cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(right, cv2.COLOR_BGR2GRAY),
                )
                now = time.perf_counter()
                inst = 1.0 / max(now - last_time, 1e-6)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
                last_time = now
                frame_index += 1

                if background is not None and not background.ready:
                    background.learn(left)
                if args.ukur:
                    update_measurement(state, left, result, calib, background, hsv)

            state.probe = probe
            state.frozen = frozen
            state.fps = fps
            state.valid_ratio = result.valid_ratio

            center, center_count = StereoDepth.center_measure(result)
            state.center_text = (
                f"tengah: {calib.distance_text(center)} ({center_count} px)"
                if center is not None
                else "tengah: tidak ada data"
            )
            if probe is not None:
                value, count = StereoDepth.measure(result, probe[0], probe[1])
                state.probe_text = (
                    f"titik ({probe[0]},{probe[1]}): {calib.distance_text(value)}"
                    if value is not None
                    else f"titik ({probe[0]},{probe[1]}): tidak ada data"
                )
            else:
                state.probe_text = "klik citra untuk mengukur jarak"

            canvas = dashboard.render(left, right, result, state)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key == ord(" "):
                frozen = not frozen
                last_time = time.perf_counter()
            elif key == ord("g"):
                state.guides = not state.guides
            elif key == ord("c"):
                state.colormap = (state.colormap + 1) % len(COLORMAPS)
            elif key == ord("m"):
                engine.reconfigure(median_filter=not engine.config.median_filter)
            elif key == ord("a"):
                engine.reconfigure(algo="bm" if engine.config.algo == "sgbm" else "sgbm")
            elif key == ord("r"):
                probe = None
            elif key == ord("b") and background is not None:
                background.reset()
                state.measure_text = "latar diulang: kosongkan ruangan"
                print("[info] latar dipelajari ulang (kosongkan ruangan)")
            elif key == ord("s"):
                out = timestamped_dir(Path(args.out) / "snapshots")
                save_artifacts(
                    out,
                    calib,
                    engine,
                    left,
                    right,
                    result,
                    canvas=canvas,
                    meta={"sumber": source.label, "frame": frame_index, "probe": probe},
                )
                print(f"[info] snapshot disimpan: {out}")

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
    return 0


# ------------------------------------------------------------------ mode CLI
def run_headless(
    args, calib: StereoCalibration, source: StereoSource, engine: StereoDepth
) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_handle, writer = open_csv(out / "measurements.csv")
    probe = tuple(args.probe) if args.probe else None
    limit = args.frames if args.frames > 0 else (1 if source.static else 0)
    frame_index = 0
    centers: list[float] = []
    valid_ratios: list[float] = []
    last = None

    print(f"[info] sumber: {source.label}")
    print(f"[info] kalibrasi: {calib.name}, satuan kedalaman: {calib.units}")
    if not limit and "kamera" in source.label:
        print("[info] kamera tanpa --frames: tekan Ctrl+C untuk berhenti")
    try:
        while True:
            if limit and frame_index >= limit:
                break
            pair = source.read()
            if pair is None:
                break
            left, right = calib.rectify_pair(*pair)
            result = engine.compute(
                cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(right, cv2.COLOR_BGR2GRAY),
            )
            center, _ = StereoDepth.center_measure(result)
            probe_value, probe_count = (None, 0)
            if probe is not None:
                probe_value, probe_count = StereoDepth.measure(result, probe[0], probe[1])

            writer.writerow(
                {
                    "frame": frame_index,
                    "waktu_detik": f"{frame_index / max(args.fps, 1):.3f}",
                    "valid_ratio": f"{result.valid_ratio:.4f}",
                    "jarak_tengah_cm": format_cm(calib, center),
                    "probe_u": probe[0] if probe else "",
                    "probe_v": probe[1] if probe else "",
                    "probe_cm": format_cm(calib, probe_value),
                    "probe_piksel": probe_count if probe else "",
                }
            )
            if center is not None:
                centers.append(float(center))
            valid_ratios.append(result.valid_ratio)
            last = (left, right, result)
            frame_index += 1
            if frame_index % 20 == 0:
                print(f"[info] {frame_index} frame ...")
    except KeyboardInterrupt:
        print("\n[info] dihentikan pengguna")
    finally:
        csv_handle.close()
        source.release()

    if last is None:
        print("[error] tidak ada frame yang bisa dibaca")
        return 1

    left, right, result = last
    center, _ = StereoDepth.center_measure(result)
    state = ViewState(probe=probe, valid_ratio=result.valid_ratio)
    state.center_text = (
        f"tengah: {calib.distance_text(center)}" if center is not None else "tengah: tidak ada data"
    )
    if probe is not None:
        value, _ = StereoDepth.measure(result, probe[0], probe[1])
        state.probe_text = (
            f"titik ({probe[0]},{probe[1]}): {calib.distance_text(value)}"
            if value is not None
            else f"titik ({probe[0]},{probe[1]}): tidak ada data"
        )
    canvas = Dashboard(calib).render(left, right, result, state)

    save_artifacts(
        out,
        calib,
        engine,
        left,
        right,
        result,
        canvas=canvas,
        meta={"sumber": source.label, "frame": frame_index - 1, "probe": probe},
    )

    print(f"[info] {frame_index} frame diproses")
    if centers:
        median = float(np.median(centers))
        print(f"[hasil] jarak tengah median: {median * calib.to_meters * 100:.1f} cm")
    print(f"[hasil] valid disparity rata-rata: {np.mean(valid_ratios) * 100:.1f}%")
    print(f"[hasil] disimpan di: {out.resolve()}")
    return 0


# ---------------------------------------------------------------------- main
def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.list:
        print_inventory()
        return 0

    if args.check:
        if args.calib:
            targets = [load(args.calib)]
        else:
            targets = [load(path) for path in available_calibrations()]
        if not targets:
            print(
                f"[error] belum ada kalibrasi di {CALIB_DIR}.\n"
                "Jalankan tools/capture_pairs.py lalu tools/calibrate_stereo.py, "
                "atau lihat README.md bagian 'Kalibrasi dari nol'."
            )
            return 1
        print_calibration_checks(targets)
        return 0

    try:
        calib = choose_calibration(args.calib)
        if args.fokus is None and calib.focus_value is not None:
            args.fokus = calib.focus_value
            print(f"[info] memakai fokus dari kalibrasi: {calib.focus_value}")
        engine = StereoDepth(
            calib,
            DepthConfig(
                algo=args.algo,
                num_disparities=args.num_disparities,
                min_disparity=args.min_disparity,
                block_size=args.block_size,
                min_distance_cm=args.min_jarak,
                median_filter=not args.no_median,
            ),
        )
        source = build_source(args)
    except (CalibrationError, SourceError) as exc:
        print(f"[error] {exc}")
        return 1

    if args.no_gui:
        return run_headless(args, calib, source, engine)
    return run_gui(args, calib, source, engine)


if __name__ == "__main__":
    sys.exit(main())
