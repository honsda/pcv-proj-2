"""Buat pasangan citra stereo sintetis (tanpa kamera) untuk uji cepat.

Alat ini memakai kalibrasi contoh di ``calib/examples/``. Untuk pengukuran
sungguhan, tetap kalibrasi kamera sendiri dengan ``tools/calibrate_stereo.py``.

Contoh:
    python tools/make_demo_images.py --out out/demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.calibration import load  # noqa: E402
from stereo.synth import demo_pair  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calib",
        default=str(Path(__file__).resolve().parents[1] / "calib" / "examples" / "stereo_calibration_abrar.yaml"),
        help="path YAML (default: kalibrasi contoh untuk uji)",
    )
    parser.add_argument("--out", default="out/demo", help="folder keluaran")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    calib = load(args.calib)
    left, right = demo_pair(calib, seed=args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    left_path = out / f"demo_{calib.name}_left.png"
    right_path = out / f"demo_{calib.name}_right.png"
    cv2.imwrite(str(left_path), left)
    cv2.imwrite(str(right_path), right)
    print(f"Kalibrasi : {calib.name} ({calib.units}, baseline {calib.baseline:.4f})")
    print(f"Kiri      : {left_path}")
    print(f"Kanan     : {right_path}")
    print("\nJalankan:")
    print(f'  python main.py --calib "{calib.path}" --left {left_path} --right {right_path}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
