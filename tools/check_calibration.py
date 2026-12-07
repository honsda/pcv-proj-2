"""Cek konsistensi parameter kalibrasi stereo.

Contoh:
    python tools/check_calibration.py
    python tools/check_calibration.py --calib yuke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo.calibration import available_calibrations, load  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib", help="nama kalibrasi atau path YAML")
    args = parser.parse_args()

    paths = [Path(args.calib)] if args.calib else available_calibrations()
    if not paths:
        print(
            "Belum ada kalibrasi di folder calib/.\n"
            "Jalankan tools/capture_pairs.py lalu tools/calibrate_stereo.py, "
            "atau lihat README.md."
        )
        return 1

    for path in paths:
        calib = load(path)
        print(f"\n=== {calib.name}: {calib.path.name} ===")
        print(
            f"citra {calib.width}x{calib.height} | baseline {calib.baseline:.4f} "
            f"{calib.units} | fokus {calib.focal:.2f} px"
        )
        failed = 0
        for label, (ok, detail) in calib.check().items():
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {label}: {detail}")
            failed += not ok
        print(f"  hasil: {'semua lolos' if not failed else f'{failed} gagal'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
