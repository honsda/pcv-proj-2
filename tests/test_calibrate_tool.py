import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
for path in (ROOT, TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import calibrate_stereo  # noqa: E402

from stereo.calibration import load  # noqa: E402


def test_object_grid_in_meters():
    grid = calibrate_stereo.object_grid((9, 6), 0.025)
    assert grid.shape == (54, 3)
    assert grid[:, 2].max() == 0.0
    assert grid[:, 0].max() == 8 * 0.025
    assert grid[:, 1].max() == 5 * 0.025


def test_write_yaml_roundtrip(tmp_path):
    example = load(ROOT / "calib" / "examples" / "stereo_calibration_abrar.yaml")
    result = calibrate_stereo.StereoResult(
        K1=example.mtx_left,
        D1=example.dist_left,
        K2=example.mtx_right,
        D2=example.dist_right,
        R=example.R,
        T=example.T,
        E=np.eye(3),
        F=np.eye(3),
        R1=example.R1,
        R2=example.R2,
        P1=example.P1,
        P2=example.P2,
        Q=example.Q,
        image_size=example.image_size,
        rms_left=0.1,
        rms_right=0.2,
        rms_stereo=0.3,
        epipolar_mean=0.1,
        epipolar_max=0.4,
        used=18,
    )

    path = tmp_path / "stereo_calibration_uji.yaml"
    calibrate_stereo.write_yaml(path, result, (9, 6), 25.0, "uji", focus_value=410)
    loaded = load(path)

    assert loaded.image_size == (640, 480)
    assert loaded.focus_value == 410
    assert loaded.baseline == pytest.approx(example.baseline, rel=1e-6)
    assert loaded.units == "m"
    assert loaded.mtx_left.shape == (3, 3)
    assert loaded.P1.shape == (3, 4)
    assert loaded.Q.shape == (4, 4)


def test_cakupan_papan_dihitung_dari_lebar_sudut():
    """Cakupan papan = lebar sudut terluar / lebar frame (penjaga ambil gambar)."""
    import numpy as np
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from capture_pairs import GOOD_COVERAGE, MIN_COVERAGE, coverage

    cols, rows = 8, 6
    grid = np.zeros((rows, cols, 1, 2), np.float32)
    for r in range(rows):
        for c in range(cols):
            grid[r, c, 0] = (100 + c * 40, 100 + r * 40)  # 7 * 40 = 280 px lebar
    assert abs(coverage(grid, (cols, rows), 640) - 280 / 640) < 1e-6

    # Papan kecil (seperti rekaman 90-250 cm pada papan 25 mm) -> di bawah batas.
    kecil = grid.copy()
    kecil[:, :, 0, 0] = 100 + np.arange(cols) * 5  # lebar 35 px
    assert coverage(kecil, (cols, rows), 640) < MIN_COVERAGE
    assert MIN_COVERAGE < GOOD_COVERAGE


def test_read_focus_file(tmp_path):
    import json

    path = tmp_path / "focus.json"
    path.write_text(json.dumps({"kiri": 410, "kanan": 410, "mode": "lock"}), encoding="utf-8")
    assert calibrate_stereo.read_focus_file(path) == 410

    path.write_text(json.dumps({"kiri": 400, "kanan": 420}), encoding="utf-8")
    assert calibrate_stereo.read_focus_file(path) == 410

    path.write_text(json.dumps({"kiri": 0, "kanan": 0, "mode": "auto"}), encoding="utf-8")
    assert calibrate_stereo.read_focus_file(path) is None

    path.write_text(json.dumps({"kiri": -1, "kanan": -1}), encoding="utf-8")
    assert calibrate_stereo.read_focus_file(path) is None
    assert calibrate_stereo.read_focus_file(tmp_path / "tidak-ada.json") is None
