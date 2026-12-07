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
    calibrate_stereo.write_yaml(path, result, (9, 6), 25.0, "uji")
    loaded = load(path)

    assert loaded.image_size == (640, 480)
    assert loaded.baseline == pytest.approx(example.baseline, rel=1e-6)
    assert loaded.units == "m"
    assert loaded.mtx_left.shape == (3, 3)
    assert loaded.P1.shape == (3, 4)
    assert loaded.Q.shape == (4, 4)
