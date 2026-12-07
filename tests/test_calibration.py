import numpy as np
import pytest

from stereo.calibration import CalibrationError, available_calibrations, load


def test_both_calibrations_present():
    names = [path.stem.removeprefix("stereo_calibration_") for path in available_calibrations()]
    assert "abrar" in names
    assert "yuke" in names


def test_matrix_shapes(calib):
    assert calib.mtx_left.shape == (3, 3)
    assert calib.mtx_right.shape == (3, 3)
    assert calib.R.shape == (3, 3)
    assert calib.T.shape == (3, 1)
    assert calib.P1.shape == (3, 4)
    assert calib.P2.shape == (3, 4)
    assert calib.Q.shape == (4, 4)
    assert calib.image_size == (640, 480)
    assert calib.width == 640 and calib.height == 480


def test_rectification_maps(calib):
    map_x, map_y = calib._maps_left
    assert map_x.shape == (480, 640)
    assert map_y.shape == (480, 640)
    assert np.isfinite(map_x).all()
    assert calib.valid_mask.shape == (480, 640)


def test_baseline_values(calib):
    # abrar memakai meter, yuke memakai sentimeter.
    expected = {"abrar": 0.1054, "yuke": 10.3572}
    assert calib.baseline == pytest.approx(expected[calib.name], abs=1e-2)


def test_units_and_distance_text(calib):
    if calib.name == "abrar":
        assert calib.units == "m"
        assert calib.distance_text(1.5) == "1.50 m"
        assert calib.to_meters == 1.0
    else:
        assert calib.units == "cm"
        assert calib.distance_text(150.0) == "1.50 m"
        assert calib.distance_text(40.0) == "40.0 cm"
        assert calib.to_meters == 0.01


def test_checks_pass(calib):
    results = calib.check()
    failed = {name: detail for name, (ok, detail) in results.items() if not ok}
    assert not failed, failed


def test_unknown_calibration_message():
    with pytest.raises(CalibrationError):
        load("tidak-ada")
