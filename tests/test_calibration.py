from pathlib import Path

import numpy as np
import pytest

from stereo.calibration import CALIB_DIR, CalibrationError, available_calibrations, load

EXAMPLES = Path(__file__).resolve().parents[1] / "calib" / "examples"


def test_example_calibrations_present():
    names = [path.stem for path in EXAMPLES.glob("stereo_calibration_*.yaml")]
    assert "stereo_calibration_abrar" in names
    assert "stereo_calibration_yuke" in names


def test_examples_are_not_auto_selected():
    # Kalibrasi contoh tidak boleh muncul di daftar aplikasi.
    for path in available_calibrations():
        assert path.parent == CALIB_DIR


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


def test_checks_melaporkan_kesehatan_rektifikasi(calib):
    """--check harus menyebut area valid & rasio fokus setelah rektifikasi."""
    results = calib.check()
    assert "area valid rektifikasi ≥ 70%" in results
    assert "fx rektifikasi / fx mentah" in results
    for label in ("area valid rektifikasi ≥ 70%", "fx rektifikasi / fx mentah"):
        ok, detail = results[label]
        assert ok, f"{label}: {detail}"


def test_select_alpha_memberi_rektifikasi_wajar(calib):
    """Alpha yang dipilih harus menghasilkan fokus positif & area isi cukup."""
    from stereo.calibration import MIN_VALID_AREA, rectify_area, select_alpha

    alpha, rect = select_alpha(
        calib.mtx_left, calib.dist_left, calib.mtx_right, calib.dist_right,
        calib.image_size, calib.R, calib.T,
    )
    assert rect is not None and alpha is not None
    R1, R2, P1, P2, _Q = rect
    assert P1[0, 0] > 0
    area = rectify_area(
        calib.mtx_left, calib.dist_left, calib.mtx_right, calib.dist_right,
        R1, R2, P1, P2, calib.image_size,
    )
    assert area >= MIN_VALID_AREA


def test_load_memperbaiki_rektifikasi_yang_menyusut(tmp_path):
    """YAML dengan P1 menyusut ekstrem harus diperbaiki otomatis saat dimuat."""
    import cv2

    source = EXAMPLES / "stereo_calibration_abrar.yaml"
    target = tmp_path / "stereo_calibration_uji.yaml"
    fs = cv2.FileStorage(str(source), cv2.FILE_STORAGE_READ)
    data = {key: fs.getNode(key).mat() for key in
            ("mtx_left", "dist_left", "mtx_right", "dist_right", "R", "T",
             "R1", "R2", "P1", "P2", "Q")}
    size = fs.getNode("image_size").mat()
    fs.release()

    # Tiru rektifikasi yang menyusut 5x (bingkai hitam mendominasi).
    P1, P2 = data["P1"].copy(), data["P2"].copy()
    for P in (P1, P2):
        P[0, 0] *= 0.2
        P[1, 1] *= 0.2
        P[0, 2] -= 250.0
    data["P1"], data["P2"] = P1, P2

    out = cv2.FileStorage(str(target), cv2.FILE_STORAGE_WRITE)
    for key, value in data.items():
        out.write(key, value)
    out.write("image_size", size)
    out.write("units", "m")
    out.release()

    calib = load(target)
    assert calib.rectify_warning is not None
    assert calib.alpha_effective is not None
    assert calib.focal > 0
    assert calib.valid_area > 0.5
    assert "alpha rektifikasi otomatis" in calib.check()


def test_rasio_aspek_berbeda_ditolak(calib):
    """Kamera yang mengabaikan resolusi harus berhenti dengan pesan jelas."""
    w, h = calib.image_size
    timpang = np.zeros((720, 1280, 3), np.uint8)  # 16:9, kalibrasi 4:3
    with pytest.raises(CalibrationError):
        calib.rectify_pair(timpang, timpang)

    # Penskalaan seragam (rasio sama) tetap boleh: 1280x960 -> 640x480.
    besar = np.zeros((h * 2, w * 2, 3), np.uint8)
    kiri, kanan = calib.rectify_pair(besar, besar)
    assert kiri.shape == kanan.shape == (h, w, 3)
