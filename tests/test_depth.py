import json

import numpy as np
import pytest

from stereo.depth import DepthConfig, StereoDepth
from stereo.export import save_artifacts


def test_rendered_pair(rendered):
    left, right = rendered
    assert left.shape == right.shape == (480, 640, 3)
    assert not np.array_equal(left, right)


def test_disparity_is_finite_inside_valid(pipeline):
    result = pipeline["result"]
    calib = pipeline["calib"]
    valid = result.valid
    assert valid.mean() > 0.2
    assert np.isfinite(result.disparity[valid]).all()
    assert (result.disparity[valid] > 0).all()


def test_depth_follows_focal_baseline_formula(pipeline):
    calib = pipeline["calib"]
    result = pipeline["result"]
    expected = calib.focal * calib.baseline / result.disparity[result.valid]
    assert np.allclose(result.depth[result.valid], expected, rtol=1e-4)


def test_plane_reprojects_to_true_depth(pipeline):
    """Titik pada bidang 1.2 m harus kembali ke Z=1.2 m setelah rektifikasi."""
    calib = pipeline["calib"]
    engine = pipeline["engine"]
    result = pipeline["result"]
    fx, fy = calib.P1[0, 0], calib.P1[1, 1]
    cx, cy = calib.P1[0, 2], calib.P1[1, 2]
    z_units = 1.20 / calib.to_meters

    checked = 0
    for x in (-0.15, 0.0, 0.15):
        # Proyeksikan titik 3D yang diketahui ke citra rektifikasi kiri.
        point = np.array([x / calib.to_meters, 0.0, z_units])
        projected = calib.P1 @ np.append(calib.R1 @ point, 1.0)
        u, v = int(round(projected[0] / projected[2])), int(round(projected[1] / projected[2]))
        z, count = engine.measure(result, u, v)
        if z is None:
            continue
        point_rect = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
        point_left = calib.R1.T @ point_rect
        depth_m = point_left[2] * calib.to_meters
        assert depth_m == pytest.approx(1.20, abs=0.05), (u, v, depth_m)
        checked += 1
    assert checked >= 2


def test_center_measure(pipeline):
    z, count = StereoDepth.center_measure(pipeline["result"])
    assert z is not None and count > 1000
    assert z > 0


def test_measure_on_empty_corner(pipeline):
    z, count = StereoDepth.measure(pipeline["result"], 2, 2)
    assert z is None
    assert count == 0


def test_reconfigure_changes_config(pipeline):
    calib = pipeline["calib"]
    engine = StereoDepth(calib, DepthConfig())
    engine.reconfigure(num_disparities=64, median_filter=False)
    assert engine.config.num_disparities == 64
    assert engine.config.median_filter is False


def test_artifacts_and_ply(pipeline, tmp_path):
    calib = pipeline["calib"]
    engine = pipeline["engine"]
    left = pipeline["left"]
    right = pipeline["right"]
    result = pipeline["result"]

    out = save_artifacts(tmp_path / "run", calib, engine, left, right, result,
                         meta={"sumber": "test"})
    for name in (
        "left_rectified.png",
        "right_rectified.png",
        "disparity.png",
        "depth.png",
        "data.npz",
        "cloud.ply",
        "info.json",
    ):
        assert (out / name).is_file(), name

    info = json.loads((out / "info.json").read_text("utf-8"))
    assert info["kalibrasi"] == calib.name
    assert info["meta"]["sumber"] == "test"

    with open(out / "cloud.ply", "rb") as handle:
        header = handle.read(400).decode("ascii", "ignore")
    assert header.startswith("ply\nformat binary_little_endian")
    count = int(header.split("element vertex ")[1].split("\n")[0])
    assert count > 1000


def test_num_disparities_otomatis_dari_jarak_minimum(calib):
    """numDisparities 0 = hitung sendiri dari jarak terdekat yang diukur."""
    near = StereoDepth(calib, DepthConfig(num_disparities=0, min_distance_cm=50.0))
    far = StereoDepth(calib, DepthConfig(num_disparities=0, min_distance_cm=200.0))

    for engine in (near, far):
        num = engine.config.num_disparities
        assert num % 16 == 0
        assert 16 <= num <= 256

    # Semakin dekat jarak minimum, semakin lebar rentang disparity.
    assert near.config.num_disparities > far.config.num_disparities

    # Nilai eksplisit tetap dihormati (tidak ditimpa mode otomatis).
    fixed = StereoDepth(calib, DepthConfig(num_disparities=64))
    assert fixed.config.num_disparities == 64
