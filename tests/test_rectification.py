import cv2
import numpy as np


def test_epipolar_rows_align_after_rectification(pipeline):
    left = pipeline["left"]
    right = pipeline["right"]

    orb = cv2.ORB_create(4000)
    kp_l, des_l = orb.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), None)
    kp_r, des_r = orb.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), None)
    assert des_l is not None and des_r is not None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for pair in matcher.knnMatch(des_l, des_r, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])

    assert len(good) > 50
    dy = np.abs(
        np.float32([kp_l[m.queryIdx].pt for m in good])[:, 1]
        - np.float32([kp_r[m.trainIdx].pt for m in good])[:, 1]
    )
    dx = np.float32([kp_l[m.queryIdx].pt for m in good])[:, 0] - np.float32(
        [kp_r[m.trainIdx].pt for m in good]
    )[:, 0]
    keep = (dx > 0) & (dx < 0.5 * left.shape[1]) & (dy < 5)
    dy = dy[keep]
    assert len(dy) > 20
    assert np.median(dy) < 1.0
    assert dy.mean() < 2.0


def test_rectification_preserves_size(pipeline):
    left = pipeline["left"]
    right = pipeline["right"]
    assert left.shape == right.shape == (480, 640, 3)


def test_rectify_check_tool_shows_before_after(calib, rendered):
    """Alat bukti rektifikasi: dy harus turun setelah rektifikasi."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import rectify_check

    left_raw, right_raw = rendered
    sebelum = rectify_check.stats(rectify_check.match_features(left_raw, right_raw))
    left, right = calib.rectify_pair(left_raw, right_raw)
    sesudah = rectify_check.stats(rectify_check.match_features(left, right))

    assert sebelum["pasangan"] > 20 and sesudah["pasangan"] > 20
    assert sesudah["median"] <= sebelum["median"]
    assert sesudah["median"] < 1.0
