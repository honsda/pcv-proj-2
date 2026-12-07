import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from stereo.calibration import load  # noqa: E402
from stereo.depth import DepthConfig, StereoDepth  # noqa: E402
from stereo.synth import make_layer, render_scene  # noqa: E402

EXAMPLES = ROOT / "calib" / "examples"


@pytest.fixture(scope="session", params=["abrar", "yuke"])
def calib(request):
    # File di calib/examples hanya untuk pengujian, tidak dipakai aplikasi.
    return load(EXAMPLES / f"stereo_calibration_{request.param}.yaml")


@pytest.fixture(scope="session")
def rendered(calib):
    """Bidang 1.2 m di tengah + dinding 3 m di belakang."""
    layers = [
        make_layer(-1.6, -1.1, 3.2, 2.2, 3.0, seed=11),
        make_layer(-0.30, -0.30, 0.60, 0.60, 1.20, seed=12),
    ]
    return render_scene(calib, layers)


@pytest.fixture(scope="session")
def pipeline(calib, rendered):
    left, right = calib.rectify_pair(*rendered)
    engine = StereoDepth(calib, DepthConfig())
    result = engine.compute(
        cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(right, cv2.COLOR_BGR2GRAY),
    )
    return {
        "calib": calib,
        "left": left,
        "right": right,
        "engine": engine,
        "result": result,
    }
