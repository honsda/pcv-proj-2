import cv2
import numpy as np
import pytest

from stereo.depth import DepthConfig, StereoDepth
from stereo.measure import (
    BackgroundModel,
    clean_mask,
    hsv_mask,
    load_hsv,
    measure_object,
    measure_subject,
    pixel_to_cm,
    robust_bbox,
    save_hsv,
    summarize,
)
from stereo.synth import Layer, make_layer, render_scene

# Orang 1.20 m pada 1.5 m dan kotak 24x18 cm pada 1.4 m (skenario tugas).
WARNA_OBJEK = (np.array([0, 120, 80], np.uint8), np.array([10, 255, 255], np.uint8))


@pytest.fixture(scope="module")
def scene(calib):
    """Orang 1.2 m + kotak 24x18 cm di depan dinding 3,2 m.

    Jarak dipilih agar seluruh badan masuk frame pada kedua kalibrasi uji
    (kalibrasi 'abrar' punya sudut pandang vertikal lebih sempit).
    """
    jarak_orang = 1.5 if calib.focal < 500 else 2.2
    jarak_kotak = jarak_orang - 0.1
    latar = [make_layer(-2.0, -1.4, 4.0, 2.8, 3.2, seed=1, ppm=300)]
    orang = make_layer(-0.20, -0.80, 0.40, 1.20, jarak_orang, seed=7, ppm=700)
    tex = np.zeros((220, 300, 3), np.uint8)
    tex[:] = (30, 30, 200)  # BGR merah
    kotak = Layer(
        x=0.02, y=-0.42, width=0.24, height=0.18, z=jarak_kotak, texture=tex
    )

    kosong = calib.rectify_pair(*render_scene(calib, latar))
    isi = calib.rectify_pair(*render_scene(calib, latar + [orang, kotak]))
    engine = StereoDepth(calib, DepthConfig())
    result = engine.compute(
        cv2.cvtColor(isi[0], cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(isi[1], cv2.COLOR_BGR2GRAY),
    )
    return {
        "kosong": kosong[0],
        "kiri": isi[0],
        "kanan": isi[1],
        "result": result,
        "jarak_orang_m": jarak_orang,
        "jarak_kotak_m": jarak_kotak,
    }


@pytest.fixture(scope="module")
def background(scene):
    model = BackgroundModel(warmup_frames=5)
    for _ in range(6):
        model.learn(scene["kosong"])
    return model


def test_pixel_to_cm_scales_with_depth(calib):
    # 100 px pada 1 m dengan f 500 px -> 20 cm
    nilai = pixel_to_cm(calib, 1.0 / calib.to_meters, 100.0, "y")
    f = calib.focal_y
    harapan = 100.0 * 1.0 / f * 100.0
    assert nilai == pytest.approx(harapan, rel=1e-6)


def test_background_model_ready_and_reset(scene):
    model = BackgroundModel(warmup_frames=5)
    for _ in range(5):
        model.learn(scene["kosong"])
    assert model.ready
    assert model.frames == 5
    assert (model.foreground(scene["kiri"]) > 0).any()
    model.reset()
    assert not model.ready
    assert model.frames == 0


def test_background_finds_person(scene, background):
    mask = clean_mask(background.foreground(scene["kiri"]))
    assert (mask > 0).sum() > 0.03 * mask.size
    box = robust_bbox(mask)
    assert box is not None
    x0, y0, x1, y1 = box
    assert y1 - y0 > 0.3 * scene["kiri"].shape[0]


def test_measure_subject_height_close_to_truth(calib, scene, background):
    hasil = measure_subject(scene["kiri"], scene["result"], calib, background)
    assert hasil is not None
    assert hasil.height_cm == pytest.approx(120.0, rel=0.10)
    # Tanpa koreksi jarak, SGBM masih bias ~1 piksel di disparitas kecil
    # (lihat tools/kalibrasi_jarak.py); toleransi dibuat 12%.
    assert hasil.distance_cm == pytest.approx(scene["jarak_orang_m"] * 100, rel=0.12)
    assert hasil.height_px > 0 and hasil.depth_px > 0
    assert hasil.bbox[1] > 0, "kepala terpotong: adegan uji tidak masuk frame"


def test_measure_object_size_close_to_truth(calib, scene):
    lower, upper = WARNA_OBJEK
    hasil = measure_object(scene["kiri"], scene["result"], calib, lower, upper)
    assert hasil is not None
    sisi = sorted([hasil.width_cm, hasil.height_cm])
    assert sisi[0] == pytest.approx(18.0, rel=0.12)
    assert sisi[1] == pytest.approx(24.0, rel=0.12)
    assert hasil.distance_cm == pytest.approx(scene["jarak_kotak_m"] * 100, rel=0.08)


def test_measure_returns_none_without_target(calib, scene):
    lower = np.array([40, 200, 200], np.uint8)  # hijau terang, tidak ada di scene
    upper = np.array([60, 255, 255], np.uint8)
    assert measure_object(scene["kiri"], scene["result"], calib, lower, upper) is None


def test_hsv_mask_and_roundtrip(tmp_path):
    frame = np.zeros((40, 40, 3), np.uint8)
    frame[:, :20] = (0, 0, 255)  # merah
    lower, upper = WARNA_OBJEK
    mask = hsv_mask(frame, lower, upper)
    assert (mask > 0).sum() == pytest.approx(20 * 40, rel=0.05)

    path = save_hsv(tmp_path / "warna.json", lower, upper)
    bawah, atas = load_hsv(path)
    assert bawah.tolist() == lower.tolist()
    assert atas.tolist() == upper.tolist()


def test_summarize_uses_median(calib, scene, background):
    hasil = measure_subject(scene["kiri"], scene["result"], calib, background)
    assert hasil is not None
    obj = measure_object(scene["kiri"], scene["result"], calib, *WARNA_OBJEK)
    assert obj is not None

    ringkasan = summarize("depan", 4, [hasil] * 4, [obj] * 4, [0.5, 0.5, 0.4, 0.4])
    assert ringkasan.nama == "depan"
    assert ringkasan.frame == 4
    assert ringkasan.tinggi_cm == pytest.approx(hasil.height_cm)
    assert ringkasan.tinggi_std_cm == pytest.approx(0.0)
    assert ringkasan.objek_panjang_cm >= ringkasan.objek_pendek_cm
    assert 0.4 <= ringkasan.valid_ratio <= 0.5

    kosong = summarize("kosong", 0, [], [], [])
    assert kosong.tinggi_cm is None
    assert kosong.as_dict()["nama"] == "kosong"