import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from stereo.synth import Layer, make_layer, render_scene

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ukur_video  # noqa: E402


def test_parse_segments_valid():
    assert ukur_video.parse_segments("depan:4-9,samping:11-15") == [
        ("depan", 4.0, 9.0),
        ("samping", 11.0, 15.0),
    ]


def test_parse_segments_single_and_decimal():
    assert ukur_video.parse_segments("berdiri:8.3-23.5") == [("berdiri", 8.3, 23.5)]


def test_parse_segments_empty_text():
    assert ukur_video.parse_segments(None) is None
    assert ukur_video.parse_segments("") is None


def test_parse_segments_invalid():
    with pytest.raises(SystemExit):
        ukur_video.parse_segments("depan")
    with pytest.raises(SystemExit):
        ukur_video.parse_segments("depan:a-b")


@pytest.fixture(scope="module")
def video(tmp_path_factory, calib):
    """Video SBS: 10 frame latar kosong, 24 frame orang + kotak merah."""
    folder = tmp_path_factory.mktemp("video")
    path = folder / "rekaman.avi"

    # Jarak dipilih agar seluruh badan masuk frame pada kedua kalibrasi uji.
    jarak = 1.5 if calib.focal < 500 else 2.2
    latar = [make_layer(-2.0, -1.4, 4.0, 2.8, 3.2, seed=1, ppm=300)]
    orang = make_layer(-0.20, -0.80, 0.40, 1.20, jarak, seed=7, ppm=700)
    tex = np.zeros((220, 300, 3), np.uint8)
    tex[:] = (30, 30, 200)
    kotak = Layer(x=0.02, y=-0.42, width=0.24, height=0.18, z=jarak - 0.1, texture=tex)

    h, w = calib.height, calib.width
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w * 2, h)
    )
    assert writer.isOpened()
    for index in range(34):
        # 10 frame pertama kosong: dipakai model latar saat pengukuran.
        layers = latar if index < 10 else latar + [orang, kotak]
        kiri, kanan = render_scene(calib, layers)
        writer.write(np.hstack([kiri, kanan]))
    writer.release()

    warna = folder / "warna.json"
    warna.write_text(
        json.dumps(
            {"h_min": 0, "h_max": 10, "s_min": 120, "v_min": 80, "s_max": 255, "v_max": 255}
        ),
        "utf-8",
    )
    return {"path": path, "folder": folder, "warna": warna}


def test_ukur_video_end_to_end(video, calib, tmp_path, capsys):
    kode = ukur_video.main(
        [
            "--calib",
            str(calib.path),
            "--sbs",
            str(video["path"]),
            "--bg-seconds",
            "0.2",
            "--segmen",
            "berdiri:0.4-1.1",
            "--warna",
            str(video["warna"]),
            "--out",
            str(tmp_path / "hasil"),
            "--no-video",
        ]
    )
    assert kode == 0

    ringkasan = json.loads((tmp_path / "hasil" / "rekaman_ringkasan.json").read_text("utf-8"))
    segmen = ringkasan["segmen"]["berdiri"]
    assert segmen["frame"] > 5
    assert segmen["tinggi_cm"] == pytest.approx(120.0, rel=0.12)
    assert segmen["objek_panjang_cm"] >= segmen["objek_pendek_cm"]
    assert segmen["objek_panjang_cm"] == pytest.approx(24.0, rel=0.15)
    assert segmen["objek_pendek_cm"] == pytest.approx(18.0, rel=0.15)

    csv_text = (tmp_path / "hasil" / "rekaman_per_frame.csv").read_text("utf-8")
    assert csv_text.splitlines()[0].startswith("frame,waktu_detik,segmen")
    assert len(csv_text.splitlines()) > 5


def test_evaluasi_menulis_laporan(video, tmp_path, calib):
    sys.path.insert(0, str(ROOT / "tools"))
    import evaluasi

    assert (
        ukur_video.main(
            [
                "--calib",
                str(calib.path),
                "--sbs",
                str(video["path"]),
                "--bg-seconds",
                "0.2",
                "--segmen",
                "berdiri:0.4-1.1",
                "--warna",
                str(video["warna"]),
                "--out",
                str(tmp_path / "hasil"),
                "--no-video",
            ]
        )
        == 0
    )

    gt = tmp_path / "gt.json"
    gt.write_text(
        json.dumps(
            {
                "pembanding": [
                    {
                        "nama": "Tinggi subjek",
                        "asli_cm": 120,
                        "segmen": "berdiri",
                        "ukuran": "tinggi_cm",
                    }
                ]
            }
        ),
        "utf-8",
    )
    md = tmp_path / "evaluasi.md"
    kode = evaluasi.main(
        [
            "--ringkasan",
            str(tmp_path / "hasil" / "rekaman_ringkasan.json"),
            "--gt",
            str(gt),
            "--md",
            str(md),
        ]
    )
    assert kode == 0
    isi = md.read_text("utf-8")
    assert "Tinggi subjek" in isi
    assert "MAE" in isi and "MAPE" in isi