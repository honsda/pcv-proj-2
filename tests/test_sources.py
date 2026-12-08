import cv2
import numpy as np

from stereo.sources import PairSource, SplitSource, Stream, parse_focus


def test_parse_focus_modes():
    assert parse_focus("auto") == "auto"
    assert parse_focus("LOCK") == "lock"
    assert parse_focus("410") == 410
    assert parse_focus(0) == 0
    assert parse_focus(None) is None
    assert parse_focus("off") is None


def make_sbs_video(path, frames=4, size=(1280, 480)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    assert writer.isOpened()
    frame = np.zeros((size[1], size[0], 3), np.uint8)
    frame[:, : size[0] // 2] = (0, 0, 255)   # merah (BGR)
    frame[:, size[0] // 2 :] = (255, 0, 0)   # biru
    for _ in range(frames):
        writer.write(frame)
    writer.release()


def test_split_video_reads_halves_and_stops(tmp_path):
    path = tmp_path / "sbs.avi"
    make_sbs_video(path, frames=4)

    source = SplitSource(Stream(path, loop=False), "h")
    assert source.static is False

    pairs = []
    while True:
        pair = source.read()
        if pair is None:
            break
        pairs.append(pair)
    source.release()

    assert len(pairs) == 4
    left, right = pairs[0]
    assert left.shape == (480, 640, 3)
    assert right.shape == (480, 640, 3)
    assert left[..., 2].mean() > 200  # merah
    assert right[..., 0].mean() > 200  # biru


def test_image_pair_source(tmp_path):
    left = np.zeros((30, 40, 3), np.uint8)
    left[:] = (10, 20, 30)
    right = np.zeros((30, 40, 3), np.uint8)
    right[:] = (40, 50, 60)
    left_path = tmp_path / "l.png"
    right_path = tmp_path / "r.png"
    cv2.imwrite(str(left_path), left)
    cv2.imwrite(str(right_path), right)

    source = PairSource(Stream(left_path), Stream(right_path))
    assert source.static is True
    pair = source.read()
    assert pair is not None
    a, b = pair
    assert np.array_equal(a, left)
    assert np.array_equal(b, right)
    # berkas gambar statis: dibaca berulang
    assert source.read() is not None
    source.release()
