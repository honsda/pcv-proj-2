"""Sumber citra stereo: dua kamera, satu kamera split, atau file gambar/video."""

from __future__ import annotations

import os
from pathlib import Path

import cv2

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".ppm"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}


class SourceError(RuntimeError):
    """Kamera / file tidak bisa dibuka."""


def is_image(spec) -> bool:
    return isinstance(spec, (str, Path)) and Path(spec).suffix.lower() in IMAGE_SUFFIXES


def is_video(spec) -> bool:
    return isinstance(spec, (str, Path)) and Path(spec).suffix.lower() in VIDEO_SUFFIXES


def list_cameras() -> list[tuple[int, str]]:
    """Daftar kamera DirectShow (kalau pygrabber terpasang)."""
    try:
        from pygrabber.dshow_graph import FilterGraph

        return list(enumerate(FilterGraph().get_input_devices()))
    except Exception:
        return []


def camera_hint() -> str:
    cams = list_cameras()
    if not cams:
        return "Tidak ada kamera yang terdeteksi (install pygrabber untuk daftar nama)."
    lines = ["Kamera terdeteksi:"] + [f"  {i}  {name}" for i, name in cams]
    return "\n".join(lines)


def resolve_camera_index(spec: int | str) -> int:
    """Ubah nama kamera ("OBS Virtual Camera") atau index menjadi index."""
    if isinstance(spec, int):
        return spec
    text = str(spec).strip()
    if text.isdigit():
        return int(text)
    cams = list_cameras()
    lowered = text.lower()
    for index, name in cams:
        if name.lower() == lowered:
            return index
    for index, name in cams:
        if lowered in name.lower():
            return index
    raise SourceError(f"Kamera '{spec}' tidak ditemukan.\n{camera_hint()}")


def open_camera(
    spec: int | str, width: int, height: int, fps: int = 30, focus: int | None = None
) -> cv2.VideoCapture:
    """Buka kamera dengan MJPG 640x480 (dua kamera USB biasanya butuh MJPG)."""
    index = resolve_camera_index(spec)
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    cap = None
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            break
        cap.release()
    if cap is None or not cap.isOpened():
        raise SourceError(
            f"Kamera {spec} tidak bisa dibuka.\n{camera_hint()}\n"
            f"Contoh: python main.py --left 0 --right 1"
        )

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Autofokus harus mati: kalau fokus berubah setelah kalibrasi, matriks K
    # tidak berlaku lagi dan disparitas jadi kacau (mayoritas piksel hitam).
    if not cap.set(cv2.CAP_PROP_AUTOFOCUS, 0):
        print(
            f"[info] autofokus kamera {index} tidak bisa dimatikan lewat OpenCV; "
            "matikan manual bila disparitas tidak stabil"
        )
    if focus is not None and not cap.set(cv2.CAP_PROP_FOCUS, int(focus)):
        print(f"[info] kamera {index} menolak nilai fokus {focus}")
    return cap


class Stream:
    """Satu aliran citra: kamera, file video (bisa di-loop), atau satu gambar."""

    def __init__(
        self,
        spec,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        loop: bool = True,
        focus: int | None = None,
    ):
        self.spec = spec
        self.loop = loop
        self._image: np.ndarray | None = None
        self._cap: cv2.VideoCapture | None = None

        if is_image(spec):
            image = cv2.imread(str(spec), cv2.IMREAD_COLOR)
            if image is None:
                raise SourceError(f"Gambar tidak bisa dibaca: {spec}")
            self._image = image
            self.kind = "gambar"
        elif is_video(spec) or isinstance(spec, Path):
            self._cap = cv2.VideoCapture(str(spec))
            if not self._cap.isOpened():
                raise SourceError(f"Video tidak bisa dibuka: {spec}")
            self.kind = "video"
        else:
            self._cap = open_camera(spec, width, height, fps, focus)
            self.kind = f"kamera {spec}"

    @property
    def static(self) -> bool:
        return self._image is not None

    def read(self) -> np.ndarray | None:
        if self._image is not None:
            return self._image.copy()
        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok and self.kind == "video" and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        return frame if ok else None

    def describe(self) -> str:
        return str(self.spec)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()


class StereoSource:
    """Antarmuka sumber sepasang citra (kiri, kanan)."""

    label = "stereo"
    static = False

    def read(self) -> tuple[np.ndarray, np.ndarray] | None:
        raise NotImplementedError

    def release(self) -> None:
        pass


class PairSource(StereoSource):
    """Dua Stream terpisah (dua kamera atau dua file)."""

    def __init__(self, left: Stream, right: Stream):
        self.left = left
        self.right = right
        self.label = f"kiri={left.describe()} | kanan={right.describe()}"

    @property
    def static(self) -> bool:
        return self.left.static and self.right.static

    def read(self):
        left = self.left.read()
        right = self.right.read()
        if left is None or right is None:
            return None
        return left, right

    def release(self) -> None:
        self.left.release()
        self.right.release()


class SplitSource(StereoSource):
    """Satu aliran citra yang berisi kiri|kanan (atau atas/bawah)."""

    def __init__(self, stream: Stream, layout: str = "h"):
        self.stream = stream
        self.layout = layout
        self.label = f"split {layout} dari {stream.describe()}"

    @property
    def static(self) -> bool:
        return self.stream.static

    def read(self):
        frame = self.stream.read()
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if self.layout == "v":
            half = h // 2
            if half < 2:
                raise SourceError("Frame terlalu pendek untuk split vertikal")
            return frame[:half], frame[half : half * 2]
        half = w // 2
        if half < 2:
            raise SourceError("Frame terlalu sempit untuk split horizontal")
        return frame[:, :half], frame[:, half : half * 2]

    def release(self) -> None:
        self.stream.release()


class ArrayPairSource(StereoSource):
    """Pasangan citra statis (dipakai test / demo tanpa kamera)."""

    def __init__(self, left: np.ndarray, right: np.ndarray):
        self.left = left
        self.right = right
        self.label = "pasangan citra statis"

    def read(self):
        return self.left, self.right

    def set(self, left: np.ndarray, right: np.ndarray) -> None:
        self.left, self.right = left, right
