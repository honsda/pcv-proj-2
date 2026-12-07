"""Tampilan dashboard 2x2: kiri, kanan, disparity, dan kedalaman."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import StereoCalibration
from .depth import DepthResult

PANEL_W, PANEL_H = 480, 360
MARGIN = 6
HEADER_H = 34
FOOTER_H = 46

COLORMAPS = (
    ("turbo", cv2.COLORMAP_TURBO),
    ("jet", cv2.COLORMAP_JET),
    ("inferno", cv2.COLORMAP_INFERNO),
    ("viridis", cv2.COLORMAP_VIRIDIS),
)

WHITE = (245, 245, 245)
GREY = (170, 172, 176)
DARK = (32, 34, 38)
ACCENT = (80, 210, 160)
YELLOW = (70, 220, 235)


def text(img, s, org, color=WHITE, scale=0.45, thickness=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def label(img, s, org, color=WHITE, scale=0.45, thickness=1):
    """Teks dengan latar gelap agar tetap terbaca di atas citra terang."""
    width, height = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x, y = org
    cv2.rectangle(img, (x - 4, y - height - 4), (x + width + 4, y + 4), DARK, -1)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def colorize(
    values: np.ndarray,
    valid: np.ndarray,
    lo: float,
    hi: float,
    colormap: int,
    invert: bool = False,
) -> np.ndarray:
    """Peta nilai -> citra warna; piksel tidak valid hitam."""
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros((*values.shape, 3), np.uint8)
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    if invert:
        scaled = 1.0 - scaled
    scaled[~valid] = 0.0
    out = cv2.applyColorMap((scaled * 255).astype(np.uint8), colormap)
    out[~valid] = (0, 0, 0)
    return out


@dataclass
class ViewState:
    guides: bool = True
    colormap: int = 0
    probe: tuple[int, int] | None = None
    probe_text: str = ""
    center_text: str = ""
    fps: float = 0.0
    frozen: bool = False
    valid_ratio: float = 0.0
    measure_text: str = ""
    overlay: tuple = ()


class Dashboard:
    def __init__(self, calibration: StereoCalibration):
        self.calib = calibration
        self.panel_w = PANEL_W
        self.panel_h = PANEL_H
        self.canvas_w = PANEL_W * 2 + MARGIN * 3
        self.canvas_h = HEADER_H + PANEL_H * 2 + MARGIN * 3 + FOOTER_H
        self.scale = PANEL_W / calibration.width
        self._left_origin = (MARGIN, HEADER_H + MARGIN)
        self._right_origin = (MARGIN * 2 + PANEL_W, HEADER_H + MARGIN)
        self._disp_origin = (MARGIN, HEADER_H + MARGIN * 2 + PANEL_H)
        self._depth_origin = (MARGIN * 2 + PANEL_W, HEADER_H + MARGIN * 2 + PANEL_H)

    # ------------------------------------------------------------------ render
    def render(self, left: np.ndarray, right: np.ndarray, result: DepthResult, state: ViewState):
        canvas = np.full((self.canvas_h, self.canvas_w, 3), DARK, np.uint8)

        left_tile = self._tile(left)
        right_tile = self._tile(right)
        if state.guides:
            self._draw_guides(left_tile)
            self._draw_guides(right_tile)

        disp_lo, disp_hi = result.disparity_range()
        depth_lo, depth_hi = result.depth_range()
        cmap = COLORMAPS[state.colormap % len(COLORMAPS)][1]
        disp_tile = self._tile(
            colorize(result.disparity, result.valid, disp_lo, disp_hi, cmap)
        )
        depth_tile = self._tile(
            colorize(result.depth, result.valid, depth_lo, depth_hi, cmap, invert=True)
        )

        self._blit(canvas, left_tile, self._left_origin)
        self._blit(canvas, right_tile, self._right_origin)
        self._blit(canvas, disp_tile, self._disp_origin)
        self._blit(canvas, depth_tile, self._depth_origin)

        label(canvas, "KIRI (rektifikasi)", (MARGIN + 8, HEADER_H + MARGIN + 20), WHITE)
        label(
            canvas,
            "KANAN (rektifikasi)",
            (MARGIN * 2 + PANEL_W + 8, HEADER_H + MARGIN + 20),
            WHITE,
        )
        label(
            canvas,
            "DISPARITY (px)",
            (MARGIN + 8, HEADER_H + MARGIN * 2 + PANEL_H + 20),
            WHITE,
        )
        label(
            canvas,
            f"KEDALAMAN ({self.calib.units})",
            (MARGIN * 2 + PANEL_W + 8, HEADER_H + MARGIN * 2 + PANEL_H + 20),
            WHITE,
        )

        if state.probe is not None:
            self._draw_probe(canvas, state)
        if state.overlay:
            self._draw_overlay(canvas, state)

        self._draw_header(canvas, state)
        self._draw_footer(canvas, state, disp_lo, disp_hi, depth_lo, depth_hi)
        return canvas

    def _draw_header(self, canvas: np.ndarray, state: ViewState) -> None:
        text(
            canvas,
            f"STEREO DEPTH  |  kalibrasi '{self.calib.name}'  |  "
            f"baseline {self._baseline_text()}  |  f {self.calib.focal:.0f} px  |  "
            f"{self.calib.width}x{self.calib.height}",
            (MARGIN + 2, 22),
            ACCENT,
            0.5,
        )
        right = f"FPS {state.fps:5.1f}   valid {state.valid_ratio * 100:4.1f}%"
        if state.frozen:
            right = "BEKU  |  " + right
        w = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        text(canvas, right, (self.canvas_w - MARGIN - w, 22), GREY, 0.45)

    def _draw_footer(self, canvas, state, disp_lo, disp_hi, depth_lo, depth_hi):
        y = self.canvas_h - FOOTER_H + 16
        text(canvas, state.center_text or "tengah: -", (MARGIN + 2, y), WHITE, 0.48)
        if state.probe_text:
            text(canvas, state.probe_text, (self.canvas_w // 2, y), YELLOW, 0.48)
        text(
            canvas,
            "q keluar  s simpan  spasi beku  klik ukur  r reset  g garis  c warna  "
            "m filter  a algo",
            (MARGIN + 2, y + 24),
            GREY,
            0.42,
        )
        if np.isfinite(depth_lo) and np.isfinite(depth_hi):
            legend = (
                f"disp {disp_lo:.0f}-{disp_hi:.0f} px  |  "
                f"{self.calib.distance_text(depth_hi)}..{self.calib.distance_text(depth_lo)}"
            )
            w = cv2.getTextSize(legend, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
            text(canvas, legend, (self.canvas_w - MARGIN - w, y + 24), GREY, 0.42)

    # ------------------------------------------------------------------ helper
    def _draw_overlay(self, canvas: np.ndarray, state: ViewState) -> None:
        """Gambar kotak hasil pengukuran subjek/objek pada panel kiri."""
        ox, oy = self._left_origin
        for bbox, tag, color in state.overlay:
            x0, y0, x1, y1 = bbox
            p0 = (int(ox + x0 * self.scale), int(oy + y0 * self.scale))
            p1 = (int(ox + x1 * self.scale), int(oy + y1 * self.scale))
            cv2.rectangle(canvas, p0, p1, color, 1, cv2.LINE_AA)
            if tag:
                tw = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
                ty = max(oy + tw[1] + 4, p0[1] - 4)
                cv2.rectangle(
                    canvas,
                    (p0[0], ty - tw[1] - 3),
                    (p0[0] + tw[0] + 6, ty + 3),
                    DARK,
                    -1,
                )
                text(canvas, tag, (p0[0] + 3, ty - 1), color, 0.42)
        if state.measure_text:
            size = cv2.getTextSize(state.measure_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
            y = oy + self.panel_h - size[1] - 6
            cv2.rectangle(
                canvas,
                (ox, y - 4),
                (ox + size[0] + 8, y + size[1] + 4),
                DARK,
                -1,
            )
            text(canvas, state.measure_text, (ox + 4, y + size[1] - 2), ACCENT, 0.45)

    def _baseline_text(self) -> str:
        b = self.calib.baseline
        if self.calib.units == "m":
            return f"{b * 100:.1f} cm"
        if self.calib.units == "cm":
            return f"{b:.1f} cm"
        return f"{b / 10:.1f} cm"

    def _tile(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _blit(canvas, tile, origin) -> None:
        x, y = origin
        canvas[y : y + tile.shape[0], x : x + tile.shape[1]] = tile

    def _draw_guides(self, tile: np.ndarray) -> None:
        step = max(8, int(40 * self.scale))
        for y in range(step, tile.shape[0], step):
            cv2.line(tile, (0, y), (tile.shape[1], y), (70, 200, 210), 1, cv2.LINE_AA)

    def _draw_probe(self, canvas: np.ndarray, state: ViewState) -> None:
        assert state.probe is not None
        u, v = state.probe
        for origin in (
            self._left_origin,
            self._right_origin,
            self._disp_origin,
            self._depth_origin,
        ):
            x = int(origin[0] + u * self.scale)
            y = int(origin[1] + v * self.scale)
            cv2.drawMarker(
                canvas, (x, y), YELLOW, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA
            )
            cv2.circle(canvas, (x, y), 10, YELLOW, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ mouse
    def screen_to_image(self, x: int, y: int) -> tuple[int, int] | None:
        """Ubah koordinat klik layar ke piksel citra rektifikasi (kiri)."""
        for origin in (self._left_origin, self._disp_origin, self._depth_origin):
            ox, oy = origin
            if ox <= x < ox + PANEL_W and oy <= y < oy + PANEL_H:
                u = int((x - ox) / self.scale)
                v = int((y - oy) / self.scale)
                u = min(max(u, 0), self.calib.width - 1)
                v = min(max(v, 0), self.calib.height - 1)
                return u, v
        return None
