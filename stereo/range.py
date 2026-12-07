"""Koreksi bias jarak: mencari ``delta`` dan baseline efektif ``B'``.

Rumus kalibrasi ``Z = f B / d`` masih bias untuk jarak jauh bila semua gambar
kalibrasi diambil dekat (bias disparity ~1-3 px). Bias itu dimodelkan sebagai
offset disparity konstan sehingga:

    Z = f * B' / (d + delta)

Karena ``1/Z`` linear terhadap ``d``:

    1/Z = d / (f B') + delta / (f B')

maka regresi linear ``1/Z`` atas ``d`` dari beberapa jarak yang diukur manual
memberi ``B' = 1/(slope * f)`` dan ``delta = intercept / slope``.

Modul ini murni numpy supaya mudah diuji tanpa kamera.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MIN_SAMPLES = 3


@dataclass
class RangeFit:
    """Hasil regresi koreksi jarak."""

    focal: float
    baseline: float
    baseline_corrected: float
    delta_px: float
    slope: float
    intercept: float
    samples: list[dict] = field(default_factory=list)
    rel_error_before: float = 0.0
    rel_error_after: float = 0.0

    def predict(self, disparity_px):
        """Jarak (satuan kalibrasi) memakai parameter hasil regresi."""
        d = np.asarray(disparity_px, np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.focal * self.baseline_corrected) / (d + self.delta_px)

    def rows(self) -> list[dict]:
        """Tabel per titik ukur: jarak asli, disparity, Z tanpa/dengan koreksi."""
        out = []
        for item in self.samples:
            z_true = float(item["jarak"])
            d = float(item["disparity_px"])
            before = float(self.focal * self.baseline / d)
            after = float(self.predict(d))
            out.append(
                {
                    "jarak": z_true,
                    "jarak_cm": float(item.get("jarak_cm", z_true)),
                    "disparity_px": d,
                    "tanpa_koreksi": before,
                    "dengan_koreksi": after,
                    "galat_tanpa": (before - z_true) / z_true * 100.0,
                    "galat_dengan": (after - z_true) / z_true * 100.0,
                }
            )
        return out


def fit_range(
    samples: list[dict], focal: float, baseline: float, min_samples: int = MIN_SAMPLES
) -> RangeFit:
    """Regresi ``1/Z = a*d + b`` dari sampel ``{"jarak": Z, "disparity_px": d}``.

    ``jarak`` memakai satuan kalibrasi (biasanya cm/m) dan ``baseline`` juga.
    """
    if len(samples) < min_samples:
        raise ValueError(
            f"Butuh minimal {min_samples} titik ukur, hanya ada {len(samples)}."
        )
    if focal <= 0:
        raise ValueError("fokus harus positif")

    z = np.array([float(item["jarak"]) for item in samples], np.float64)
    d = np.array([float(item["disparity_px"]) for item in samples], np.float64)
    if np.any(z <= 0) or np.any(d <= 0):
        raise ValueError("jarak dan disparity harus positif")

    inv_z = 1.0 / z
    slope, intercept = np.polyfit(d, inv_z, 1)
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError(
            "Regresi gagal (slope <= 0). Pastikan disparity makin kecil saat jarak "
            "makin besar."
        )

    baseline_corrected = 1.0 / (slope * focal)
    delta_px = float(intercept / slope)

    fit = RangeFit(
        focal=float(focal),
        baseline=float(baseline),
        baseline_corrected=float(baseline_corrected),
        delta_px=delta_px,
        slope=float(slope),
        intercept=float(intercept),
        samples=[dict(item) for item in samples],
    )
    before = focal * baseline / d
    after = fit.predict(d)
    fit.rel_error_before = float(np.mean(np.abs(before - z) / z) * 100.0)
    fit.rel_error_after = float(np.mean(np.abs(after - z) / z) * 100.0)
    return fit
