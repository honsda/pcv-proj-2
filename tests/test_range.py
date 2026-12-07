import numpy as np
import pytest

from stereo.range import fit_range


def make_samples(baseline, delta, focal, distances):
    """Buat sampel sintetis dari model Z = f * B / (d + delta)."""
    rows = []
    for z in distances:
        d = focal * baseline / z - delta
        rows.append({"jarak": z, "jarak_cm": z * 100.0, "disparity_px": d})
    return rows


def test_fit_range_recovers_known_parameters():
    focal, baseline, delta = 600.0, 0.10, 3.2
    distances = [1.0, 1.5, 2.0, 2.5, 3.0]
    samples = make_samples(baseline, delta, focal, distances)

    fit = fit_range(samples, focal, baseline)

    assert fit.baseline_corrected == pytest.approx(baseline, rel=1e-3)
    assert fit.delta_px == pytest.approx(delta, abs=1e-3)
    assert fit.rel_error_after < 0.1
    assert fit.rel_error_after < fit.rel_error_before


def test_fit_range_predict_matches_model():
    focal, baseline, delta = 600.0, 0.10, 3.2
    samples = make_samples(baseline, delta, focal, [1.0, 2.0, 3.0])
    fit = fit_range(samples, focal, baseline)

    true_z = 2.4
    true_d = focal * baseline / true_z - delta
    assert fit.predict(true_d) == pytest.approx(true_z, rel=1e-3)


def test_fit_range_needs_three_samples():
    samples = [{"jarak": 1.0, "disparity_px": 60.0}, {"jarak": 2.0, "disparity_px": 30.0}]
    with pytest.raises(ValueError):
        fit_range(samples, 600.0, 0.10)


def test_fit_range_rejects_non_positive_disparity():
    samples = [
        {"jarak": 1.0, "disparity_px": 60.0},
        {"jarak": 2.0, "disparity_px": 30.0},
        {"jarak": 3.0, "disparity_px": 0.0},
    ]
    with pytest.raises(ValueError):
        fit_range(samples, 600.0, 0.10)


def test_rows_report_error_before_and_after():
    focal, baseline, delta = 600.0, 0.10, 3.2
    samples = make_samples(baseline, delta, focal, [1.0, 1.5, 2.0])
    fit = fit_range(samples, focal, baseline)

    rows = fit.rows()
    assert len(rows) == len(samples)
    for row in rows:
        assert row["galat_dengan"] <= row["galat_tanpa"] + 1e-6
        assert row["tanpa_koreksi"] > 0
        assert row["dengan_koreksi"] > 0


def test_samples_with_noise_stay_close():
    rng = np.random.default_rng(3)
    focal, baseline, delta = 500.0, 0.105, 2.0
    samples = make_samples(baseline, delta, focal, [1.0, 1.4, 1.8, 2.2, 2.6])
    for row in samples:
        row["disparity_px"] += float(rng.normal(0.0, 0.05))

    fit = fit_range(samples, focal, baseline)
    assert fit.baseline_corrected == pytest.approx(baseline, rel=0.02)
    assert fit.delta_px == pytest.approx(delta, abs=0.4)


def test_sidecar_koreksi_dipakai_saat_kalibrasi_dimuat(tmp_path, monkeypatch):
    """save_range_correction -> load_range_correction mengubah Z."""
    from pathlib import Path

    import stereo.calibration as sc

    contoh = Path(__file__).resolve().parents[1] / "calib" / "examples"
    monkeypatch.setattr(sc, "CALIB_DIR", tmp_path)

    calib = sc.load(contoh / "stereo_calibration_yuke.yaml")
    assert not calib.has_range_correction

    path = sc.save_range_correction(
        "yuke", 11.021, 3.198, "cm", [{"jarak_cm": 150.0, "disparity_px": 42.03}]
    )
    assert path.is_file() and path.name == "range_yuke.json"

    sc.load_range_correction(calib)
    assert calib.has_range_correction
    assert calib.range_delta == pytest.approx(3.198)
    assert calib.range_baseline == pytest.approx(11.021, rel=1e-6)
    assert calib.range_samples[0]["jarak_cm"] == 150.0

    # Z = f * B' / (d + delta) harus dipakai, bukan rumus tanpa koreksi
    d = 42.03
    harapan = calib.focal * calib.baseline_effective / (d + calib.range_delta)
    assert calib.depth_from_disparity(d) == pytest.approx(harapan)
    assert calib.depth_from_disparity(d) != pytest.approx(
        calib.focal * calib.baseline / d
    )

    cek = calib.check()
    assert "koreksi jarak aktif" in cek
    assert cek["koreksi jarak aktif"][0] is True
