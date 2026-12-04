from datetime import datetime

import numpy as np
import pytest

from hplcdad import ChromatogramSet, DADMeta, DADRun, DADSequence


def synthetic_run(name="synthetic", seed=0, n_time=901):
    """Two Gaussian peaks with Gaussian spectra, 0-36 min, 200-400 nm in 2 nm steps."""
    time = np.linspace(0, 36, n_time)
    wavelength = np.arange(200.0, 402.0, 2.0)
    intensity = np.zeros((time.size, wavelength.size))
    for height, t0, width, wl0 in [(100, 8, 0.1, 254), (60, 20, 0.15, 320)]:
        profile = height * np.exp(-0.5 * ((time - t0) / width) ** 2)
        spectrum = np.exp(-0.5 * ((wavelength - wl0) / 25) ** 2)
        intensity += np.outer(profile, spectrum)
    intensity += np.random.default_rng(seed).normal(0, 0.05, intensity.shape)
    meta = DADMeta(sample_name=name, sequence="tests", injection_datetime=datetime(2026, 1, 1))
    return DADRun(time, wavelength, intensity, meta)


@pytest.fixture
def run():
    return synthetic_run()


@pytest.fixture
def seq():
    return DADSequence([synthetic_run("A", 0), synthetic_run("QC", 1), synthetic_run("QC", 2)])


def in_range(run, low, high):
    return (run.wavelength >= low) & (run.wavelength <= high)


def test_max_chromatogram_values_and_inclusive_limits(run):
    c = run.get_max_chromatogram(220, 300)
    block = run.intensity[:, in_range(run, 220, 300)]
    np.testing.assert_array_equal(c.intensity, block.max(axis=1))
    np.testing.assert_array_equal(c.time, run.time)
    assert c.wavelength_range == (220.0, 300.0)
    assert c.reduction == "max"
    assert c.wavelength is None


@pytest.mark.parametrize("method", ["mean", "sum"])
def test_total_chromatogram_values(run, method):
    c = run.get_total_chromatogram(220, 300, method=method)
    block = run.intensity[:, in_range(run, 220, 300)]
    np.testing.assert_allclose(c.intensity, getattr(block, method)(axis=1))
    assert c.reduction == method
    assert c.wavelength_range == (220.0, 300.0)


def test_total_chromatogram_defaults_to_mean(run):
    assert run.get_total_chromatogram().reduction == "mean"


def test_limits_between_channels_use_points_inside(run):
    c = run.get_max_chromatogram(221, 299)
    assert c.wavelength_range == (222.0, 298.0)


def test_no_limits_use_whole_wavelength_range(run):
    c = run.get_max_chromatogram()
    np.testing.assert_array_equal(c.intensity, run.intensity.max(axis=1))
    assert c.wavelength_range == (200.0, 400.0)


def test_time_limits(run):
    c = run.get_total_chromatogram(time_min=5, time_max=10)
    mask = (run.time >= 5) & (run.time <= 10)
    np.testing.assert_array_equal(c.time, run.time[mask])
    np.testing.assert_allclose(c.intensity, run.intensity[mask].mean(axis=1))


def test_errors(run):
    with pytest.raises(ValueError, match="Wavelength range"):
        run.get_max_chromatogram(500, 600)
    with pytest.raises(ValueError, match="Time range"):
        run.get_max_chromatogram(time_min=50)
    with pytest.raises(ValueError, match="method"):
        run.get_total_chromatogram(method="max")


def test_result_is_a_copy(run):
    c = run.get_max_chromatogram(250, 250)
    assert not np.shares_memory(c.intensity, run.intensity)
    assert not np.shares_memory(c.time, run.time)


def test_aliases(run):
    np.testing.assert_array_equal(run.max_chromatogram(220, 300).intensity,
                                  run.get_max_chromatogram(220, 300).intensity)
    np.testing.assert_array_equal(run.total_chromatogram(method="sum").intensity,
                                  run.get_total_chromatogram(method="sum").intensity)


def test_sequence_methods_return_sets(seq):
    maxima = seq.max_chromatogram(220, 300)
    totals = seq.get_total_chromatogram(method="sum")
    assert isinstance(maxima, ChromatogramSet) and isinstance(totals, ChromatogramSet)
    assert maxima.run_index == (0, 1, 2)
    time, X = maxima.to_numpy()
    assert X.shape == (3, len(seq[0].time))
    np.testing.assert_array_equal(X[1], seq[1].intensity[:, in_range(seq[1], 220, 300)].max(axis=1))


def test_set_mixing_kinds_cannot_be_stacked(run):
    mixed = ChromatogramSet([run.get_chromatogram(254), run.get_max_chromatogram(220, 300)])
    with pytest.raises(ValueError, match="not taken the same way"):
        mixed.to_numpy()


def test_processing_keeps_range_fields(run):
    c = run.get_max_chromatogram(220, 300).correct_baseline(lam=1e7).savgol(11)
    assert c.reduction == "max"
    assert c.wavelength_range == (220.0, 300.0)
    assert len(c.processing) == 2


def test_plot_titles(run, seq):
    assert run.get_max_chromatogram(220, 400).plot().layout.title.text == "synthetic max over 220-400 nm"
    assert seq.get_total_chromatogram(220, 400).plot().layout.title.text == "Chromatograms mean over 220-400 nm"
