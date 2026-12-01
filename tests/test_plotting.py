from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import pytest

from hplcdad import DADMeta, DADRun, DADSequence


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


def test_chromatogram_plot(run):
    c = run.get_chromatogram(254)
    fig = c.plot()
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    np.testing.assert_array_equal(fig.data[0].x, c.time)
    np.testing.assert_array_equal(fig.data[0].y, c.intensity)
    assert fig.data[0].name == "synthetic"
    assert fig.layout.xaxis.title.text == "Time (min)"
    assert fig.layout.yaxis.title.text == "Intensity (mAU)"
    assert fig.layout.title.text == "synthetic at 254 nm"
    assert fig.layout.showlegend is False


def test_spectrum_plot(run):
    s = run.get_spectrum(8.0)
    fig = s.plot()
    assert len(fig.data) == 1
    np.testing.assert_array_equal(fig.data[0].x, s.wavelength)
    np.testing.assert_array_equal(fig.data[0].y, s.intensity)
    assert fig.layout.xaxis.title.text == "Wavelength (nm)"
    assert fig.layout.title.text == "synthetic at 8.00 min"


def test_overlay_on_existing_figure(run):
    c = run.get_chromatogram(254)
    fig = c.plot()
    returned = c.estimate_baseline(lam=1e7).plot(fig=fig, name="baseline")
    assert returned is fig
    assert [t.name for t in fig.data] == ["synthetic", "baseline"]
    assert fig.layout.title.text == "synthetic at 254 nm"
    assert fig.layout.showlegend is True


def test_chromatogram_set_plot_names_repeats_by_run(seq):
    fig = seq.get_chromatogram(254).plot()
    assert [t.name for t in fig.data] == ["A", "[1] QC", "[2] QC"]
    assert fig.layout.title.text == "Chromatograms at 254 nm"
    assert fig.layout.showlegend is True


def test_set_plot_keeps_run_numbers_after_slicing(seq):
    fig = seq.get_chromatogram(254)[1:].plot()
    assert [t.name for t in fig.data] == ["[1] QC", "[2] QC"]


def test_set_plot_does_not_need_common_time_axis():
    seq = DADSequence([synthetic_run("A", n_time=901), synthetic_run("B", n_time=1201)])
    fig = seq.get_chromatogram(254).plot()
    assert [len(t.x) for t in fig.data] == [901, 1201]


def test_spectrum_set_plot_uses_requested_time(seq):
    fig = seq.get_spectrum(8.01).plot()
    assert len(fig.data) == 3
    assert fig.layout.title.text == "Spectra at 8.01 min"
    assert fig.layout.xaxis.title.text == "Wavelength (nm)"


def test_run_plot_wrappers_match_getters(run):
    fig = run.plot_chromatogram(255, time_min=5, time_max=10)
    expected = run.get_chromatogram(255, time_min=5, time_max=10)
    np.testing.assert_array_equal(fig.data[0].x, expected.time)
    np.testing.assert_array_equal(fig.data[0].y, expected.intensity)

    fig = run.plot_spectrum(8.0, wavelength_min=220, wavelength_max=300)
    expected = run.get_spectrum(8.0, wavelength_min=220, wavelength_max=300)
    np.testing.assert_array_equal(fig.data[0].x, expected.wavelength)
    np.testing.assert_array_equal(fig.data[0].y, expected.intensity)


def test_sequence_plot_wrappers_match_getters(seq):
    fig = seq.plot_chromatogram(254, time_max=20)
    for trace, c in zip(fig.data, seq.get_chromatogram(254, time_max=20)):
        np.testing.assert_array_equal(trace.y, c.intensity)

    fig = seq.plot_spectrum(20.0, wavelength_min=250)
    assert len(fig.data) == 3
    for trace, s in zip(fig.data, seq.get_spectrum(20.0, wavelength_min=250)):
        np.testing.assert_array_equal(trace.x, s.wavelength)


def test_wrapper_passes_tolerance_errors_through(run):
    with pytest.raises(ValueError):
        run.plot_chromatogram(1000)
