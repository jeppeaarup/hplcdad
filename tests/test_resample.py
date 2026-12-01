from datetime import datetime

import numpy as np
import pytest

from hplcdad import DADMeta, DADRun, DADSequence
from hplcdad.traces import align_traces

WAVELENGTH = np.arange(200.0, 302.0, 2.0)


def make_run(name, time, wavelength=WAVELENGTH, linear=False, seed=0):
    """Synthetic run: one Gaussian peak at 10 min, or a signal linear in time and wavelength."""
    if linear:
        intensity = 3.0 * time[:, None] + 0.1 * wavelength[None, :]
    else:
        profile = 100 * np.exp(-0.5 * ((time - 10) / 0.2) ** 2)
        spectrum = np.exp(-0.5 * ((wavelength - 254) / 20) ** 2)
        noise = np.random.default_rng(seed).normal(0, 0.05, (time.size, wavelength.size))
        intensity = np.outer(profile, spectrum) + noise
    meta = DADMeta(sample_name=name, sequence="tests", injection_datetime=datetime(2026, 1, 1))
    return DADRun(time, wavelength, intensity, meta)


@pytest.fixture
def mixed():
    """Three runs with different start, end and sampling rate."""
    return DADSequence([
        make_run("A", np.linspace(0.0, 30.0, 751), seed=0),
        make_run("B", np.linspace(0.5, 29.0, 1426), seed=1),
        make_run("C", np.linspace(1.0, 31.0, 601), seed=2),
    ])


def test_overlap_puts_every_run_on_one_axis(mixed):
    resampled = mixed.resample(time_grid="overlap")
    assert isinstance(resampled, DADSequence)
    assert resampled.names == ["A", "B", "C"]
    assert [r.meta for r in resampled] == mixed.meta
    grid = resampled.time
    assert grid[0] >= 1.0 and grid[-1] <= 29.0
    for run in resampled:
        np.testing.assert_array_equal(run.time, grid)
        assert run.intensity.shape == (len(grid), len(WAVELENGTH))
    # Grid points come from run A, so A's values are only cropped, not changed.
    keep = (mixed[0].time >= grid[0]) & (mixed[0].time <= grid[-1])
    np.testing.assert_array_equal(resampled[0].intensity, mixed[0].intensity[keep])


def test_array_grid_interpolates_linear_signal_exactly():
    seq = DADSequence([
        make_run("A", np.linspace(0.0, 30.0, 751), linear=True),
        make_run("B", np.linspace(0.0, 30.0, 1201), linear=True),
    ])
    grid = np.linspace(2.0, 25.0, 400)
    resampled = seq.resample(time_grid=grid)
    expected = 3.0 * grid[:, None] + 0.1 * WAVELENGTH[None, :]
    for run in resampled:
        np.testing.assert_allclose(run.intensity, expected, atol=1e-9)


def test_grid_outside_a_run_is_refused(mixed):
    with pytest.raises(ValueError, match="extrapolation is not allowed"):
        mixed.resample(time_grid=np.linspace(0.0, 30.0, 100))


def test_time_grid_is_required(mixed):
    with pytest.raises(TypeError):
        mixed.resample()


def test_run_already_on_grid_is_kept_as_is():
    time = np.linspace(0.0, 30.0, 751)
    a, b = make_run("A", time, seed=0), make_run("B", time.copy(), seed=1)
    seq = DADSequence([a, b])
    resampled = seq.resample(time_grid=time)
    assert resampled[0] is a and resampled[1] is b
    again = DADSequence([a, make_run("C", np.linspace(0.0, 30.0, 1201))]).resample(time_grid=time)
    assert again[0] is a


def test_none_only_checks(mixed):
    time = np.linspace(0.0, 30.0, 751)
    same = DADSequence([make_run("A", time), make_run("B", time.copy())])
    resampled = same.resample(time_grid=None)
    assert all(x is y for x, y in zip(resampled, same))
    with pytest.raises(ValueError, match="different time axis"):
        mixed.resample(time_grid=None)


def test_wavelength_mismatch_is_refused():
    time = np.linspace(0.0, 30.0, 751)
    seq = DADSequence([make_run("A", time), make_run("B", time, wavelength=np.arange(200.0, 300.0, 4.0))])
    with pytest.raises(ValueError, match=r"Run 1 \('B'\) has a different wavelength"):
        seq.resample(time_grid="overlap")


def test_empty_sequence():
    with pytest.raises(ValueError, match="empty"):
        DADSequence().resample(time_grid="overlap")
    with pytest.raises(ValueError, match="empty"):
        DADSequence().time
    with pytest.raises(ValueError, match="empty"):
        DADSequence().wavelength


@pytest.mark.parametrize("grid", ["overlap", np.linspace(2.0, 25.0, 300)])
def test_stack_matches_resample_then_stack_and_old_stack(mixed, grid):
    time, wavelength, X = mixed.stack(time_grid=grid)
    t2, w2, X2 = mixed.resample(time_grid=grid).stack()
    np.testing.assert_array_equal(time, t2)
    np.testing.assert_array_equal(wavelength, w2)
    np.testing.assert_array_equal(X, X2)
    # The way stack() worked before resample() existed.
    t_old, X_old = align_traces(
        [r.time for r in mixed], [r.intensity for r in mixed], grid, 1e-6,
        name="time", unit="min", labels=mixed._labels(),
    )
    np.testing.assert_array_equal(time, t_old)
    np.testing.assert_array_equal(X, X_old)
    assert X.shape == (3, len(time), len(WAVELENGTH))


def test_stack_without_grid_still_requires_common_axis(mixed):
    with pytest.raises(ValueError, match="time_grid='overlap'"):
        mixed.stack()


def test_time_and_wavelength_properties(mixed):
    with pytest.raises(ValueError, match=r"seq\.resample\(time_grid='overlap'\)"):
        mixed.time
    np.testing.assert_array_equal(mixed.wavelength, WAVELENGTH)
    resampled = mixed.resample(time_grid="overlap")
    t = resampled.time
    t[0] = -1.0   # a copy: changing it leaves the runs alone
    assert resampled[0].time[0] != -1.0


def test_resampled_sequence_needs_no_grid_downstream(mixed):
    resampled = mixed.resample(time_grid="overlap")
    time, X = resampled.chromatogram(254).to_numpy()
    np.testing.assert_array_equal(time, resampled.time)
    assert X.shape == (3, len(time))


# ------------------------------------------------------------- DADRun.resample

def test_run_resample_linear_signal_is_exact():
    run = make_run("A", np.linspace(0.0, 30.0, 751), linear=True)
    grid = np.linspace(2.0, 25.0, 333)
    resampled = run.resample(grid)
    assert isinstance(resampled, DADRun)
    np.testing.assert_array_equal(resampled.time, grid)
    np.testing.assert_array_equal(resampled.wavelength, run.wavelength)
    assert resampled.meta == run.meta
    np.testing.assert_allclose(resampled.intensity, 3.0 * grid[:, None] + 0.1 * WAVELENGTH[None, :], atol=1e-9)


def test_run_resample_keyword_and_already_on_grid():
    time = np.linspace(0.0, 30.0, 751)
    run = make_run("A", time)
    assert run.resample(time_grid=time.copy()) is run


def test_run_resample_refuses_extrapolation():
    run = make_run("A", np.linspace(1.0, 30.0, 751))
    with pytest.raises(ValueError, match="extrapolation is not allowed"):
        run.resample(np.linspace(0.0, 20.0, 100))


@pytest.mark.parametrize("grid", [np.array([1.0, 3.0, 2.0]), np.ones((3, 2)), np.array([5.0])])
def test_run_resample_rejects_bad_grid(grid):
    run = make_run("A", np.linspace(0.0, 30.0, 751))
    with pytest.raises(ValueError, match="strictly increasing"):
        run.resample(grid)


@pytest.mark.parametrize("grid", ["overlap", None])
def test_run_resample_needs_an_array(grid):
    run = make_run("A", np.linspace(0.0, 30.0, 751))
    with pytest.raises(ValueError, match="array of times"):
        run.resample(grid)


def test_sequence_resample_matches_run_resample(mixed):
    grid = np.linspace(2.0, 25.0, 300)
    for from_seq, run in zip(mixed.resample(time_grid=grid), mixed):
        np.testing.assert_array_equal(from_seq.intensity, run.resample(grid).intensity)
