# Processing and plotting

Processing works on chromatograms and spectra, taken from a run or from every run in a sequence. Every step returns a new object, so steps chain, and each one is recorded:

```python
c = run.chromatogram(254, time_min=5, time_max=40).correct_baseline(lam=1e7).savgol(11)
c.processing
# ('asls baseline correction (lam=1e+07, p=0.01)',
#  'savgol (window_length=11 points, polyorder=2, deriv=0)')
```

A chromatogram also records the wavelength actually used (`c.wavelength`) next to the one asked for (`c.requested_wavelength`), since a run is sampled at discrete wavelengths. A spectrum records `time` and `requested_time` in the same way.

## Max and total chromatograms

Besides a chromatogram at one wavelength, a run (or every run in a sequence) gives two chromatograms taken over a wavelength range, like the base peak and total ion chromatograms in MS:

```python
max_plot = run.max_chromatogram(220, 400)                # highest intensity in 220-400 nm at each time
total = run.total_chromatogram(220, 400)                  # mean intensity over 220-400 nm
total = run.total_chromatogram(method="sum")              # sum over all wavelengths
seq.max_chromatogram(220, 400).correct_baseline(lam=1e7).plot()
```

- The limits are inclusive, in nm; leave one out for no limit on that side.
- The max chromatogram shows every compound that absorbs anywhere in the range, each at its strongest wavelength.
- `method="mean"` (the default) does not depend on how many wavelengths are in the range. `method="sum"` grows with the width of the range and with a finer wavelength step, so compare sums only between runs with the same wavelength axis.
- The long names are `get_max_chromatogram` and `get_total_chromatogram`.

These chromatograms have `wavelength` set to None. Instead, they record `wavelength_range` (the first and last wavelength actually used) and `reduction` (`"max"`, `"mean"` or `"sum"`). They support the same processing, conversion and plotting as any other chromatogram.

## Baseline correction

Chromatograms have an asymmetric least squares (AsLS) baseline (Eilers & Boelens, 2005), which fits a smooth curve along the lower edge of the intensity and leaves the peaks out.

```python
corrected = chromatogram.correct_baseline(lam=1e7, p=0.01)   # baseline removed
baseline = chromatogram.estimate_baseline(lam=1e7, p=0.01)   # the baseline itself
```

- `lam` sets the smoothness; larger gives a stiffer baseline. Typical values are 1e4 to 1e9. The right value depends on the number of points, so check it again after changing the data rate or cropping.
- `p` sets the asymmetry, between 0 and 1; smaller keeps the baseline further below the peaks. Typical values are 0.001 to 0.05.

Check the settings by drawing the baseline over the data before subtracting it:

```python
fig = chromatogram.plot()
chromatogram.estimate_baseline(lam=1e7).plot(fig=fig, name="baseline")
```

## Smoothing and derivatives

`savgol` applies a Savitzky-Golay filter: along time for a chromatogram, along wavelength for a spectrum.

```python
smooth = chromatogram.savgol(11)                  # window of 11 points
first_derivative = spectrum.savgol(7, deriv=1)    # mAU/nm
```

- `window_length` is in points; it must be odd and larger than `polyorder` (default 2). Keep it well below the number of points across the narrowest peak, or peaks get flattened. At 2.5 Hz, 11 points span 4 s; with a 2 nm step, 5 points span 8 nm.
- `deriv` gives derivatives per unit of the axis (mAU/min or mAU/nm). The axis must be evenly spaced.

## Every run at once

The sets from a sequence (`ChromatogramSet`, `SpectrumSet`) have the same methods and apply them to every trace:

```python
chromatograms = seq.chromatogram(270).correct_baseline(lam=1e7).savgol(11)
spectra = seq.spectrum(12.4, wavelength_min=220, wavelength_max=400).savgol(5)
```

`ChromatogramSet` has `estimate_baseline`, `correct_baseline` and `savgol`; `SpectrumSet` has `savgol`.

## To NumPy and pandas

| Object | `to_numpy()` | `to_pandas()` |
|---|---|---|
| `Chromatogram` | `(time, intensity)` | Series indexed by `time_min` |
| `Spectrum` | `(wavelength, intensity)` | Series indexed by `wavelength_nm` |
| `ChromatogramSet` | `(time, X)`, X runs × time | DataFrame, rows `(run, sample_name)`, columns `time_min` |
| `SpectrumSet` | `(wavelength, X)`, X runs × wavelength | DataFrame, rows `(run, sample_name)`, columns `wavelength_nm` |

The arrays are copies. A set needs one shared axis; if the runs differ, pass `time_grid="overlap"` or an array (`wavelength_grid` for spectra) to interpolate, as with [resampling a sequence](sequences.md#common-time-grid):

```python
time, X = seq.chromatogram(314).to_numpy(time_grid="overlap")
df = seq.chromatogram(314).to_pandas()
df.xs("QC", level="sample_name")
```

## Plotting

Every chromatogram and spectrum, single or a set from a sequence, has a `.plot()` method that returns an interactive [plotly](https://plotly.com/python/) `Figure`. Jupyter shows it directly; in a script call `fig.show()`, or save it with `fig.write_html(...)`.

| Object | Method |
|---|---|
| `Chromatogram`, `Spectrum` | `.plot(fig=None, name=None)`: one line |
| `ChromatogramSet`, `SpectrumSet` | `.plot(fig=None)`: one line per run |

To plot a run or a sequence, take the chromatogram or spectrum first, so any processing fits in the same chain:

```python
run.chromatogram(254, time_min=5, time_max=40).correct_baseline(lam=1e7).plot()
seq.filter(match=r"^QC").spectrum(12.4).plot()
```

Lines are named after the sample; in a set, replicates with the same name get their run number (`[3] QC`). Pass `fig=` to add lines to an existing figure, as in the baseline example above. The traces in a set need not share an axis.

The returned figure is an ordinary plotly figure, so it can be restyled with `fig.update_layout(...)` and friends.
