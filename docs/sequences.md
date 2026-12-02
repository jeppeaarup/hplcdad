# Working with sequences

`DADSequence` is an ordered, read-only collection of `DADRun` objects. Methods that change the selection or the data (`filter`, `sort_by`, `crop`, `resample`, `+`) return a new `DADSequence` and leave the original untouched.

## Loading

```python
seq = DADSequence.from_cmbx("data/20261021 - Spike experiment.cmbx")   # one archive
seq = DADSequence.from_cmbx("data/backups")                            # every .cmbx in a folder
seq = DADSequence.from_chromeleon("exports/")                          # folder of text exports
seq = DADSequence.from_hdf5("converted/")
```

Two sequences, or a sequence and a run, can be joined with `+`.

### Progress

Loading a large archive takes a while. Every loader and writer (`from_chromeleon`, `from_cmbx`, `from_hdf5`, `to_hdf5`, `to_chromeleon`) takes a `progress` function, called as `progress(done, total)`. With tqdm, for example:

```python
from tqdm.auto import tqdm

bar = tqdm(unit="run")
def progress(done, total):
    bar.total = total
    bar.n = done
    bar.refresh()

seq = DADSequence.from_cmbx("data/backups", progress=progress)
bar.close()
```

For `.cmbx` archives, `total` is the number of injections across all archives. They are counted first, which is only done when `progress` is given.

## Selecting runs

### Indexing

```python
seq[0]                     # DADRun at a position (also seq[-1])
seq["Brew 3"]              # DADRun by sample name (must be unique)
seq[2:5]                   # DADSequence (slice)
seq[[0, 3, 7]]             # DADSequence (positions)
seq[["Brew 1", "QC"]]      # DADSequence (unique sample names)
seq[mask]                  # DADSequence (boolean mask)
```

`seq["QC"]` raises a `KeyError` when several runs share the name; use `filter` for replicates. `for run in seq` loops over the runs, and `seq.runs` gives them as a tuple.

### `filter`

`filter` keeps the runs that meet every given condition: exact matches on metadata fields, regular expressions, and any function of the run.

```python
seq.filter(sample_name="QC")                                     # exact match
seq.filter(match=r"^Brew")                                       # regex on the sample name
seq.filter(match={"sequence": r"^Spike", "method": r"Bitter"})   # regex per field; all must match
seq.filter(lambda run: run.time[-1] > 30)                        # any condition
seq.filter(match={"sequence": r"2026-10"}, sample_name="QC")     # combined
```

Patterns are searched anywhere in the field (`re.search`); anchor them with `^` and `$`, and add `(?i)` to ignore case. Fields that are `None` never match a regex; dates and numbers are matched as text, e.g. `{"injection_datetime": r"^2026-10"}`. A misspelt field name raises a `ValueError`.

To leave runs out, use a predicate:

```python
import re
seq.filter(lambda run: not re.search(r"(?i)blank|wash", run.meta.sample_name))
```

### The metadata table

`meta_table()` returns one row per run with its metadata and axis ranges. Its index is the position in the sequence, so a column test on it works as a mask:

```python
table = seq.meta_table()
seq[table["sample_name"].str.startswith("QC") & (table["injection_number"] > 10)]
```

In Jupyter, a sequence displays as this table.

### Sorting

```python
seq.sort_by("sample_name")
seq.sort_by("injection_datetime", reverse=True)
seq.sort_by(lambda run: run.meta.injection_number or 0)
```

Runs whose key is `None` go last.

## Chromatograms and spectra from every run

`get_chromatogram` and `get_spectrum` (short forms `chromatogram` and `spectrum`) work on a sequence just as on a run, and return a `ChromatogramSet` or `SpectrumSet`: one trace per run, which behaves like a list and converts to a matrix.

```python
chromatograms = seq.chromatogram(314, time_min=5, time_max=40)
chromatograms[0]                       # a Chromatogram
time, X = chromatograms.to_numpy()     # X: runs x time
df = chromatograms.to_pandas()         # rows indexed by (run, sample_name)
chromatograms.plot()                   # every run overlaid
```

See [Processing and plotting](processing.md) for what you can do with them.

## Common time grid

Runs in a sequence can have slightly different time axes, for example a different run length or sampling rate. `resample` puts every run on one time axis and returns a new `DADSequence`, so the runs keep their metadata and all the usual methods:

```python
resampled = seq.resample(time_grid="overlap")               # first run's time points inside the range every run covers
resampled = seq.resample(time_grid=np.arange(5, 40, 0.01))  # or your own times, in min

resampled.time, resampled.wavelength       # the shared axes
```

!!! note
    This resamples the data; it does not shift peaks to correct retention-time drift.

Each run is interpolated linearly along time and never extrapolated, so a grid must lie inside every run. Runs already on the grid are kept as they are. Wavelength axes are not interpolated; they must already match (crop to a shared range if needed). `seq.time` and `seq.wavelength` raise a `ValueError` if the runs' axes differ; `seq.has_common_axes()` checks without raising.

A single run can be put on a given grid with `DADRun.resample`, for example to match a run measured later to a sequence's common time axis:

```python
grid = seq.resample(time_grid="overlap").time
new_run = DADRun.from_hdf5("later.h5").resample(grid)
```

## Stacking for chemometrics

`stack` returns all runs as one runs × time × wavelength array, for PARAFAC/PARAFAC2 or for unfolding to a 2-D matrix. Crop first to keep it to a manageable size:

```python
time, wavelength, X = (
    seq.crop(time_min=5, time_max=40, wavelength_min=220, wavelength_max=400)
       .resample(time_grid="overlap")
       .stack()
)
X_unfolded = X.reshape(len(X), -1)   # runs x (time*wavelength)
```

`seq.stack(time_grid=...)` gives the same array as `seq.resample(time_grid=...).stack()`. Without a grid, `stack` requires every run to have the same time axis already.
