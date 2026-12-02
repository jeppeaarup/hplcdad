# hplcdad

Load and work with HPLC-DAD (diode array detector) data in Python.

`hplcdad` reads vendor files into a single, clean data structure: an intensity matrix with a time axis, a wavelength axis, and run metadata. Whichever instrument or format a file came from, the rest of your analysis code sees the same layout and units. Runs can be saved as HDF5 files, a common open format that keeps data and metadata together.

```python
from hplcdad import DADSequence

seq = DADSequence.from_cmbx("path/to/sequence.cmbx")
qcs = seq.filter(match=r"^QC")
qcs.chromatogram(254).correct_baseline(lam=1e7).plot()
time, wavelength, X = seq.resample(time_grid="overlap").stack()   # runs x time x wavelength
```

## What it does

- **Reads** Chromeleon text exports and `.cmbx` backup archives directly, and its own HDF5 files.
- **Normalises** every run to minutes, nm and mAU, with time × wavelength layout, and validates it.
- **Selects** runs by position, sample name, metadata or regular expression.
- **Extracts** chromatograms and spectra, with baseline correction and Savitzky-Golay smoothing.
- **Plots** traces interactively with plotly.
- **Stacks** runs onto a common time grid for chemometrics (PARAFAC, PCA and so on).
- **Writes** HDF5 and Chromeleon-style text exports, from code or from a small converter window.

## Supported formats

| Vendor | Format | Method |
|---|---|---|
| Thermo Chromeleon (7.2.7, 7.3.2) | 3D field export, tab-separated ASCII (`3DFIELD`) | `DADRun.from_chromeleon(path)`, `DADSequence.from_chromeleon(folder)` |
| Thermo Chromeleon (7.3.2) | Backup archive (`.cmbx`), read directly with no export needed | `DADSequence.from_cmbx(path)` |
| hplcdad | HDF5 file written by `to_hdf5` | `DADRun.from_hdf5(path)`, `DADSequence.from_hdf5(folder)` |

More formats can be added; see [Adding a new format](internals.md#adding-a-new-format).

## Where to start

- [Getting started](getting-started.md): installation, a first run, and what a `DADRun` holds.
- [Working with sequences](sequences.md): selecting runs, a common time grid, stacking.
- [Processing and plotting](processing.md): baseline, smoothing, arrays and plots.
- [API reference](api/run.md): every class and method, generated from the docstrings.
