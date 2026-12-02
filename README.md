# hplcdad

Load and work with HPLC-DAD (diode array detector) data in Python.

`hplcdad` reads vendor files into a single, clean data structure: an intensity matrix with a time axis, a wavelength axis, and run metadata. Whichever instrument or format a file came from, the rest of your analysis code sees the same layout and units. Runs can be saved as HDF5 files, a common open format that keeps data and metadata together.

## Supported formats

| Vendor | Format | Method |
|---|---|---|
| Thermo Chromeleon (7.2.7, 7.3.2) | 3D field export, tab-separated ASCII (`3DFIELD`) | `DADRun.from_chromeleon(path)`, `DADSequence.from_chromeleon(folder)` |
| Thermo Chromeleon (7.3.2) | Backup archive (`.cmbx`), read directly with no export needed | `DADSequence.from_cmbx(path)` |
| hplcdad | HDF5 file written by `to_hdf5` | `DADRun.from_hdf5(path)`, `DADSequence.from_hdf5(folder)` |

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/jeppeaarup/hplcdad.git
cd hplcdad
pip install -e ".[hdf5]"
```

Optional extras: `hdf5` (HDF5 files), `gui` (themed converter window), `dev` (tests), `docs` (documentation). Combine them, e.g. `pip install -e ".[hdf5,dev]"`.

## Quick start

```python
from hplcdad import DADRun, DADSequence

seq = DADSequence.from_cmbx("path/to/sequence.cmbx")
print(seq)                                    # one line per run

qcs = seq.filter(match=r"^QC")
qcs.chromatogram(254).correct_baseline(lam=1e7).plot()

time, wavelength, X = seq.resample(time_grid="overlap").stack()   # runs x time x wavelength
seq.to_hdf5("converted/")                     # one .h5 file per run
```

For conversions without code, run `hplcdad-gui`.

## Documentation

The full documentation, with guides and an API reference generated from the docstrings, is in [docs/](docs/index.md). To browse it as a website:

```bash
pip install -e ".[docs]"
mkdocs serve        # then open http://127.0.0.1:8000
```

- [Getting started](docs/getting-started.md): installation, a first run, the `DADRun` object and its metadata
- [Working with sequences](docs/sequences.md): loading, selecting and filtering runs, a common time grid, stacking
- [Processing and plotting](docs/processing.md): baseline correction, smoothing, NumPy/pandas, plots
- [File formats](docs/formats.md): Chromeleon text exports, `.cmbx` archives, HDF5
- [Converter window](docs/converter.md): `hplcdad-gui`
- [How it works](docs/internals.md): loading stages, units, adding a new format, project layout
