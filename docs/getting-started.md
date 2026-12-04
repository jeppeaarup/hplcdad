# Getting started

## Installation

Requires Python 3.11 or newer. NumPy, pandas, SciPy, pybaselines and plotly are installed automatically. Reading and writing HDF5 files also needs h5py.

```bash
git clone https://github.com/jeppeaarup/hplcdad.git
cd hplcdad
pip install -e ".[hdf5]"
```

The `-e` flag installs the package in editable mode, so changes to the source take effect without reinstalling.

| Extra | Adds |
|---|---|
| `hdf5` | h5py, for reading and writing HDF5 files |
| `gui` | a modern theme for the [converter window](converter.md) |
| `dev` | pytest and the tools the tests use |
| `docs` | MkDocs, to build this documentation |

Combine them as needed, for example `pip install -e ".[hdf5,dev]"`. To install into another project's virtual environment, activate it and point `pip` at the `hplcdad` folder, e.g. `pip install -e "..\hplcdad[hdf5]"`.

## Quick start

```python
from hplcdad import DADRun, DADSequence

run = DADRun.from_chromeleon("path/to/export.txt")

print(run.meta.sample_name, run.meta.injection_datetime)
print(run.intensity.shape)   # (number of time points, number of wavelengths)

chromatogram = run.get_chromatogram(254)   # nearest wavelength to 254 nm
spectrum = run.get_spectrum(2.0)           # nearest time point to 2.0 min

# Short forms of the same two calls (also on DADSequence):
chromatogram = run.chromatogram(254)
spectrum = run.spectrum(2.0)

# Over a wavelength range, like base peak / total ion chromatograms in MS:
max_plot = run.max_chromatogram(220, 400)   # highest intensity in 220-400 nm
total = run.total_chromatogram(220, 400)    # mean intensity (method="sum" to add up)

chromatogram.plot()   # interactive plotly figure
```

Read a whole sequence straight from a Chromeleon backup, and save it as HDF5:

```python
seq = DADSequence.from_cmbx("path/to/sequence.cmbx")
print(seq)                  # one line per run
seq.to_hdf5("converted/")   # one .h5 file per run

seq = DADSequence.from_hdf5("converted/")
```

## The `DADRun` object

| Attribute | Description |
|---|---|
| `time` | Time axis, 1D array, in minutes |
| `wavelength` | Wavelength axis, 1D array, in nm |
| `intensity` | Intensity matrix, shape `(len(time), len(wavelength))` (time × wavelength), in mAU |
| `meta` | A `DADMeta` object (see below) |

Every `DADRun` is guaranteed to have these units and this layout, however it was created. The constructor raises a `ValueError` if the intensity shape does not match the axes.

A run can be cut to a range with `crop`, and interpolated onto other time points with `resample` (see [Common time grid](sequences.md#common-time-grid)):

```python
window = run.crop(time_min=5.0, time_max=20.0, wavelength_min=220, wavelength_max=400)
```

All methods return new objects and leave the original untouched. See the [DADRun reference](api/run.md) for every method.

## Metadata

`run.meta` is a frozen (read-only) dataclass:

| Field | Description |
|---|---|
| `sample_name` | Sample or injection name |
| `sequence` | Name of the sequence the injection belongs to |
| `injection_datetime` | `datetime` of the injection (instrument local time) |
| `injection_number` | Injection number, if available |
| `injection_volume_ul` | Injection volume in µL, if available |
| `vial_position` | Vial or tray position, if available |
| `method` | Instrument method name, if available |
| `source_path` | Path of the file the run was loaded from |
| `source_format` | Name of the format (e.g. `"chromeleon"`, `"chromeleon-cmbx"`) |
| `injection_id` | Chromeleon's own injection id (e.g. `"556.smp"`), unique even when sample names repeat |

Fields the file does not provide are `None`.
