# How it works

## Loading

Loading happens in three stages, so that the vendor-specific code stays in one place:

```
file  ->  reader  ->  RawRun  ->  normalise  ->  DADRun
```

1. **Reader** (a module in `readers/`, or `hdf5.py`): parses one format and returns a [`RawRun`](api/raw.md) (or a list of them, for files that hold a whole sequence, such as `.cmbx`): the data exactly as stored, together with its unit labels and an orientation hint. It does no cleanup.
2. **Normalise** (`processing.py`): converts units to minutes and mAU, makes sure the matrix is time × wavelength, and validates the result (matching shapes, strictly increasing axes, no NaN or infinite values).
3. **`DADRun`** (`run.py`): holds the clean data.

Errors at any stage are raised as `ValueError` with a message that names the problem and, where useful, the actual and expected values.

## Recognized units

Readers must label their data with one of these units:

| Quantity | Units |
|---|---|
| Time | `min`, `s`, `h` |
| Intensity | `mAU`, `AU` |

An unknown label raises a `ValueError` when the `RawRun` is created. To support a new unit, add it to the tables in `raw.py`.

## Adding a new format

1. Add a module `readers/<format>.py` with a function `read_<format>(path)` that parses the file and returns a `RawRun` (intensity matrix, time axis, wavelength axis, a `DADMeta`, unit labels, and `time_as_rows` if the orientation is known). If one file holds several runs, return a list of `RawRun`. Then import it in `readers/__init__.py`.
2. Add a class method that calls your reader and then `DADRun.from_raw(...)`: `DADRun.from_<vendor>(path)` for one run per file, or `DADSequence.from_<vendor>(path)` for several.

The cleanup is shared, so a new reader only has to parse its own format. Once loaded, any run can be saved with `to_hdf5`.

## Project layout

```
pyproject.toml
mkdocs.yml        documentation site configuration
docs/             documentation pages (this site)
src/hplcdad/
  __init__.py     public classes
  readers/        one module per file format (chromeleon_txt.py, chromeleon_cmbx.py)
  writers.py      Chromeleon text export writer
  hdf5.py         HDF5 reading and writing
  raw.py          RawRun and unit tables
  processing.py   unit conversion, orientation, validation
  run.py          DADRun
  sequence.py     DADSequence
  traces.py       Chromatogram, Spectrum and their sets; alignment helpers
  preprocessing.py  AsLS baseline and Savitzky-Golay filter
  plotting.py     plotly line plots
  meta.py         DADMeta
  gui.py          converter window (hplcdad-gui)
tests/
```

## Building this documentation

```bash
pip install -e ".[docs]"
mkdocs serve          # live preview at http://127.0.0.1:8000
mkdocs build --strict # build into site/, failing on any warning
```

The API reference is generated from the docstrings, so improving a docstring improves the docs. If `mkdocs` is not found, run it as `python -m mkdocs`.
