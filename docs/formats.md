# File formats

| Vendor | Format | Read | Write |
|---|---|---|---|
| Thermo Chromeleon (7.2.7, 7.3.2) | 3D field export, tab-separated ASCII (`3DFIELD`) | `DADRun.from_chromeleon(path)`, `DADSequence.from_chromeleon(folder)` | `to_chromeleon` |
| Thermo Chromeleon (7.3.2) | Backup archive (`.cmbx`) | `DADSequence.from_cmbx(path)` | – |
| hplcdad | HDF5 | `DADRun.from_hdf5(path)`, `DADSequence.from_hdf5(folder)` | `to_hdf5` |

## Chromeleon text exports

`DADRun.from_chromeleon` reads one 3D field text export as written by Chromeleon; `DADSequence.from_chromeleon` reads every export in a folder.

## Chromeleon backup archives (`.cmbx`)

`DADSequence.from_cmbx` reads the 3D field of every injection in a `.cmbx` archive, so no manual export from Chromeleon is needed. Injections without a 3D field (e.g. a wash) are skipped.

- **Data:** identical to Chromeleon's own 3D field text export, to within the export's 6-decimal rounding.
- **Metadata:** more limited than in a text export.
    - `injection_datetime` comes from the name Chromeleon gives the 3D field file, which is 0–1.1 s after the actual injection.
    - `injection_number` is the injection's position in the sequence.
    - `injection_volume_ul`, `vial_position` and `method` are `None`.
- **Validated on:** Chromeleon 7.3.2 data recorded at 190–640 nm, 2 nm steps and 2.5 Hz, compared against text exports of the same injections.

!!! warning
    The `.cmbx` format is undocumented and was worked out from the files themselves. Check one text export against the reader after changing the DAD settings or updating Chromeleon.

## HDF5 files

Needs the `hdf5` extra (`pip install -e ".[hdf5]"`). `to_hdf5` saves each run as one HDF5 file:

| Path | Content |
|---|---|
| `/time` | Time axis, float64, `units="min"` |
| `/wavelength` | Wavelength axis, float64, `units="nm"` |
| `/intensity` | Intensity, `(time, wavelength)`, float64, `units="mAU"`, gzip-compressed |
| root attributes | All `DADMeta` fields that are not `None`, plus `hplcdad_schema_version`, `created` (UTC) and `source_sha256` (checksum of the source file, when it still exists) |

A run read back with `from_hdf5` is identical to the one written. The checksum ties each file to the raw data it came from. The files use HDF5 dimension scales, so they also open in xarray with labelled axes:

```python
import xarray as xr
ds = xr.open_dataset("converted/BLANK-01.h5", engine="h5netcdf")
```

`DADSequence.to_hdf5` names files after the sample; when names repeat, the injection id is added (`OPTI_01 (836.smp).h5`). Existing files are never overwritten unless you pass `overwrite=True`.

## Writing Chromeleon text exports

`to_chromeleon` writes a run in the layout of Chromeleon's 3D field text export, for software that reads those files:

```python
run.to_chromeleon("exports/BLANK-01.txt")
seq.to_chromeleon("exports/")      # one .txt file per run
```

Values are written with 6 decimals, as Chromeleon does. Metadata the run does not have (e.g. volume and vial position for runs read from a `.cmbx`) are left empty, and the injection time gets the UTC offset of the instrument's time zone (default `timezone="Europe/Copenhagen"`). `DADRun.from_chromeleon` reads the files back.
