# DADMeta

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

::: hplcdad.DADMeta
    options:
      show_if_no_docstring: true
