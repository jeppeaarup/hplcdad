# RawRun

`RawRun` is what a reader returns before cleanup; you only need it when [adding a new format](../internals.md#adding-a-new-format). The `normalise` step turns it into a `DADRun`.

| Field | Description |
|---|---|
| `time`, `wavelength`, `intensity` | The data exactly as stored in the file |
| `meta` | A `DADMeta` |
| `time_unit` | `"min"`, `"s"` or `"h"` |
| `intensity_unit` | `"mAU"` or `"AU"` |
| `time_as_rows` | `True` if `intensity` is time × wavelength, `False` if transposed, `None` if unknown (worked out from the axis lengths) |

::: hplcdad.RawRun
    options:
      show_if_no_docstring: true
