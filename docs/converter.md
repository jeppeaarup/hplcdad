# Converter window

For plain conversions there is a small window:

```bash
hplcdad-gui
```

(or `python -m hplcdad.gui`).

1. Choose a file or a folder. The input format is detected from the file extensions, and can be chosen by hand.
2. Choose the output format (HDF5 or Chromeleon text export) and an output folder (suggested: the folder the input is in).
3. Press **Convert**.

By default the files are written straight into the output folder. Tick **Same folder as the input** to always write next to the input, whatever is typed in the output folder box; tick **Put the files in a new subfolder** to write them to a subfolder named after the input instead, such as `Spike (h5)`.

A progress bar follows the reading and the writing of each run. If output files already exist, the window asks before replacing them. **Cancel** stops after the current file; files already written are kept.

## Look

The window works with plain Python. For a more modern look that follows the system's light or dark mode, install the optional `gui` extra, which adds the Sun Valley theme ([sv-ttk](https://github.com/rdbende/Sun-Valley-ttk-theme)) and [darkdetect](https://github.com/albertosottile/darkdetect):

```bash
pip install -e ".[gui]"
```

Without it the window uses the platform's default look.

## Start menu

`hplcdad-gui` is installed into the environment's `Scripts` folder by `pip install`; on Windows you can pin `hplcdad-gui.exe` from there to the Start menu or taskbar.

In scripts, the same progress reporting is available through the `progress` argument of the loaders and writers; see [Progress](sequences.md#progress).
