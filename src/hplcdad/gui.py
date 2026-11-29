"""A small window for converting HPLC-DAD files between formats.

Start it with ``hplcdad-gui`` (installed with the package) or
``python -m hplcdad.gui``. It wraps the same readers and writers as the
Python API: choose a file or folder, an output format and a folder, and
press Convert.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import traceback
import warnings
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .sequence import DADSequence

# key: (label, file suffix)
INPUT_FORMATS = {
    "chromeleon": ("Chromeleon text export (.txt)", ".txt"),
    "cmbx": ("Chromeleon backup (.cmbx)", ".cmbx"),
    "hdf5": ("hplcdad HDF5 (.h5)", ".h5"),
}
OUTPUT_FORMATS = {
    "hdf5": ("HDF5 (.h5)", ".h5"),
    "chromeleon": ("Chromeleon text export (.txt)", ".txt"),
}
AUTO = "Auto-detect"
DEFAULT_TIMEZONE = "Europe/Copenhagen"
COMMON_TIMEZONES = (
    "Europe/Copenhagen", "Europe/London", "Europe/Berlin", "UTC",
    "America/New_York", "America/Chicago", "America/Los_Angeles", "Asia/Tokyo",
)


class Cancelled(Exception):
    """Raised from a progress callback when the user presses Cancel."""


# --------------------------------------------------------------- conversion
# Plain functions, independent of the window, so they can be tested.

def detect_format(source) -> str | None:
    """Guess the input format of a file or folder from file extensions.

    For a folder, the most common supported extension among its files wins.
    Returns a key of INPUT_FORMATS, or None if nothing matches.
    """
    path = Path(source)
    by_suffix = {suffix: key for key, (_, suffix) in INPUT_FORMATS.items()}
    if path.is_file():
        return by_suffix.get(path.suffix.lower())
    if path.is_dir():
        counts = Counter(
            p.suffix.lower() for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in by_suffix
        )
        if counts:
            return by_suffix[counts.most_common(1)[0][0]]
    return None


def default_output_folder(source) -> Path:
    """Where to write by default: next to the input.

    A file (including a .cmbx archive) is converted into the folder it is
    in; a folder of files is converted into that same folder.
    """
    path = Path(source)
    return path if path.is_dir() else path.parent


def subfolder_name(source, output_format: str) -> str:
    """Name of the optional subfolder, like "<input name> (h5)"."""
    path = Path(source)
    suffix = OUTPUT_FORMATS[output_format][1].lstrip(".")
    name = path.stem if path.is_file() else path.name
    return f"{name} ({suffix})"


def output_folder(folder, source, output_format: str, subfolder: bool = False) -> Path:
    """The folder files are written to: ``folder``, or a subfolder of it."""
    folder = Path(folder)
    if subfolder:
        return folder / subfolder_name(source, output_format)
    return folder


def load(source, input_format: str, progress=None) -> DADSequence:
    """Read a file or folder in ``input_format`` into a DADSequence."""
    if input_format == "chromeleon":
        return DADSequence.from_chromeleon(source, progress=progress)
    if input_format == "cmbx":
        return DADSequence.from_cmbx(source, progress=progress)
    if input_format == "hdf5":
        return DADSequence.from_hdf5(source, progress=progress)
    raise ValueError(f"Unknown input format {input_format!r}.")


def save(sequence: DADSequence, folder, output_format: str, *, overwrite=False,
         timezone=DEFAULT_TIMEZONE, progress=None) -> list[Path]:
    """Write every run of ``sequence`` to ``folder`` in ``output_format``."""
    if output_format == "hdf5":
        return sequence.to_hdf5(folder, overwrite=overwrite, progress=progress)
    if output_format == "chromeleon":
        return sequence.to_chromeleon(
            folder, overwrite=overwrite, timezone=timezone, progress=progress
        )
    raise ValueError(f"Unknown output format {output_format!r}.")


# ------------------------------------------------------------------- window

# Colours for what ttk themes do not cover (the log, a plain Tk widget) and for
# hint text, per Sun Valley mode. ``None`` is the default ttk theme, where the
# log keeps Tk's own colours.
PALETTES = {
    None: {"hint": "gray"},
    "light": {
        "hint": "#616161", "log_bg": "#ffffff", "log_fg": "#1c1c1c",
        "select_bg": "#2f60d8", "select_fg": "#ffffff",
    },
    "dark": {
        "hint": "#a8a8a8", "log_bg": "#2b2b2b", "log_fg": "#fafafa",
        "select_bg": "#2f60d8", "select_fg": "#ffffff",
    },
}
SUN_VALLEY_THEMES = {"sun-valley-light": "light", "sun-valley-dark": "dark"}


def apply_theme(root) -> str | None:
    """Apply the Sun Valley theme if sv-ttk is installed.

    Follows the system's light or dark setting when darkdetect is installed,
    and uses light otherwise.

    Parameters
    ----------
    root : tkinter.Tk
        The main window, before any widgets are added.

    Returns
    -------
    str or None
        ``"light"`` or ``"dark"``, or ``None`` if the default ttk theme is kept.
    """
    try:
        import sv_ttk
    except ImportError:
        return None
    mode = "light"
    try:
        import darkdetect
        if darkdetect.isDark():
            mode = "dark"
    except Exception:   # not installed, or the system setting cannot be read
        pass
    try:
        sv_ttk.set_theme(mode, root)
    except Exception:   # a broken theme install should not stop the window
        return None
    return mode


def theme_mode(root) -> str | None:
    """``"light"`` or ``"dark"`` if a Sun Valley theme is active, else ``None``."""
    from tkinter import ttk
    return SUN_VALLEY_THEMES.get(ttk.Style(root).theme_use())


def _dark_title_bar(root):
    """Ask Windows to draw a dark title bar; does nothing elsewhere or on failure."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        on = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE is 20, or 19 on Windows 10 before 20H1
        for attribute in (20, 19):
            result = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attribute, ctypes.byref(on), ctypes.sizeof(on)
            )
            if result == 0:
                break
    except (AttributeError, OSError):
        pass


def main():
    """Open the converter window."""
    import tkinter as tk

    try:   # sharp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass

    try:   # own taskbar entry and icon on Windows, instead of grouping under python
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("hplcdad.converter")
    except (AttributeError, OSError):
        pass

    root = tk.Tk()
    apply_theme(root)   # optional: keeps the default ttk theme without sv-ttk
    ConverterApp(root)
    root.mainloop()


class ConverterApp:
    POLL_MS = 50

    def _set_icon(self):
        """Use the packaged icon for the title bar and taskbar; keep Tk's default if it fails.

        Only the PNG is used: iconphoto sets both the title bar and the taskbar
        icon on Windows. icon.ico is kept for shortcuts, but not given to Tk,
        whose .ico reader may not handle the PNG-compressed images in it.
        """
        icon_path = Path(__file__).parent / "icons" / "icon.png"
        try:
            self.icon = self.tk.PhotoImage(file=str(icon_path))   # keep a reference
            self.root.iconphoto(True, self.icon)
        except (self.tk.TclError, OSError) as e:
            warnings.warn(f"Could not load the window icon {str(icon_path)!r}: {e}", stacklevel=2)

    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        root.title("hplcdad converter")
        self._set_icon()
        self.theme = theme_mode(root)   # "light", "dark" or None (default ttk theme)

        self.messages = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker = None
        self.suggested_output = ""
        self.last_output = None

        self.source_var = tk.StringVar()
        self.input_format_var = tk.StringVar(value=AUTO)
        self.detected_var = tk.StringVar()
        self.output_format_var = tk.StringVar(value="hdf5")   # key of OUTPUT_FORMATS
        self.output_format_label_var = tk.StringVar(value=OUTPUT_FORMATS["hdf5"][0])
        self.timezone_var = tk.StringVar(value=DEFAULT_TIMEZONE)
        self.output_var = tk.StringVar()
        self.same_folder_var = tk.BooleanVar(value=False)
        self.subfolder_var = tk.BooleanVar(value=False)
        self.subfolder_hint_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Choose a file or folder to convert.")

        # sv-ttk recolours all plain Tk widgets whenever a theme change is handled,
        # which would undo the log colours; put them back each time. Bound first,
        # since every style change below leads to such a theme change.
        root.bind("<<ThemeChanged>>", self._on_theme_changed, add="+")
        self._configure_styles()
        self._build_layout()
        self._apply_theme_colours()

        self.on_output_format_changed()
        root.update_idletasks()
        root.minsize(max(640, root.winfo_reqwidth()), max(560, root.winfo_reqheight()))
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # -------------------------------------------------------------- layout

    SECTION = 12    # px around and between sections
    ROW = 3         # px above and below each row inside a section (6 between rows)
    GAP = 8         # px between a widget and the hint or button next to it

    def _configure_styles(self):
        """Fonts and styles shared by the window; colours follow in _apply_theme_colours."""
        from tkinter import font as tkfont

        style = self.ttk.Style(self.root)
        style.configure("Hint.TLabel", foreground=PALETTES[self.theme]["hint"])
        # Let pending theme changes be handled now, before any widgets exist:
        # sv-ttk sets its colours and fonts only then.
        self.root.update_idletasks()
        # Section headings: the theme's normal font in bold. That is the platform's
        # TkDefaultFont in the default theme, and sv-ttk's own font under Sun Valley.
        base = style.lookup(".", "font") or "TkDefaultFont"
        self.heading_font = tkfont.Font(root=self.root, font=base)
        self.heading_font.configure(weight="bold")
        style.configure("TLabelframe.Label", font=self.heading_font)

    def _build_layout(self):
        """Create the Input and Output sections, the action row, progress and log."""
        tk, ttk = self.tk, self.ttk
        body = ttk.Frame(self.root, padding=self.SECTION)
        body.grid(sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(4, weight=1)   # the log takes any extra height
        row = {"pady": self.ROW}

        # All drop-down lists share one width, wide enough for the longest entry.
        input_labels = [AUTO] + [label for label, _ in INPUT_FORMATS.values()]
        output_labels = [label for label, _ in OUTPUT_FORMATS.values()]
        box_width = max(map(len, input_labels + output_labels + list(COMMON_TIMEZONES))) + 4

        # Input
        inp = ttk.Labelframe(body, text="Input", padding=self.SECTION)
        inp.grid(row=0, column=0, sticky="ew")
        inp.columnconfigure(1, weight=1)

        ttk.Label(inp, text="Path:").grid(row=0, column=0, sticky="w", **row)
        ttk.Entry(inp, textvariable=self.source_var).grid(
            row=0, column=1, sticky="ew", padx=(self.GAP, 0), **row
        )
        buttons = ttk.Frame(inp)
        buttons.grid(row=0, column=2, sticky="e", padx=(self.GAP, 0), **row)
        ttk.Button(buttons, text="File…", command=self.choose_file).pack(side="left")
        ttk.Button(buttons, text="Folder…", command=self.choose_folder).pack(
            side="left", padx=(self.GAP // 2, 0)
        )
        self.source_var.trace_add("write", lambda *_: self.on_source_changed())

        ttk.Label(inp, text="Format:").grid(row=1, column=0, sticky="w", **row)
        line = ttk.Frame(inp)
        line.grid(row=1, column=1, columnspan=2, sticky="w", padx=(self.GAP, 0), **row)
        format_box = ttk.Combobox(
            line, textvariable=self.input_format_var, state="readonly",
            values=input_labels, width=box_width,
        )
        format_box.pack(side="left")
        format_box.bind("<<ComboboxSelected>>", lambda _: self.on_source_changed())
        ttk.Label(line, textvariable=self.detected_var, style="Hint.TLabel").pack(
            side="left", padx=(self.GAP, 0)
        )

        # Output
        out = ttk.Labelframe(body, text="Output", padding=self.SECTION)
        out.grid(row=1, column=0, sticky="ew", pady=(self.SECTION, 0))
        out.columnconfigure(1, weight=1)

        ttk.Label(out, text="Format:").grid(row=0, column=0, sticky="w", **row)
        self.output_format_box = ttk.Combobox(
            out, textvariable=self.output_format_label_var, state="readonly",
            values=output_labels, width=box_width,
        )
        self.output_format_box.grid(row=0, column=1, sticky="w", padx=(self.GAP, 0), **row)
        self.output_format_box.bind(
            "<<ComboboxSelected>>", lambda _: self.on_output_format_changed()
        )

        ttk.Label(out, text="Time zone:").grid(row=1, column=0, sticky="w", **row)
        line = ttk.Frame(out)
        line.grid(row=1, column=1, columnspan=2, sticky="w", padx=(self.GAP, 0), **row)
        self.timezone_box = ttk.Combobox(
            line, textvariable=self.timezone_var, values=COMMON_TIMEZONES, width=box_width
        )
        self.timezone_box.pack(side="left")
        ttk.Label(
            line, text="Instrument time zone, for Chromeleon output", style="Hint.TLabel"
        ).pack(side="left", padx=(self.GAP, 0))

        ttk.Label(out, text="Folder:").grid(row=2, column=0, sticky="w", **row)
        self.output_entry = ttk.Entry(out, textvariable=self.output_var)
        self.output_entry.grid(row=2, column=1, sticky="ew", padx=(self.GAP, 0), **row)
        self.browse_output_button = ttk.Button(
            out, text="Browse…", command=self.choose_output
        )
        self.browse_output_button.grid(row=2, column=2, sticky="e", padx=(self.GAP, 0), **row)

        ttk.Checkbutton(
            out, text="Same folder as the input", variable=self.same_folder_var,
            command=self.on_same_folder_changed,
        ).grid(row=3, column=1, columnspan=2, sticky="w", padx=(self.GAP, 0), **row)
        line = ttk.Frame(out)
        line.grid(row=4, column=1, columnspan=2, sticky="w", padx=(self.GAP, 0), **row)
        ttk.Checkbutton(
            line, text="Put the files in a new subfolder", variable=self.subfolder_var,
            command=self._update_subfolder_hint,
        ).pack(side="left")
        ttk.Label(line, textvariable=self.subfolder_hint_var, style="Hint.TLabel").pack(
            side="left", padx=(self.GAP, 0)
        )

        # Actions: Convert is the main button (accent colour under Sun Valley)
        actions = ttk.Frame(body)
        actions.grid(row=2, column=0, sticky="ew", pady=(self.SECTION, 0))
        self.convert_button = ttk.Button(
            actions, text="Convert", command=self.start, default="active", width=12
        )
        if self.theme:   # Accent.TButton only exists in the Sun Valley theme
            self.convert_button.configure(style="Accent.TButton")
        self.convert_button.pack(side="left")
        self.cancel_button = ttk.Button(
            actions, text="Cancel", command=self.cancel, state="disabled"
        )
        self.cancel_button.pack(side="left", padx=(self.GAP, 0))
        self.open_button = ttk.Button(
            actions, text="Open output folder", command=self.open_output, state="disabled"
        )
        self.open_button.pack(side="right")

        # Progress and status
        status = ttk.Frame(body)
        status.grid(row=3, column=0, sticky="ew", pady=(self.SECTION, 0))
        status.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(status, mode="determinate", maximum=1)
        self.progress.grid(row=0, column=0, sticky="ew")
        ttk.Label(status, textvariable=self.status_var).grid(
            row=1, column=0, sticky="w", pady=(self.ROW * 2, 0)
        )

        # Log: a plain Tk Text with a ttk scrollbar, in a monospace font
        log_frame = ttk.Labelframe(body, text="Log", padding=self.SECTION // 2)
        log_frame.grid(row=4, column=0, sticky="nsew", pady=(self.SECTION, 0))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_box = tk.Text(
            log_frame, height=10, state="disabled", wrap="word", font="TkFixedFont",
            relief="flat", borderwidth=0, highlightthickness=0, padx=6, pady=4,
        )
        self.log_box.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_box.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_box.configure(yscrollcommand=scrollbar.set)

    def _apply_theme_colours(self):
        """Colour the parts ttk themes do not reach: the log and, on Windows, the title bar."""
        self._colour_log()
        if self.theme == "dark":
            _dark_title_bar(self.root)

    def _colour_log(self):
        """Set the log's colours to match the Sun Valley mode; no change in the default theme."""
        palette = PALETTES[self.theme]
        if "log_bg" in palette and hasattr(self, "log_box"):   # may run before the log exists
            self.log_box.configure(
                background=palette["log_bg"], foreground=palette["log_fg"],
                insertbackground=palette["log_fg"],
                selectbackground=palette["select_bg"], selectforeground=palette["select_fg"],
            )

    def _on_theme_changed(self, event):
        # The event reaches the main window once per widget; react only to its own.
        # after_idle runs after sv-ttk's handler. Only a plain Tk widget is changed
        # here, never a ttk style, so this does not set off another theme change.
        if event.widget is self.root:
            self.root.after_idle(self._colour_log)

    # ------------------------------------------------------------ choosing

    def choose_file(self):
        from tkinter import filedialog
        suffixes = " ".join(f"*{s}" for _, s in INPUT_FORMATS.values())
        path = filedialog.askopenfilename(
            title="Choose a file to convert",
            initialdir=self._initial_dir(),
            filetypes=[("Supported files", suffixes)]
            + [(label, f"*{s}") for label, s in INPUT_FORMATS.values()]
            + [("All files", "*.*")],
        )
        if path:
            self.source_var.set(str(Path(path)))

    def choose_folder(self):
        from tkinter import filedialog
        path = filedialog.askdirectory(
            title="Choose a folder of files to convert", initialdir=self._initial_dir()
        )
        if path:
            self.source_var.set(str(Path(path)))

    def choose_output(self):
        from tkinter import filedialog
        path = filedialog.askdirectory(
            title="Choose the output folder", initialdir=self._initial_dir()
        )
        if path:
            self.output_var.set(str(Path(path)))

    def _initial_dir(self):
        source = Path(self.source_var.get().strip())
        if source.is_file():
            return str(source.parent)
        if source.is_dir():
            return str(source)
        return None

    def input_format(self) -> str | None:
        chosen = self.input_format_var.get()
        if chosen == AUTO:
            return detect_format(self.source_var.get().strip())
        return next(key for key, (label, _) in INPUT_FORMATS.items() if label == chosen)

    def on_source_changed(self):
        source = self.source_var.get().strip()
        if not source or not Path(source).exists():
            self.detected_var.set("")
            return
        if self.input_format_var.get() == AUTO:
            key = detect_format(source)
            self.detected_var.set(
                f"Detected: {INPUT_FORMATS[key][0]}" if key else "No supported files found"
            )
        else:
            self.detected_var.set("")
        self._suggest_output()

    def on_output_format_changed(self):
        chosen = self.output_format_label_var.get()
        self.output_format_var.set(
            next(key for key, (label, _) in OUTPUT_FORMATS.items() if label == chosen)
        )
        chromeleon = self.output_format_var.get() == "chromeleon"
        self.timezone_box.configure(state="normal" if chromeleon else "disabled")
        self._suggest_output()

    def _suggest_output(self):
        """Fill in a default output folder, unless the user typed their own."""
        source = self.source_var.get().strip()
        current = self.output_var.get().strip()
        if not source or not Path(source).exists():
            return
        self._update_subfolder_hint()
        if current and current != self.suggested_output and not self.same_folder_var.get():
            return
        self.suggested_output = str(default_output_folder(source))
        self.output_var.set(self.suggested_output)

    def on_same_folder_changed(self):
        """Lock the output folder to the input's folder while the box is ticked."""
        same = self.same_folder_var.get()
        state = "disabled" if same else "normal"
        self.output_entry.configure(state=state)
        self.browse_output_button.configure(state=state)
        if same:
            self._suggest_output()

    def _update_subfolder_hint(self):
        """Show the subfolder's name next to the checkbox while it is ticked."""
        source = self.source_var.get().strip()
        if self.subfolder_var.get() and source and Path(source).exists():
            self.subfolder_hint_var.set(
                subfolder_name(source, self.output_format_var.get())
            )
        else:
            self.subfolder_hint_var.set("")

    # ------------------------------------------------------------- running

    def start(self):
        from tkinter import messagebox

        source = self.source_var.get().strip()
        output = self.output_var.get().strip()
        if not source or not Path(source).exists():
            messagebox.showerror("hplcdad", "Choose an input file or folder that exists.")
            return
        if self.same_folder_var.get():
            output = str(default_output_folder(source))
        input_format = self.input_format()
        if input_format is None:
            messagebox.showerror(
                "hplcdad",
                "Could not tell the input format from the file extensions.\n"
                "Choose the input format from the list.",
            )
            return
        if not output:
            messagebox.showerror("hplcdad", "Choose an output folder.")
            return
        output_format = self.output_format_var.get()
        timezone = self.timezone_var.get().strip()
        if output_format == "chromeleon":
            try:
                ZoneInfo(timezone)
            except (ZoneInfoNotFoundError, ValueError):
                messagebox.showerror(
                    "hplcdad",
                    f"Unknown time zone {timezone!r}.\nUse an IANA name such as "
                    f"'Europe/Copenhagen' or 'UTC'.",
                )
                return
        output = str(output_folder(output, source, output_format, self.subfolder_var.get()))

        self.log(
            f"Converting {source}\n  {INPUT_FORMATS[input_format][0]} → "
            f"{OUTPUT_FORMATS[output_format][0]}\n  into {output}"
        )
        job = dict(output=output, output_format=output_format, timezone=timezone)
        self._run_worker(self._convert_job, source, input_format, job)

    def _run_worker(self, target, *args):
        self.cancel_event.clear()
        self.convert_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.open_button.configure(state="disabled")
        self.worker = threading.Thread(target=target, args=args, daemon=True)
        self.worker.start()
        self.root.after(self.POLL_MS, self.poll)

    def _progress_callback(self, step):
        def callback(done, total):
            if self.cancel_event.is_set():
                raise Cancelled
            self.messages.put(("progress", step, done, total))
        return callback

    def _convert_job(self, source, input_format, job):
        """Runs in the worker thread; talks to the window only via the queue."""
        try:
            self.messages.put(("progress", "Reading", 0, 0))
            sequence = load(source, input_format, progress=self._progress_callback("Reading"))
            self.messages.put(("log", f"Read {len(sequence)} run(s)."))
        except Cancelled:
            self.messages.put(("cancelled",))
            return
        except Exception as e:
            self.messages.put(("error", _describe(e)))
            return
        self._save_job(sequence, job, overwrite=False)

    def _save_job(self, sequence, job, overwrite):
        try:
            paths = save(
                sequence, job["output"], job["output_format"], overwrite=overwrite,
                timezone=job["timezone"], progress=self._progress_callback("Writing"),
            )
        except Cancelled:
            self.messages.put(("cancelled",))
        except FileExistsError as e:
            self.messages.put(("exists", str(e), sequence, job))
        except Exception as e:
            self.messages.put(("error", _describe(e)))
        else:
            self.messages.put(("done", paths, job["output"]))

    def poll(self):
        """Handle messages from the worker; runs in the window's thread."""
        from tkinter import messagebox

        finished = False
        try:
            while True:
                message = self.messages.get_nowait()
                kind = message[0]
                if kind == "progress":
                    self._show_progress(*message[1:])
                elif kind == "log":
                    self.log(message[1])
                elif kind == "done":
                    paths, folder = message[1], message[2]
                    self.last_output = folder
                    self.log(f"Wrote {len(paths)} file(s) to {folder}\n")
                    self._finish(f"Done: {len(paths)} file(s) written.", complete=True)
                    finished = True
                elif kind == "cancelled":
                    self.log("Cancelled. Files written so far are kept.\n")
                    self._finish("Cancelled.")
                    finished = True
                elif kind == "error":
                    self.log(f"Error: {message[1]}\n")
                    self._finish("Failed; see the log below.")
                    messagebox.showerror("hplcdad", message[1])
                    finished = True
                elif kind == "exists":
                    text, sequence, job = message[1:]
                    if messagebox.askyesno(
                        "hplcdad",
                        f"{text.split(',')[0]} in\n{job['output']}\n\nReplace them?",
                    ):
                        self.log("Replacing existing files.")
                        self._run_worker(self._save_job, sequence, job, True)
                        return   # the new worker restarts polling
                    self.log("Stopped: output files already exist.\n")
                    self._finish("Nothing written; files already exist.")
                    finished = True
        except queue.Empty:
            pass
        if not finished:
            self.root.after(self.POLL_MS, self.poll)

    def _show_progress(self, step, done, total):
        if total == 0:   # total not known yet (e.g. counting injections)
            if str(self.progress.cget("mode")) != "indeterminate":
                self.progress.configure(mode="indeterminate")
                self.progress.start(15)
            self.status_var.set(f"{step}…")
            return
        if str(self.progress.cget("mode")) != "determinate":
            self.progress.stop()
            self.progress.configure(mode="determinate")
        self.progress.configure(maximum=total, value=done)
        self.status_var.set(f"{step}: {done} of {total}")

    def _finish(self, status, complete=False):
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=1, value=1 if complete else 0)
        self.status_var.set(status)
        self.convert_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        if self.last_output and Path(self.last_output).is_dir():
            self.open_button.configure(state="normal")

    def cancel(self):
        self.cancel_event.set()
        self.cancel_button.configure(state="disabled")
        self.status_var.set("Cancelling after the current file…")

    def open_output(self):
        if not self.last_output:
            return
        if sys.platform == "win32":
            os.startfile(self.last_output)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", self.last_output])

    def on_close(self):
        self.cancel_event.set()
        self.root.destroy()

    def log(self, text):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")


def _describe(error: Exception) -> str:
    """A readable one-paragraph message for an error shown to the user."""
    if isinstance(error, ImportError) and "h5py" in str(error):
        return f"{error}\n\nInstall it with:  pip install h5py"
    if isinstance(error, (ValueError, FileNotFoundError, ImportError, OSError)):
        return str(error)
    return "".join(traceback.format_exception_only(error)).strip()


if __name__ == "__main__":
    main()
