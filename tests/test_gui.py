import sys
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hplcdad import DADMeta, DADRun, DADSequence
from hplcdad.gui import (
    OUTPUT_FORMATS, Cancelled, default_output_folder, detect_format, load, output_folder, save,
    subfolder_name,
)
from hplcdad.readers.chromeleon_cmbx import count_cmbx_fields


def make_run(number):
    time = np.arange(50) * 0.01
    wavelength = np.arange(200.0, 220.0, 2.0)
    intensity = np.random.default_rng(number).normal(0, 10, (len(time), len(wavelength)))
    meta = DADMeta(
        sample_name=f"Brew {number}",
        sequence="Test sequence",
        injection_datetime=datetime(2026, 10, 21, 13, number, 0),
        injection_number=number,
    )
    return DADRun(time, wavelength, intensity, meta)


@pytest.fixture
def export_folder(tmp_path):
    folder = tmp_path / "exports"
    DADSequence([make_run(i) for i in (1, 2, 3)]).to_chromeleon(folder)
    return folder


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, done, total):
        self.calls.append((done, total))


def test_detect_format(tmp_path, export_folder):
    assert detect_format(export_folder) == "chromeleon"
    assert detect_format(next(export_folder.glob("*.txt"))) == "chromeleon"
    (tmp_path / "a.cmbx").write_bytes(b"")
    assert detect_format(tmp_path / "a.cmbx") == "cmbx"
    (tmp_path / "notes.docx").write_bytes(b"")
    assert detect_format(tmp_path / "notes.docx") is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_format(empty) is None


def test_default_output_folder(tmp_path, export_folder):
    assert default_output_folder(export_folder) == export_folder
    archive = tmp_path / "Spike.cmbx"
    archive.write_bytes(b"")
    assert default_output_folder(archive) == tmp_path
    one_file = next(export_folder.glob("*.txt"))
    assert default_output_folder(one_file) == export_folder


def test_output_folder_subfolder_only_when_asked(tmp_path, export_folder):
    out = tmp_path / "out"
    assert output_folder(out, export_folder, "hdf5") == out
    assert output_folder(out, export_folder, "hdf5", subfolder=True) == out / "exports (h5)"
    archive = tmp_path / "Spike.cmbx"
    archive.write_bytes(b"")
    assert subfolder_name(archive, "chromeleon") == "Spike (txt)"


def test_text_to_hdf5_and_back_with_progress(tmp_path, export_folder):
    pytest.importorskip("h5py")
    reading = Recorder()
    seq = load(export_folder, "chromeleon", progress=reading)
    assert reading.calls == [(0, 3), (1, 3), (2, 3), (3, 3)]

    writing = Recorder()
    paths = save(seq, tmp_path / "h5", "hdf5", progress=writing)
    assert len(paths) == 3
    assert writing.calls == [(0, 3), (1, 3), (2, 3), (3, 3)]

    back = load(tmp_path / "h5", "hdf5")
    paths = save(back, tmp_path / "txt", "chromeleon", timezone="UTC")
    assert sorted(p.name for p in paths) == ["Brew 1.txt", "Brew 2.txt", "Brew 3.txt"]
    again = load(tmp_path / "txt", "chromeleon")
    np.testing.assert_allclose(again[0].intensity, seq[0].intensity, atol=1e-6)


def test_save_refuses_to_overwrite_unless_asked(tmp_path, export_folder):
    seq = load(export_folder, "chromeleon")
    save(seq, tmp_path / "out", "chromeleon")
    with pytest.raises(FileExistsError):
        save(seq, tmp_path / "out", "chromeleon")
    save(seq, tmp_path / "out", "chromeleon", overwrite=True)


def test_cancel_from_progress_stops_writing(tmp_path, export_folder):
    seq = load(export_folder, "chromeleon")

    def cancel_after_first(done, total):
        if done == 1:
            raise Cancelled

    with pytest.raises(Cancelled):
        save(seq, tmp_path / "out", "chromeleon", progress=cancel_after_first)
    assert len(list((tmp_path / "out").glob("*.txt"))) == 1


def test_count_cmbx_fields_reads_only_the_header(tmp_path):
    header = """<root>
      <ChromeleonElement ItemType="Dionex.Chromeleon.Data.Sequence" Name="Seq"/>
      <ChromeleonElement ItemType="Dionex.Chromeleon.Data.Injection" Name="A">
        <Signal RawDataFilename="a.sfd"/>
      </ChromeleonElement>
      <ChromeleonElement ItemType="Dionex.Chromeleon.Data.Injection" Name="Wash"/>
      <ChromeleonElement ItemType="Dionex.Chromeleon.Data.Injection" Name="B">
        <Signal RawDataFilename="b.sfd"/>
      </ChromeleonElement>
    </root>"""
    path = tmp_path / "test.cmbx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("header.xml", header)
    assert count_cmbx_fields(path) == 2

    not_zip = tmp_path / "bad.cmbx"
    not_zip.write_text("hello")
    with pytest.raises(ValueError, match="not a Chromeleon .cmbx archive"):
        count_cmbx_fields(not_zip)


@pytest.fixture
def tk_root():
    """A hidden Tk main window; skips the test where Tk cannot open one."""
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    root.withdraw()
    yield root
    root.destroy()


def test_window_opens_without_theme(tk_root, monkeypatch):
    from tkinter import ttk
    from hplcdad.gui import PALETTES, ConverterApp, apply_theme

    monkeypatch.setitem(sys.modules, "sv_ttk", None)   # makes "import sv_ttk" fail
    default_theme = ttk.Style(tk_root).theme_use()
    assert apply_theme(tk_root) is None
    assert ttk.Style(tk_root).theme_use() == default_theme

    app = ConverterApp(tk_root)
    assert app.theme is None
    assert str(app.convert_button.cget("style")) == ""   # no Accent.TButton here
    assert ttk.Style(tk_root).lookup("Hint.TLabel", "foreground") == PALETTES[None]["hint"]


@pytest.mark.parametrize("dark", [False, True])
def test_window_opens_with_sun_valley_theme(tk_root, monkeypatch, dark):
    pytest.importorskip("sv_ttk")
    from tkinter import ttk
    from hplcdad.gui import PALETTES, ConverterApp, apply_theme

    # Stand-in for darkdetect, so the test does not depend on the system setting
    monkeypatch.setitem(sys.modules, "darkdetect", SimpleNamespace(isDark=lambda: dark))
    mode = "dark" if dark else "light"
    assert apply_theme(tk_root) == mode

    app = ConverterApp(tk_root)
    assert app.theme == mode
    assert str(app.convert_button.cget("style")) == "Accent.TButton"
    # sv-ttk recolours plain Tk widgets when pending theme events are handled;
    # the log colours must survive that.
    tk_root.update()
    palette = PALETTES[mode]
    assert str(app.log_box.cget("background")) == palette["log_bg"]
    assert str(app.log_box.cget("foreground")) == palette["log_fg"]
    assert str(app.log_box.cget("insertbackground")) == palette["log_fg"]
    assert ttk.Style(tk_root).lookup("Hint.TLabel", "foreground") == palette["hint"]
    assert app.heading_font.actual("weight") == "bold"
    app.log("Converting …")   # the log still works when themed
    assert "Converting" in app.log_box.get("1.0", "end")


def test_window_opens_and_suggests_output(tk_root, export_folder):
    from hplcdad.gui import ConverterApp

    app = ConverterApp(tk_root)
    assert app.icon.width() == 256   # the packaged icon loaded
    app.source_var.set(str(export_folder))
    assert app.input_format() == "chromeleon"
    assert Path(app.output_var.get()) == default_output_folder(export_folder)
    assert str(app.timezone_box.cget("state")) == "disabled"
    assert app.subfolder_var.get() is False   # no subfolder by default
    assert app.subfolder_hint_var.get() == ""

    assert app.output_format_box.cget("values") == tuple(
        label for label, _ in OUTPUT_FORMATS.values()
    )
    app.output_format_label_var.set(OUTPUT_FORMATS["chromeleon"][0])
    app.on_output_format_changed()
    assert app.output_format_var.get() == "chromeleon"
    assert Path(app.output_var.get()) == default_output_folder(export_folder)
    assert str(app.timezone_box.cget("state")) == "normal"

    app.subfolder_var.set(True)
    app._update_subfolder_hint()
    assert app.subfolder_hint_var.get() == "exports (txt)"

    # "Same folder as the input" overrides a typed folder and locks the field
    assert app.same_folder_var.get() is False
    app.output_var.set(str(export_folder.parent / "elsewhere"))
    app.same_folder_var.set(True)
    app.on_same_folder_changed()
    assert Path(app.output_var.get()) == export_folder
    assert str(app.output_entry.cget("state")) == "disabled"
    assert str(app.browse_output_button.cget("state")) == "disabled"

    app.same_folder_var.set(False)
    app.on_same_folder_changed()
    assert str(app.output_entry.cget("state")) == "normal"
