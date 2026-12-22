"""Pictures of SBC for the pages of the section App.

SBC opens its own examples, calculates them, and keeps pictures of
its windows. Nothing appears on the screen. It needs SBC::

    pip install -e . -e ./sbc
    python docs/scripts/generate_app_figures.py
"""

import os
from io import BytesIO
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_SCALE_FACTOR", "1.5")

from PIL import Image
from PySide6.QtCore import QBuffer
from sbc.app import make_app, settle, wait
from sbc.topography import TopographyDialog
from sbc.window import MainWindow

from sbc import reading

FOLDER = Path(__file__).parents[1] / "source" / "images" / "app"
SOUNDINGS, PROFILES, LINE, RECORDINGS = reading.EXAMPLES


def keep(widget, name):
    """Save the picture of a window, with few colors to be light."""
    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.ReadWrite)
    widget.grab().save(buffer, "PNG")
    picture = Image.open(BytesIO(bytes(buffer.data())))
    picture.convert("RGB").quantize(
        256, dither=Image.Dither.NONE
    ).save(FOLDER / f"{name}.png", optimize=True)


def open_window(width=1280, height=800):
    window = MainWindow(remember=False)
    window.resize(width, height)
    window.show()
    return window


def close(window):
    window.project.changed = False
    window.close()


def draw_soundings():
    window = open_window()
    window.example(SOUNDINGS)
    window.invert_all()
    wait(window)
    window.bottom.setCurrentIndex(0)
    settle()
    keep(window, "sounding_and_layers")
    window.find_equivalents()
    settle()
    keep(window, "sounding_equivalent_layers")
    window.make_section()
    window.bottom_dock.hide()
    settle(700)
    keep(window, "section_between_soundings")
    close(window)


def draw_profile():
    window = open_window()
    window.example(PROFILES)
    window.open_item(window.project.items[-1])
    window.invert()
    wait(window)
    keep(window, "profile_and_station")
    close(window)


def draw_line():
    window = open_window(1360, 900)
    window.example(LINE)
    settle(700)
    keep(window, "line_measured")
    window.invert()

    def look(step):
        if step["stage"] == "inversion" and step["step"] == 4:
            settle(150)
            keep(window, "line_during_inversion")

    window.worker.progressed.connect(look)
    wait(window)
    settle(1200)
    keep(window, "line_result")
    window.show_whole()
    settle(700)
    keep(window, "line_figure_alone")
    close(window)


def draw_recordings():
    window = open_window(1360, 960)
    window.example(RECORDINGS)
    window.invert()
    wait(window)
    window.bottom_dock.hide()
    settle(700)
    keep(window, "ssip_line_on_a_hill")
    dialog = TopographyDialog(window.item, "", window)
    dialog.show()
    settle()
    keep(dialog, "topography_window")
    dialog.close()
    # The middle of the polarized zone, under the top of the hill.
    window.show_spectrum(235, 25)
    settle()
    keep(window.beside, "ssip_spectrum_of_a_block")
    window.beside.close()
    window.show_help("settings")
    settle()
    keep(window.help, "help_window")
    window.help.close()
    close(window)


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    make_app()
    draw_soundings()
    draw_profile()
    draw_line()
    draw_recordings()
