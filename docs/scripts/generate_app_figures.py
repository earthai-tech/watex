"""Pictures of SBC for the pages of the section App.

SBC opens its own examples, calculates them, and keeps pictures of
its windows and of their parts. Nothing appears on the screen. It
needs SBC::

    pip install -e . -e ./sbc
    python docs/scripts/generate_app_figures.py

Add names to draw only some of them: start, soundings, profile, looks,
interpretation, line, ip, madf, compare, display, blocks, choices,
study, noisy, sip, processing, recordings, files, license.
"""

import os
import sys
import tempfile
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_SCALE_FACTOR", "1.5")

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QBuffer, QPoint, QSettings
from PySide6.QtWidgets import QMenu, QTableView, QToolBar
from sbc.app import make_app, settle, wait
from sbc.license import Keeper
from sbc.loading import Splash
from sbc.panels import ImportDialog
from sbc.project import Line
from sbc.topography import TopographyDialog
from sbc.updates import Release, Updater
from sbc.window import MainWindow

import watex as wx
from sbc import license as rules
from sbc import licensing, reading, updating
from watex.survey import ElectricalSurvey

SOURCE = Path(__file__).parents[1] / "source"
FOLDER = SOURCE / "images" / "app"
DATA = SOURCE / "app" / "data"
SOUNDINGS, PROFILES, LINE, RECORDINGS, MAP, CROSS, FLAT = (
    reading.EXAMPLES
)


def picture(widget):
    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.ReadWrite)
    widget.grab().save(buffer, "PNG")
    return Image.open(BytesIO(bytes(buffer.data()))).convert("RGB")


def keep(source, name):
    """Save a window or a picture, with few colors to be light."""
    if not isinstance(source, Image.Image):
        source = picture(source)
    # A few passes keep the colors of small places, as the scales.
    light = source.convert("RGB").quantize(
        256, kmeans=4, dither=Image.Dither.NONE
    )
    light.save(FOLDER / f"{name}.png", optimize=True)


def join(pictures, *, down=False, gap=24):
    """Put pictures side by side, or one under the other."""
    sizes = [p.size[::-1] if down else p.size for p in pictures]
    size = (
        sum(w for w, _ in sizes) + gap * (len(sizes) - 1),
        max(h for _, h in sizes),
    )
    out = Image.new("RGB", size[::-1] if down else size, "white")
    place = 0
    for one, (length, _) in zip(pictures, sizes, strict=True):
        out.paste(one, (0, place) if down else (place, 0))
        place += length + gap
    return out


def number_parts(window, places):
    """Write 1, 2, 3 on the parts of a window."""
    out = picture(window)
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(25)
    ratio = out.width / window.width()
    for i, (x, y) in enumerate(places, 1):
        x, y, r = x * ratio, y * ratio, 19
        draw.ellipse(
            (x - r, y - r, x + r, y + r),
            fill="#b85505",
            outline="white",
            width=4,
        )
        draw.text((x, y), str(i), "white", font, anchor="mm")
    return out


def open_window(width=1280, height=800):
    window = MainWindow(remember=False)
    window.resize(width, height)
    window.show()
    return window


def close(window):
    window.project.changed = False
    window.close()


def invert(window, act=None):
    (act or window.invert)()
    wait(window)
    settle(700)


def draw_start():
    """SBC as it opens, and the page with its versions."""
    splash = Splash()
    splash.tell("Loading the calculations", 0.4)
    keep(splash, "splash")
    window = open_window(1120, 700)
    settle(700)
    keep(window, "first_start")
    window.show_help("about")
    window.help.resize(760, 560)
    settle()
    keep(window.help, "about_window")
    window.help.close()
    close(window)


def draw_updates():
    """The line and the window of a new version, as an example."""
    release = Release(
        "0.26.0",
        "- An example of a line that says what changed.\n"
        "- Another one, with its place in the menus: "
        "`Help > What is new`.",
        page="",
        installer="",
    )
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "settings.ini")
        updater = Updater(
            QSettings(path, QSettings.Format.IniFormat), Path(folder)
        )
        updater.automatic = False
        # The buttons of the installer for Windows.
        updating.can_install = lambda: True
        window = open_window(1120, 700)
        window.watch_updates(updater, first_start=True)
        updater.answered.emit([release])
        settle(700)
        keep(window, "update_bar")
        window.updates.auto.setChecked(True)
        window.show_updates()
        window.updates.resize(620, 330)
        settle()
        keep(window.updates, "update_window")
        window.updates.close()
        close(window)


def draw_license():
    """The window of the license, on the tenth day of a trial."""
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "settings.ini")
        settings = QSettings(path, QSettings.Format.IniFormat)
        keeper = Keeper(settings, Path(folder))
        first = date.today() - timedelta(9)
        settings.setValue("first_day", first.isoformat())
        rules.PUBLIC_KEYS = rules.PUBLIC_KEYS or ("00" * 32,)
        licensing.computer_code = lambda: "ABCD-EFGH"
        window = licensing.LicenseWindow(keeper)
        window.show()
        settle()
        keep(window, "license_window")
        window.close()


def draw_soundings():
    window = open_window()
    window.example(SOUNDINGS)
    keep(window.view, "sounding_measured")
    invert(window, window.invert_all)
    window.bottom.setCurrentIndex(0)
    settle()
    keep(window, "sounding_and_layers")
    keep(window.model_page, "layers_table")
    window.find_equivalents()
    settle()
    keep(window.view, "sounding_equivalent_layers")
    # The rock at 30 m, as if it was dragged there.
    model = window.item.model
    window.item.set_model(model.edited(model.resistivity, [1.5, 28.5]))
    window._model_changed()
    settle()
    keep(window.view, "sounding_changed_by_hand")
    window.undo()
    settle()
    whole = picture(window)
    high = window.centralWidget().mapTo(window, QPoint(0, 0)).y()
    ratio = whole.width / window.width()
    bar = window.menuBar().height()
    keep(
        whole.crop(
            (0, int(bar * ratio), whole.width, int((high - 4) * ratio))
        ),
        "toolbar_of_a_sounding",
    )
    keep(window.panel_dock, "settings_of_a_sounding")
    several = []
    for layers in (2, 3, 4):
        window.item.n_layers = layers
        invert(window)
        several.append(picture(window.view))
    keep(join(several, down=True), "sounding_two_to_four_layers")
    window.item.n_layers = 3
    invert(window)
    data = window.item.data
    bad = data.index[data["ab2"] == 100][0]
    data.loc[bad, "use"] = False
    window._fill_tables()
    window.view.refresh()
    window.bottom.setCurrentIndex(0)
    settle()
    for table in window.bottom.findChildren(QTableView):
        table.scrollToBottom()
    settle()
    keep(
        join(
            [picture(window.view), picture(window.bottom_dock)],
            down=True,
        ),
        "sounding_point_left_out",
    )
    data.loc[bad, "use"] = True
    window._fill_tables()
    window.view.refresh()
    window._arrange("tile")
    for item in window.project.of_kind("sounding"):
        window.open_item(item)
    window._arrange("tile")
    window.show_whole()
    window._arrange("tile")
    settle(700)
    keep(window, "figures_side_by_side")
    window.show_whole()
    window.make_section()
    settle(700)
    window._mode(window.area.ViewMode.TabbedView)
    window.bottom_dock.hide()
    settle(700)
    keep(window, "section_between_soundings")
    close(window)


def draw_profile():
    window = open_window()
    window.example(PROFILES)
    window.open_item(window.project.items[-1])
    invert(window)
    keep(window, "profile_and_station")
    free = picture(window.view)
    window.item.constraints = "360 cemetery"
    window._show_item(window.item)
    invert(window)
    keep(join([free, picture(window.view)]), "profile_with_constraint")
    close(window)


def draw_looks():
    """The grids of a sounding, and the smooth line of a profile."""
    window = open_window(1000, 520)
    window.example(SOUNDINGS)
    invert(window)
    window.show_whole()
    out = []
    for grid, color in (("dotted", "#222222"), ("paper", "navy")):
        window.set_look("curve_grid", grid)
        window.set_look("axis_color", color)
        settle()
        out.append(picture(window.view))
    keep(join(out, down=True, gap=0), "display_sounding_grids")
    window.set_look("curve_grid", "dotted")
    window.set_look("axis_color", "#222222")
    close(window)
    window = open_window()
    window.example(PROFILES)
    window.open_item(window.project.items[-1])
    invert(window)
    line = window.item
    out = []
    for look in ((1, "", "solid"), (5, "darkgreen", "dashed")):
        line.smooth, line.line_color, line.line_style = look
        window.view.refresh()
        settle()
        out.append(picture(window.view))
    keep(join(out), "profile_smooth")
    close(window)


def draw_interpretation():
    """What the layers and the lows can mean."""
    for example, tick, name in (
        (SOUNDINGS, "show_ground", "sounding_interpretation"),
        (PROFILES, "show_all", "profile_interpretation"),
    ):
        window = open_window(1360, 860)
        window.example(example)
        if example == PROFILES:
            window.open_item(window.project.items[-1])
        invert(window)
        setattr(window.item, tick, True)
        window._show_item(window.item)
        window.view.refresh()
        window.bottom.setCurrentWidget(window.meaning)
        settle(700)
        keep(window, name)
        close(window)


def draw_map():
    window = open_window()
    window.example(MAP)
    settle()
    keep(window, "map_of_lines")
    close(window)


def draw_fence():
    """Lines in 3D, as sections and as maps."""
    window = open_window(1360, 860)
    window.example(CROSS)
    invert(window, window.invert_all)
    fence = window.project.of_kind("fence")[0]
    window.open_item(fence)
    settle(900)
    keep(window, "lines_in_3d")
    fence.shown, fence.depths = "slices", "4 8 12"
    window._show_item(fence)
    window.view.refresh()
    settle(900)
    keep(window, "maps_in_3d")
    # Low hills around the channel.
    x, y = fence.data["easting"], fence.data["northing"]
    fence.data["elevation"] = 200 + 0.05 * y + 4 * np.cos(x / 25)
    fence.shown = "site"
    window._show_item(fence)
    window.view.refresh()
    settle(900)
    keep(window, "site_in_3d")
    close(window)


def hilly_lines():
    """Six lines on low hills, where a clay moves."""
    out = []
    for number in range(6):
        plan = wx.make_survey(
            "wenner", n_electrodes=36, separations=range(1, 11)
        )
        x = plan.electrodes["x"]
        ground = 240 + 5 * np.sin(x / 25 + number / 2) + x / 30
        plan = plan.with_topography(
            pd.DataFrame({"x": x, "elevation": ground})
        )
        mesh = wx.Mesh2D.from_survey(plan)
        rho = mesh.fill(900)
        rho[mesh.box(depth=(0, 5 + number))] = 250
        left = 30 + 10 * number
        rho[mesh.box(x=(left, left + 45), depth=(3, 14))] = 30
        out.append(
            Line(
                f"L{100 * number}",
                wx.Ground2D(mesh, rho).simulate(
                    plan, random_state=number
                ),
            )
        )
    return out


def draw_compare():
    """Six lines on one page, in two arrangements."""
    window = open_window(1360, 1040)
    window.add(hilly_lines())
    window.make_stack()
    page = window.item
    invert(window, window.invert_all)
    page.columns, page.legend = 2, "one"
    window._show_item(page)
    window.view.refresh()
    settle(900)
    keep(window, "lines_on_one_page")
    close(window)


def draw_display():
    """The same section, then the same lines, drawn in two ways."""
    window = open_window(1000, 590)
    window.add(hilly_lines())
    window.open_item(window.project.items[0])
    line = window.item
    line.views = ["section"]
    invert(window, window.invert_all)
    window.show_whole()
    out = []
    for on in (False, True):
        line.top_only = line.small_ticks = on
        window.view.refresh()
        settle(700)
        out.append(picture(window.view))
    keep(join(out, down=True, gap=0), "display_one_line")

    window.resize(760, 960)
    window.make_stack()
    page = window.item
    page.hidden, page.columns = ["L300", "L400", "L500"], 1
    out = []
    for page.legend in ("each", "one"):
        window._show_item(page)
        window.view.refresh()
        settle(900)
        out.append(picture(window.view))
    keep(join(out), "display_legends")
    close(window)


def draw_volume():
    """One inversion of parallel lines."""
    window = open_window(1360, 860)
    window.example(FLAT)
    fence = window.project.of_kind("fence")[0]
    window.open_item(fence)
    invert(window)
    settle(900)
    keep(window, "block_in_3d")
    invert(window, window.invert_all)
    fence.shown, fence.apart, fence.frame = "fence", "auto", "box"
    window._show_item(fence)
    window.view.refresh()
    settle(900)
    keep(window, "spaced_in_3d")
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
            keep(window.bottom_dock, "messages_during_inversion")

    window.worker.progressed.connect(look)
    wait(window)
    settle(1200)
    keep(window, "line_result")
    keep(numbered(window), "window_parts")
    keep_parts(window)
    window.show_whole()
    settle(700)
    keep(window, "line_figure_alone")
    names = {
        "ert_measured_and_calculated": [
            "measured_resistivity",
            "calculated_resistivity",
        ],
        "ert_what_the_data_see": ["section", "coverage"],
    }
    for name, views in names.items():
        window.item.views = views
        window.view.refresh()
        settle()
        keep(window.view, name)
    close(window)


def draw_ip():
    """The ore line of the tutorial, cleaned, with its three views."""
    folder = SOURCE / "user_guide" / "tutorials" / "ore" / "data"
    places = pd.read_csv(folder / "electrodes.csv")
    path = places[places["line"] == "L7"]
    survey = wx.read_ert(folder / "L7.csv", topography=path)
    work = wx.DataProcessor().fit(survey)
    work.apply("bad_electrodes")
    work.apply("ip_spikes")
    window = open_window(1280, 1000)
    window.add([Line("L7", work.data_, method="IP")])
    invert(window)
    window.item.views = ["section", "ip", "ore"]
    window.item.top_only = True
    window._show_item(window.item)
    window.bottom_dock.hide()
    settle(300)
    window.view.refresh()
    window._panel.verticalScrollBar().setValue(10000)
    settle(700)
    keep(window, "ip_line")
    close(window)


def draw_madf():
    """A leak and a fracture under a hill, then other colors."""
    plan = wx.make_survey(
        "wenner", n_electrodes=48, dipoles=range(1, 13)
    )
    x = plan.electrodes["x"]
    ground = 120 + 9 * np.exp(-(((x - 110) / 60) ** 2)) - x / 40
    plan = plan.with_topography(
        pd.DataFrame({"x": x, "elevation": ground})
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(400)
    rho[mesh.box(depth=(0, 5))] = 120
    rho[mesh.box(x=(75, 100), depth=(4, 14))] = 12
    rho[mesh.box(x=(165, 175), depth=(5, 40))] = 40
    survey = wx.Ground2D(mesh, rho).simulate(plan, random_state=2)
    window = open_window(1360, 1180)
    line = Line("Leak on a hill", survey)
    line.top_only, line.madf_target = True, "low"
    window.add([line])
    invert(window)
    line = window.item
    line.views = ["section", "madf"]
    window._show_item(line)
    window.view.refresh()
    window.bottom.setCurrentWidget(window.meaning)
    window._panel.verticalScrollBar().setValue(620)
    settle(900)
    keep(window, "madf_window")
    line.views = ["madf"]
    window.resize(1000, 520)
    window.show_whole()
    looks = ({}, {"madf_colors": "jet", "madf_points": False})
    out = []
    for look in (*looks, {"madf_colors": "", "madf_smooth": 0.0}):
        for name, value in look.items():
            setattr(line, name, value)
        window.view.refresh()
        settle(700)
        out.append(picture(window.view))
    keep(join(out, down=True, gap=0), "madf_looks")
    close(window)


def numbered(window):
    def inside(widget, x, y):
        place = widget.mapTo(window, QPoint(0, 0))
        return (
            place.x() + x * widget.width(),
            place.y() + y * widget.height(),
        )

    tools = window.findChild(QToolBar, "Tools")
    edge = window.findChild(QToolBar, "Edge of the settings")
    tabs = window.bottom.tabBar()

    def tab(i):
        place = tabs.mapTo(window, tabs.tabRect(i).topRight())
        return place.x() - 2, place.y() + 2

    return number_parts(
        window,
        [
            inside(window.menuBar(), 0.5, 0.5),
            inside(tools, 0.75, 0.5),
            inside(window.tree_dock, 0.5, 0.5),
            inside(window.area, 0.5, 0.42),
            inside(window.panel_dock, 0.93, 0.13),
            tab(0),
            tab(1),
            inside(edge, 0.5, 0.12),
            inside(tools, 0.992, 0.25),
        ],
    )


def keep_parts(window):
    whole = picture(window)
    ratio = whole.width / window.width()

    def cut(x0, y0, x1, y1):
        return whole.crop([int(v * ratio) for v in (x0, y0, x1, y1)])

    high = window.centralWidget().mapTo(window, QPoint(0, 0)).y()
    keep(cut(0, 0, window.width(), high - 4), "menus_and_toolbar")
    file, *_ = (
        a.menu()
        for a in window.menuBar().actions()
        if a.text() == "&File"
    )
    file.ensurePolished()
    file.adjustSize()
    keep(file, "file_menu")
    keep(window.panel_dock, "settings_of_a_line")
    keep(menus(window), "all_the_menus")
    window.bottom.setCurrentIndex(0)
    for row in (3, 4):
        window.item.use[row] = False
    window._fill_tables()
    settle()
    keep(window.bottom_dock, "measurements_table")
    window.item.use[:] = True
    window._fill_tables()
    window.bottom.setCurrentWidget(window.progress)
    keep(
        cut(0, window.height() - 27, window.width(), window.height()),
        "status_bar",
    )


def menus(window):
    """All the menus but File, side by side."""
    out = []
    for action in window.menuBar().actions()[1:]:
        menu = action.menu()
        menu.ensurePolished()
        menu.adjustSize()
        out.append(picture(menu))
    return join([join(out[:4]), join(out[4:])], down=True, gap=36)


def compare(window, make, changes, views, name):
    """Invert the same line with several settings, one figure each.

    ``changes`` gives a title and the settings that it changes.
    """
    out = []
    for title, values in changes.items():
        item = make()[0]
        item.name = title
        for key, value in values.items():
            if key == "ground":
                item.change(ground=value)
            else:
                setattr(item, key, value)
        window.add([item])
        item.views = list(views)
        invert(window)
        window.show_whole()
        settle(700)
        out.append(picture(window.view))
        window.show_whole()
    keep(join(out, down=True, gap=0), name)


def draw_choices():
    """What the settings change, on the examples of SBC."""
    line = reading.EXAMPLES[LINE]
    slope = reading.EXAMPLES[RECORDINGS]
    window = open_window(1200, 520)
    compare(
        window,
        line,
        {"Smooth": {}, "Sharp": {"style": "blocky"}},
        ["section"],
        "line_smooth_and_sharp",
    )
    compare(
        window,
        line,
        {
            "Flatness 0.25": {"flatness": 0.25},
            "Flatness 1": {},
            "Flatness 4": {"flatness": 4.0},
        },
        ["section"],
        "line_flatness",
    )
    flat = pd.DataFrame({"x": [0.0, 460.0], "elevation": 100.0})
    compare(
        window,
        slope,
        {"With the hill": {}, "Hill forgotten": {"ground": flat}},
        ["section"],
        "topography_forgotten",
    )
    compare(
        window,
        slope,
        {
            "Coupling removed": {},
            "Coupling kept": {"remove_coupling": False},
        },
        ["phase"],
        "ssip_with_and_without_coupling",
    )
    close(window)


#: The rock under the clay of the example, as a borehole finds it.
ROCK = wx.KnownZone(700, x=(100, 115), depth=(15, 25))


def draw_blocks():
    """The finer settings of a line, the look, and the errors."""
    window = open_window(1200, 520)
    window.example(LINE)
    item = window.item
    asked = window.edit_settings()
    settle(500)
    keep(asked, "settings_blocks")
    asked.add_zone(ROCK)
    asked.borders.add((1, 90, 4))
    asked.borders.add((1, 125, 4))
    asked.show_blocks()
    asked.tabs.setCurrentIndex(2)
    settle(500)
    keep(asked, "settings_known")
    rock = asked.ask_rock()
    rock.places.setRowCount(0)
    rock.places.add((60, 13, ""))
    rock.places.add((105, 15, 700))
    settle(500)
    keep(rock, "rock_in_boreholes")
    rock.reject()
    asked.reject()

    # A bad contact, to have something to find.
    good = item.survey.to_frame()["resistivity"]
    for row, factor in ((40, 1.9), (41, 0.5), (112, 1.7)):
        window._write_line(row, "resistivity", factor * good[row])
    window._data_changed()
    item.views = ["section"]
    invert(window)
    window.show_errors()
    settle(500)
    keep(window.beside, "errors_window")
    window.beside.close()
    window.show_rms()
    settle(500)
    keep(window.beside, "rms_window")
    window.beside.close()
    for _ in range(3):
        window.undo()
    invert(window)

    window.show_whole()
    out = []
    usual = {"fill": "contours", "dots": False, "whole": False}
    usual["veil"] = False
    for changes in (
        {},
        {"fill": "blocks", "dots": True},
        {"whole": True, "veil": True},
    ):
        for name, value in (usual | changes).items():
            setattr(item, name, value)
        window.view.refresh()
        settle(700)
        out.append(picture(window.view))
    keep(join(out, down=True, gap=0), "line_looks")
    for name, value in usual.items():
        setattr(item, name, value)
    out = []
    for step in (1, 3, None):
        item.step = step
        window.view.refresh()
        settle(500)
        out.append(picture(window.view))
    keep(join(out, down=True, gap=0), "line_iterations")
    window.show_whole()

    line = reading.EXAMPLES[LINE]
    settings = wx.SectionSettings
    compare(
        window,
        line,
        {
            "Fast": {"speed": "fast", "fill": "blocks"},
            "Usual": {"fill": "blocks"},
            "Fine": {"speed": "fine", "fill": "blocks"},
        },
        ["section"],
        "line_speeds",
    )
    compare(
        window,
        line,
        {
            "Without the borehole": {},
            "With the borehole": {"settings": settings(zones=[ROCK])},
        },
        ["section"],
        "line_known_zone",
    )
    close(window)


def village():
    """Write the files of the study, from a simulated ground.

    Under a thin weathered layer, a pocket of clay is at 60 m, and a
    fracture with water at 150 m, below a deeper weathering.
    """
    x = np.arange(0, 236, 5.0)
    hill = pd.DataFrame(
        {
            "x": x,
            "elevation": (
                312 + 5 * np.exp(-(((x - 110) / 45) ** 2)) - 0.012 * x
            ).round(1),
        }
    )

    def measure(survey, cells, seed):
        mesh = wx.Mesh2D.from_survey(survey, cells=cells, depth=60)
        rho, charge = mesh.fill(1500), mesh.fill(5)
        for place, depth, value, part in (
            ((-np.inf, np.inf), (0, 2), 300, 5),
            ((-np.inf, np.inf), (2, 8), 120, 8),
            ((145, 170), (2, 20), 120, 8),
            ((60, 85), (2, 20), 25, 60),
            ((150, 165), (20, 60), 150, 6),
        ):
            zone = mesh.box(x=place, depth=depth)
            rho[zone], charge[zone] = value, part
        ground = wx.Ground2D(mesh, rho, chargeability=charge)
        return ground.simulate(survey, noise=0.02, random_state=seed)

    def four(a, b, m, n):
        table = pd.DataFrame({"a": a, "b": b, "m": m, "n": n})
        return ElectricalSurvey(table, hill)

    DATA.mkdir(exist_ok=True)
    hill.to_csv(DATA / "village_topography.csv", index=False)

    x = np.arange(50, 186, 10.0)
    found = measure(four(x - 50, x + 50, x - 5, x + 5), 2, 1)
    pd.DataFrame(
        {
            "station": x,
            "resistivity": found.data["resistivity"].round(0),
        }
    ).to_csv(DATA / "village_profile.csv", index=False)

    plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
    found = measure(plan.with_topography(hill), 4, 2).to_frame()
    found["resistance"] = found["resistance"].map("{:.5g}".format)
    found["chargeability"] = found["chargeability"].round(2)
    names = ["a", "b", "m", "n", "resistance", "chargeability"]
    found[names].to_csv(DATA / "village_line.csv", index=False)

    half = np.array([1.5, 2, 3, 4, 5, 7, 10, 14, 20, 28, 40, 55, 70])
    mn = np.where(half <= 10, 0.5, 5)
    survey = four(160 - half, 160 + half, 160 - mn, 160 + mn)
    found = measure(survey, 2, 3)
    pd.DataFrame(
        {
            "ab2": half,
            "mn2": mn,
            "resistivity": found.data["resistivity"].round(1),
        }
    ).to_csv(DATA / "village_sounding.csv", index=False)


def draw_study():
    """A study of one site, from its files to the drilling place."""
    village()
    window = open_window(1360, 860)
    window.open_paths([str(DATA / "village_profile.csv")])
    invert(window)
    first = picture(window.view)
    window.item.constraints = "70 clay"
    window._show_item(window.item)
    invert(window)
    keep(join([first, picture(window.view)]), "study_profile")

    window.open_paths([str(DATA / "village_line.csv")])
    points = reading.read_ground(DATA / "village_topography.csv")
    window._move_line(ground=points)
    window.item.views = ["section", "ip"]
    invert(window)
    window.bottom_dock.hide()
    settle(700)
    keep(window, "study_line")
    window.item.style = "blocky"
    window.item.views = ["section"]
    window.resize(1200, 520)
    invert(window)
    window.show_whole()
    settle(700)
    keep(window.view, "study_sharp")
    window.show_whole()

    window.open_paths([str(DATA / "village_sounding.csv")])
    invert(window)
    window.resize(1200, 640)
    window.bottom_dock.hide()
    settle(700)
    keep(window.view, "study_sounding")
    close(window)


def noisy():
    """Write a line with an electrode and readings that are wrong.

    The electrode at 120 m has a bad contact. 14 other readings of
    the resistance are wrong, three of them negative, and 8 of the
    chargeability.
    """
    plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan, cells=4, depth=60)
    rho, charge = mesh.fill(900), mesh.fill(5)
    for place, depth, value, part in (
        ((-np.inf, np.inf), (0, 2), 300, 5),
        ((-np.inf, np.inf), (2, 8), 130, 8),
        ((165, 190), (2, 18), 25, 50),
        ((80, 95), (8, 60), 120, 6),
    ):
        zone = mesh.box(x=place, depth=depth)
        rho[zone], charge[zone] = value, part
    ground = wx.Ground2D(mesh, rho, chargeability=charge)
    table = ground.simulate(
        plan, noise=0.02, random_state=4
    ).to_frame()

    random = np.random.default_rng(8)
    poles = ["a", "b", "m", "n"]
    bad = (table[poles] == 120).any(axis=1).to_numpy()
    factor = np.ones(len(table))
    factor[bad] *= np.exp(0.5 * random.normal(size=bad.sum()))
    good = np.flatnonzero(~bad)
    wrong = random.choice(good, 14, replace=False)
    signs = random.choice([-1, 1], 14)
    factor[wrong] *= np.exp(signs * random.uniform(0.7, 1.3, 14))
    factor[wrong[:3]] *= -1
    shift = np.zeros(len(table))
    shift[bad] = random.normal(0, 25, bad.sum())
    wrong = random.choice(good, 8, replace=False)
    signs = random.choice([-1, 1], 8)
    shift[wrong] = signs * random.uniform(40, 90, 8)

    table["resistance"] *= factor
    table["resistance"] = table["resistance"].map("{:.5g}".format)
    table["chargeability"] = (table["chargeability"] + shift).round(2)
    names = [*poles, "resistance", "chargeability"]
    table[names].to_csv(DATA / "noisy_line.csv", index=False)


def draw_noisy():
    """A line with bad measurements, from the file to the result."""
    noisy()
    path = str(DATA / "noisy_line.csv")
    window = open_window(1360, 900)
    window.open_paths([path])
    window.item.views = ["measured_resistivity", "measured_ip"]
    window._show_item(window.item)
    window.bottom_dock.hide()
    settle(700)
    keep(window, "noisy_measured")

    window.item.name = "Before the corrections"
    window.item.robust = False
    window.item.views = ["section", "ip"]
    invert(window)
    window.show_whole()
    settle(700)
    before = picture(window.view)
    window.show_whole()

    window.open_paths([path])
    window.process("statistics")
    page = window.processing
    page.resize(1180, 640)
    settle(500)
    keep(page, "noisy_quality")
    page.figures.choose("electrode_plot")
    settle(500)
    keep(page.stat_view, "noisy_electrodes")
    page.open_tab("processing")
    page.resize(1180, 820)
    for name in (
        "negative",
        "bad_electrodes",
        "line_spikes",
        "ip_spikes",
    ):
        page.steps.choose(name)
        page.apply()
    page.look.setChecked(False)
    settle(500)
    keep(page, "noisy_steps")
    page.accept()

    window.item.views = ["section", "ip"]
    invert(window)
    window.show_errors()
    settle(500)
    keep(window.beside, "noisy_errors")
    window.beside._ask()
    window.item.name = "After the corrections"
    invert(window)
    window.show_whole()
    settle(700)
    after = picture(window.view)
    keep(join([before, after], down=True), "noisy_before_after")
    window.show_whole()
    close(window)


def draw_sip():
    """The ground of the user guide: slow on the left, then fast."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    left = mesh.box(x=(25, 45), depth=(3, 12))
    right = mesh.box(x=(70, 90), depth=(3, 12))
    m, time = mesh.fill(0.02), mesh.fill(0.1)
    m[left | right] = 0.25
    time[left], time[right] = 1, 0.03
    ground = wx.SpectralGround2D(mesh, 100, m, time)
    frequencies = [0.05, 0.15, 0.5, 1.5, 5, 15, 50, 100]
    survey = ground.simulate(plan, frequencies, random_state=0)

    window = open_window(1360, 900)
    window.add([Line("Simulated SIP line", survey)])
    window.item.views = ["phase", "relaxation_time"]
    invert(window)
    window.bottom_dock.hide()
    settle(700)
    keep(window, "sip_line")
    keep(spectra(window, [(35, 7), (80, 7)]), "sip_two_spectra")
    close(window)


def spectra(window, places):
    out = []
    for x, depth in places:
        window.show_spectrum(x, depth)
        settle()
        out.append(picture(window.beside))
        window.beside.close()
    return join(out)


def draw_recordings():
    window = open_window(1360, 960)
    window.example(RECORDINGS)
    invert(window)
    window.bottom_dock.hide()
    settle(700)
    keep(window, "ssip_line_on_a_hill")
    dialog = TopographyDialog(window.item, "", window)
    dialog.show()
    settle()
    keep(dialog, "topography_window")
    dialog.close()
    # The middle of the polarized zone, under the top of the hill.
    keep(spectra(window, [(235, 25)]), "ssip_spectrum_of_a_block")
    window.show_signal(60, 380)
    settle()
    keep(window.beside, "ssip_signal_of_a_measurement")
    window.beside.close()
    window.show_help("spectral")
    settle()
    keep(window.help, "help_window")
    window.help.close()
    close(window)


def draw_files():
    """All the examples in a project, then a table without names."""
    window = open_window()
    for name in reading.EXAMPLES:
        window.example(name)
        if name == SOUNDINGS:
            window.make_section()
    settle()
    panel = picture(window.tree_dock)
    keep(panel.crop((0, 0, panel.width, 480)), "project_panel")
    window._tree_menu(QPoint(5, 5))
    keep(window.findChildren(QMenu)[-1], "project_menu")
    close(window)

    table = pd.DataFrame(
        {
            "Col 1": [1, 2, 3, 5, 8, 13],
            "Col 2": [0.4, 0.4, 0.4, 1, 1, 1],
            "Col 3": [182, 164, 141, 96, 63, 47],
        }
    )
    path = Path("village_north.csv")
    reason = (
        f"SBC did not recognize {path.name}. Tell it what the "
        "columns are."
    )
    dialog = ImportDialog(path, table, reason)
    for name, column in zip(
        ("ab2", "mn2", "resistivity"), table, strict=True
    ):
        choice = dialog._choices[name]
        choice.setCurrentIndex(choice.findData(column))
    dialog.resize(560, 470)
    dialog.show()
    settle()
    keep(dialog, "columns_window")
    dialog.close()

    table = pd.DataFrame(
        {
            "AB/2": [1.5, 3, 10, 20, 40],
            "MN": [1, 1, 1, 10, 10],
            "Ro_a": [357, 242, 143, 190, 295],
        }
    )
    reason = "Column 'MN' can be the full spacing or half of it."
    dialog = ImportDialog(Path("village.txt"), table, reason)
    dialog.resize(560, 470)
    dialog.show()
    settle()
    keep(dialog, "table_of_ipi2win")
    dialog.close()


def draw_processing():
    """One step before it is applied, then the statistics."""
    window = open_window()
    window.example(LINE)
    window.process()
    page = window.processing
    page.resize(1180, 760)
    page.steps.choose("limits")
    page.form.fill({"low": 100})
    page.apply()
    page.pick(np.array([], dtype=int))
    page.steps.choose("geometry")
    page.form.fill({"most": 3000})
    page.preview()
    settle(500)
    keep(page, "processing_step")
    page.apply()
    page.open_tab("statistics")
    settle(500)
    keep(page, "processing_statistics")
    page.accept()
    close(window)


DRAWINGS = {
    "processing": draw_processing,
    "start": draw_start,
    "soundings": draw_soundings,
    "looks": draw_looks,
    "interpretation": draw_interpretation,
    "map": draw_map,
    "fence": draw_fence,
    "volume": draw_volume,
    "compare": draw_compare,
    "display": draw_display,
    "profile": draw_profile,
    "line": draw_line,
    "ip": draw_ip,
    "madf": draw_madf,
    "blocks": draw_blocks,
    "choices": draw_choices,
    "study": draw_study,
    "noisy": draw_noisy,
    "sip": draw_sip,
    "recordings": draw_recordings,
    "files": draw_files,
    "license": draw_license,
    "updates": draw_updates,
}

if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    make_app()
    for name in sys.argv[1:] or DRAWINGS:
        DRAWINGS[name]()
