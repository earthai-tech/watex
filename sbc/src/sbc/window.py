"""The main window: menus, project tree, windows and tables."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMdiArea,
    QMdiSubWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableView,
    QTabWidget,
    QTextBrowser,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

import watex as wx
from watex import set_options
from watex.exceptions import WatexError
from watex.io._table import read_table

from . import __version__, calculations, reading
from .canvas import FigureView
from .contents import (
    LAYER_TITLES,
    LINE_FORMATS,
    MAP_FORMATS,
    export_map,
    export_points,
    layer_table,
    measurements,
    method_table,
    reading_notes,
    result_table,
)
from .dialogs import FigureWindow, HelpWindow, tell_problem
from .help import PAGES
from .icons import icon
from .interpretation import (
    body_notes,
    describe,
    read_item,
    sheets,
)
from .inversion import ErrorsWindow, SettingsWindow
from .license import Keeper
from .licensing import LicenseWindow
from .panels import (
    FencePanel,
    HelpButton,
    ImportDialog,
    LinePanel,
    MapPanel,
    ProfilePanel,
    SectionPanel,
    SoundingPanel,
)
from .processing import ProcessingWindow
from .progress import ProgressPage
from .project import (
    SUFFIX,
    CrossSection,
    Fence,
    FieldMap,
    Item,
    Line,
    Processed,
    Profile,
    Project,
    ProjectError,
    Sounding,
)
from .safety import LOG, Backup, catch_errors, home, start_log
from .tables import DataTable
from .topography import TopographyDialog, ask_sheet
from .updates import Release, Updater
from .updating import UpdateBar, UpdateWindow
from .views import (
    FenceView,
    LineView,
    MapView,
    ProfileView,
    SectionView,
    SoundingView,
    in_words,
)
from .worker import StoppedError, Worker

_GROUPS = {
    "sounding": "Soundings",
    "section": "Sections between soundings",
    "profile": "Profiles",
    "line": "ERT, IP, SIP and SSIP lines",
    "fence": "Several lines together",
    "map": "Maps",
}
_ICONS = {
    "sounding": "sounding",
    "section": "section",
    "profile": "profile",
    "line": "line",
    "fence": "fence",
    "map": "map",
}
# Settings that change the figure, and not the calculation.
_DRAWN = (
    "array",
    "views",
    "stations",
    "members",
    "frequency",
    "quantity",
    "west",
    "shown",
    *("smooth", "line_color", "line_style"),
    *("show_ground", "show_all", "min_drop"),
    "hidden",
    "depths",
    "height",
    "cut",
    *("fill", "dots", "whole", "veil", "step"),
    *("top_only", "small_ticks", "drilled", "order"),
    *("own_colors", "same_scale", "columns", "legend"),
    *("polarized_over", "conductive_under", "dip"),
    *("least_resistivity", "most_resistivity", "density"),
    *("least_ip", "most_ip"),
    *("madf_target", "madf_share", "madf_over", "madf_smooth"),
    *("madf_points", "madf_contours", "madf_colors"),
)
#: Space between the line of distances and a section, in points.
# Options of watex in the menu View: title, choices and usual value.
_LOOKS = {
    "curve_grid": (
        "&Grid of the soundings",
        {
            "Dotted": "dotted",
            "Brown paper": "paper",
            "Gray": "gray",
            "Light": "light",
            "None": "none",
        },
        "dotted",
    ),
    "curve_shape": (
        "S&hape of the soundings",
        {
            "Taller resistivity": "tall",
            "Equal decades": "equal",
            "Logarithmic paper": "paper",
            "Whole window": "fill",
        },
        "tall",
    ),
    "profile_scale": (
        "&Resistivity of the profiles",
        {"Linear": "linear", "Logarithmic": "log"},
        "linear",
    ),
    "axis_color": (
        "&Axes of soundings and profiles",
        {
            "Black": "#222222",
            "Navy": "navy",
            "Green": "darkgreen",
            "Red": "darkred",
            "Gray": "dimgray",
        },
        "#222222",
    ),
    "ruler_gap": (
        "&Space under the distances",
        {"None": 0.0, "Small": 5.0, "Medium": 10.0, "Large": 20.0},
        5.0,
    ),
}
_LAYOUT = 3
_FOUND = Qt.ItemDataRole.UserRole


def _quality(result: Any) -> str:
    """Return how well a section explains the data."""
    out = f"RMS {result.misfit_:.2f}%"
    if hasattr(result, "phase_misfit_"):
        out += f", phase {result.phase_misfit_:.2g} mrad"
    return out


@contextlib.contextmanager
def _patience() -> Iterator[None]:
    """Show the waiting cursor. A long line takes some seconds."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


class MainWindow(QMainWindow):
    """SBC.

    Parameters
    ----------
    remember : bool, default=True
        Keep the places of the panels and the last folder.
    """

    def __init__(self, *, remember: bool = True) -> None:
        super().__init__()
        self.project = Project()
        self.worker: Worker | None = None
        self.help: HelpWindow | None = None
        self.keeper: Keeper | None = None
        self.updates: UpdateWindow | None = None
        self.backup: Backup | None = None
        self.folds: list[QAction] = []
        self._folded: list[QDockWidget] = []
        self.settings = QSettings("earthai-tech", "SBC")
        self.remember = remember
        self.setWindowIcon(icon("app"))
        self.resize(1360, 860)
        self.setAcceptDrops(True)
        self.setDockNestingEnabled(True)
        # The settings are long, so they take the whole height.
        self.setCorner(
            Qt.Corner.BottomRightCorner,
            Qt.DockWidgetArea.RightDockWidgetArea,
        )

        self.area = QMdiArea()
        self.area.setViewMode(QMdiArea.ViewMode.TabbedView)
        self.area.setTabsClosable(True)
        self.area.setTabsMovable(True)
        self.area.setDocumentMode(True)
        self.area.subWindowActivated.connect(self._activated)
        self.update_bar = UpdateBar()
        self.update_bar.opened.connect(self.show_updates)
        middle = QWidget()
        box = QVBoxLayout(middle)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addWidget(self.update_bar)
        box.addWidget(self.area, 1)
        self.setCentralWidget(middle)

        self._make_tree()
        self._make_right()
        self._make_bottom()
        self._make_actions()
        self._make_menus()
        self._make_status()
        self._make_edges()
        self._panel = None
        self._refresh_tree()
        self._show_item(None)
        self.say(
            "Open your field data with File > Open data, or try "
            "File > Examples."
        )

    # Building the window

    def _dock(self, title: str, widget: QWidget, area) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    def _make_tree(self) -> None:
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.tree.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.itemClicked.connect(self._tree_clicked)
        self.tree.itemActivated.connect(self._tree_clicked)
        self.tree_dock = self._dock(
            "Project", self.tree, Qt.DockWidgetArea.LeftDockWidgetArea
        )

    def _make_right(self) -> None:
        self.model_table = DataTable(
            LAYER_TITLES,
            ("resistivity", "thickness", "depth"),
            self._write_model,
            self,
        )
        self.model_table.refused.connect(self.complain)
        self.model_view = self._table_view(self.model_table)
        self.model_page = QWidget()
        box = QVBoxLayout(self.model_page)
        box.setContentsMargins(4, 4, 4, 4)
        head = QHBoxLayout()
        head.addWidget(QLabel("Layers (ohm.m, m). Click to change"))
        head.addStretch()
        head.addWidget(HelpButton("layers"))
        box.addLayout(head)
        box.addWidget(self.model_view)
        self.right = QSplitter(Qt.Orientation.Vertical)
        self.right.setChildrenCollapsible(False)
        holder = QWidget()
        self.panel_box = QVBoxLayout(holder)
        self.panel_box.setContentsMargins(0, 0, 0, 0)
        self.right.addWidget(holder)
        self.right.addWidget(self.model_page)
        self.right.setSizes([420, 260])
        self.panel_dock = self._dock(
            "Settings",
            self.right,
            Qt.DockWidgetArea.RightDockWidgetArea,
        )

    def _make_bottom(self) -> None:
        self.data_table = DataTable(parent=self)
        self.data_table.refused.connect(self.complain)
        self.data_view = self._table_view(self.data_table)
        self.add_row = QPushButton("Add a row")
        self.add_row.clicked.connect(self._add_row)
        self.remove_rows = QPushButton("Delete the selected rows")
        self.remove_rows.clicked.connect(self._remove_rows)
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(4, 4, 4, 4)
        box.addWidget(self.data_view)
        buttons = QHBoxLayout()
        self.reject_rows = QPushButton("Do not use the selected rows")
        self.reject_rows.clicked.connect(lambda: self._use_rows(False))
        self.use_rows = QPushButton("Use them")
        self.use_rows.clicked.connect(lambda: self._use_rows(True))
        buttons.addWidget(self.reject_rows)
        buttons.addWidget(self.use_rows)
        buttons.addWidget(self.add_row)
        buttons.addWidget(self.remove_rows)
        buttons.addStretch()
        box.addLayout(buttons)
        self.progress = ProgressPage()
        self.progress.asked_stop.connect(self.stop)
        self.progress.ticked.connect(self._tick)
        self.progress.lasted.connect(
            lambda: self.bottom.setCurrentWidget(self.progress)
        )
        self.messages = self.progress.log
        self.bottom = QTabWidget()
        self.bottom.addTab(page, "Measurements")
        self.meaning = QTextBrowser()
        self._meant = ""
        self.bottom.addTab(self.meaning, "Interpretation")
        self.bottom.addTab(self.progress, "Messages")
        self.bottom_dock = self._dock(
            "Data and messages",
            self.bottom,
            Qt.DockWidgetArea.BottomDockWidgetArea,
        )

    def _table_view(self, model: DataTable) -> QTableView:
        view = QTableView()
        view.setModel(model)
        view.verticalHeader().setDefaultSectionSize(22)
        view.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        view.setEditTriggers(
            QAbstractItemView.EditTrigger.AllEditTriggers
        )
        return view

    def _action(
        self,
        text: str,
        run: Callable[[], Any],
        *,
        key: Any = None,
        picture: str | None = None,
        tip: str = "",
    ) -> QAction:
        action = QAction(text, self)
        # Qt gives the state of the action, that nobody needs here.
        action.triggered.connect(lambda *_: run())
        if key is not None:
            action.setShortcut(QKeySequence(key))
        if picture:
            action.setIcon(icon(picture))
        if tip:
            action.setToolTip(tip)
        return action

    def _make_actions(self) -> None:
        make, key = self._action, QKeySequence.StandardKey
        self.do_new = make(
            "&New project", self.new_project, key=key.New
        )
        self.do_sounding = make(
            "New sounding",
            self.new_sounding,
            picture="new",
            tip="Write a sounding by hand",
        )
        self.do_open_data = make(
            "&Open data...",
            self.open_data,
            key=key.Open,
            picture="open",
            tip="Open field data: soundings, profiles, ERT, IP, SIP "
            "and SSIP",
        )
        self.do_open = make("Open &project...", self.open_project)
        self.do_save = make(
            "&Save project", self.save, key=key.Save, picture="save"
        )
        self.do_save_as = make(
            "Save project &as...", self.save_as, key="Ctrl+Shift+S"
        )
        self.do_figure = make("Save the &figure...", self.save_figure)
        self.do_export = make("&Export results...", self.export)
        self.do_quit = make("&Quit", self.close, key="Ctrl+Q")
        self.do_undo = make(
            "&Undo",
            self.undo,
            key=key.Undo,
            picture="undo",
            tip="Take back the last change of the data or layers",
        )
        self.do_redo = make(
            "Re&do the change of the data", self.redo, key="Ctrl+Y"
        )
        self.do_process = make(
            "&Process the data...",
            self.process,
            key="F7",
            picture="process",
            tip="Correct the data before the inversion, step by step",
        )
        self.do_statistics = make(
            "&Statistics and quality...",
            lambda: self.process("statistics"),
            key="F8",
            picture="statistics",
            tip="Measure the quality of the data",
        )
        self.do_rename = make("&Rename...", self.rename, key="F2")
        self.do_remove = make("Re&move from the project", self.remove)
        self.do_invert = make(
            "&Invert",
            self.invert,
            key="F5",
            picture="run",
            tip="Find the ground that explains the data",
        )
        self.do_invert_all = make(
            "Invert &all", self.invert_all, key="F6"
        )
        self.do_stop = make(
            "&Stop",
            self.stop,
            picture="stop",
            tip="Stop the calculation at its next step",
        )
        self.do_start = make(
            "Layers to edit by hand", self.start_by_hand
        )
        self.do_split = make(
            "S&plit a layer",
            self.split_layer,
            picture="split",
            tip="Cut the selected layer in two",
        )
        self.do_join = make(
            "&Delete a layer",
            self.join_layer,
            picture="join",
            tip="Delete the selected layer",
        )
        self.do_equivalent = make(
            "&Equivalent models",
            self.find_equivalents,
            picture="equivalent",
            tip="Other layers that explain the data almost as well",
        )
        self.do_section = make(
            "&Section between soundings",
            self.make_section,
            picture="section",
            tip="See several soundings side by side",
        )
        self.do_fence = make(
            "Lines in &3D",
            lambda: self.make_fence(),
            picture="fence",
            tip="See several ERT or IP lines at their places, and "
            "turn them with the mouse",
        )
        self.do_stack = make(
            "&Compare the lines on one page",
            self.make_stack,
            picture="stack",
            tip="Compare several ERT or IP lines, with the same "
            "colors and the same distances",
        )
        self.do_ground = make(
            "&Topography...",
            self.edit_ground,
            picture="ground",
            tip="Read or write the elevations of the line",
        )
        self.do_settings = make(
            "&Blocks, known zones and limits...",
            self.edit_settings,
            key="F9",
            tip="See the blocks, and write what you know",
        )
        self.do_errors = make(
            "&Errors of the measurements...",
            self.show_errors,
            tip="Find the measurements that are far from the section",
        )
        self.do_rms = make(
            "&RMS after each iteration",
            self.show_rms,
            tip="See if the calculation had finished",
        )
        self.do_help = make(
            "&Help",
            self.show_help,
            key="F1",
            picture="help",
            tip="Explain what is open: the data, the settings and "
            "the methods",
        )
        self.do_whole = make(
            "Figure alone",
            self.show_whole,
            key="F11",
            picture="whole",
            tip="Fold all the panels, or bring them back (F11)",
        )
        self.do_log = make("&Logarithmic AB/2", self._log)
        self.do_log.setCheckable(True)
        self.do_log.setChecked(True)
        self.do_next = make(
            "&Next item", lambda: self._go(1), key="Ctrl+Down"
        )
        self.do_previous = make(
            "&Previous item", lambda: self._go(-1), key="Ctrl+Up"
        )

    def _make_menus(self) -> None:
        bar = self.menuBar()
        logo = QToolButton(bar)
        logo.setObjectName("logo")
        logo.setIcon(icon("app"))
        logo.setIconSize(QSize(20, 20))
        logo.setToolTip(PAGES["about"])
        logo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        logo.clicked.connect(lambda: self.show_help("about"))
        bar.setCornerWidget(logo, Qt.Corner.TopLeftCorner)
        file = bar.addMenu("&File")
        file.addActions(
            [
                self.do_new,
                self.do_open,
                self.do_save,
                self.do_save_as,
            ]
        )
        file.addSeparator()
        file.addAction(self.do_open_data)
        as_kind = file.addMenu("Open data &as")
        for kind, text in (
            ("sounding", "Sounding..."),
            ("profile", "Profile..."),
            ("line", "ERT, IP or SIP line..."),
            ("map", "Map of parallel lines..."),
            ("boreholes", "Table of boreholes..."),
        ):
            as_kind.addAction(
                self._action(text, lambda k=kind: self.open_data(k))
            )
        as_kind.addAction(
            self._action("SSIP recordings (.SRS)...", self.open_srs)
        )
        file.addAction(self.do_sounding)
        self.examples = file.addMenu("E&xamples")
        for name in reading.EXAMPLES:
            self.examples.addAction(
                self._action(name, lambda n=name: self.example(n))
            )
        file.addSeparator()
        file.addActions([self.do_figure, self.do_export])
        file.addSeparator()
        file.addAction(self.do_quit)

        edit = bar.addMenu("&Edit")
        edit.addActions(
            [
                self.do_undo,
                self.do_redo,
                self.do_rename,
                self.do_remove,
            ]
        )

        view = self.view_menu = bar.addMenu("&View")
        view.addAction(self.do_log)
        self._make_looks(view)

        data = bar.addMenu("&Data")
        data.addActions([self.do_process, self.do_statistics])

        run = bar.addMenu("&Calculate")
        run.addActions(
            [self.do_invert, self.do_invert_all, self.do_stop]
        )

        model = bar.addMenu("&Model")
        model.addActions(
            [
                self.do_start,
                self.do_split,
                self.do_join,
                self.do_equivalent,
            ]
        )

        line = bar.addMenu("&Line")
        line.addActions([self.do_ground, self.do_settings])
        line.addSeparator()
        line.addActions([self.do_errors, self.do_rms])

        section = bar.addMenu("&Section")
        section.addActions(
            [self.do_section, self.do_stack, self.do_fence]
        )

        window = bar.addMenu("&Window")
        modes = QActionGroup(self)
        for text, mode in (
            ("&Tabs", QMdiArea.ViewMode.TabbedView),
            ("&Separate windows", QMdiArea.ViewMode.SubWindowView),
        ):
            action = self._action(text, lambda m=mode: self._mode(m))
            action.setCheckable(True)
            action.setChecked(mode == self.area.viewMode())
            modes.addAction(action)
            window.addAction(action)
        window.addAction(
            self._action("T&ile", lambda: self._arrange("tile"))
        )
        window.addAction(
            self._action("&Cascade", lambda: self._arrange("cascade"))
        )
        window.addSeparator()
        window.addActions([self.do_previous, self.do_next])

        help_menu = bar.addMenu("&Help")
        self.do_update = self._action(
            "Check for &updates...", self.look_for_updates
        )
        self.do_update.setVisible(False)
        help_menu.addAction(self.do_help)
        help_menu.addSeparator()
        for name, title in PAGES.items():
            if name == "news":
                help_menu.addSeparator()
                help_menu.addAction(self.do_update)
            help_menu.addAction(
                self._action(title, lambda n=name: self.show_help(n))
            )

        self.do_license = self._action("&License...", self.ask_license)
        self.do_license.setVisible(False)
        help_menu.addAction(self.do_license)

        # In a narrow window, the bar on the left hides its last
        # buttons behind an arrow. The one on the right never does.
        tools, end = QToolBar(), QToolBar()
        for part in (tools, end):
            part.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonTextUnderIcon
            )
        whole = QWidget()
        inside = QHBoxLayout(whole)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.addWidget(tools, 1)
        inside.addWidget(end)
        outer = self.addToolBar("Tools")
        outer.setObjectName("Tools")
        outer.addWidget(whole)
        for entry in (
            (self.do_open_data, "Open"),
            (self.do_sounding, "New"),
            (self.do_save, "Save"),
            None,
            (self.do_undo, "Undo"),
            (self.do_process, "Process"),
            (self.do_statistics, "Statistics"),
            (self.do_invert, "Invert"),
            (self.do_stop, "Stop"),
            None,
            (self.do_split, "Split layer"),
            (self.do_join, "Delete layer"),
            (self.do_equivalent, "Equivalent"),
            None,
            (self.do_section, "Section"),
            (self.do_stack, "Compare"),
            (self.do_fence, "3D"),
            (self.do_ground, "Topography"),
        ):
            if entry is None:
                tools.addSeparator()
                continue
            action, short = entry
            action.setIconText(short)
            tools.addAction(action)
        for action, short in (
            (self.do_whole, "Figure alone"),
            (self.do_help, "Help"),
        ):
            action.setIconText(short)
            end.addAction(action)
        end.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred
        )

    def _make_status(self) -> None:
        bar = self.statusBar()
        self.place = QLabel()
        self.points = QLabel()
        self.layers = QLabel()
        self.rms = QLabel()
        self.trial = QLabel()
        self.trial.hide()
        self.bar = QProgressBar()
        # The text is on the left, where it has room.
        self.bar.setFixedWidth(160)
        self.bar.setTextVisible(False)
        self.bar.hide()
        bar.addWidget(self.place, 1)
        for label in (self.points, self.layers, self.rms, self.bar):
            bar.addPermanentWidget(label)
        bar.addPermanentWidget(self.trial)

    def _make_edges(self) -> None:
        """Put a button beside each panel, to fold and unfold it.

        It stays at the edge of the window when the panel is away, so
        that the person always finds the way back.
        """
        areas = Qt.ToolBarArea
        for dock, name, key, away, back, area in (
            (
                *(self.tree_dock, "project", "Ctrl+1"),
                *("left", "right", areas.LeftToolBarArea),
            ),
            (
                *(self.panel_dock, "settings", "Ctrl+2"),
                *("right", "left", areas.RightToolBarArea),
            ),
            (
                *(self.bottom_dock, "data and the messages"),
                *("Ctrl+3", "down", "up", None),
            ),
        ):
            action = self._action(
                f"Fold the {name}",
                lambda d=dock: d.setVisible(d.isHidden()),
                key=key,
            )
            shown = dock.toggleViewAction()
            shown.toggled.connect(
                lambda on, a=action, n=name, s=(back, away): (
                    self._mark_fold(a, n, s[on], on)
                )
            )
            self._mark_fold(action, name, away, True)
            self.folds.append(action)
            if area is None:
                button = QToolButton()
                button.setAutoRaise(True)
                button.setDefaultAction(action)
                self.statusBar().addPermanentWidget(button)
                continue
            edge = QToolBar(f"Edge of the {name}")
            edge.setObjectName(edge.windowTitle())
            edge.setMovable(False)
            edge.setIconSize(QSize(14, 14))
            # Without it, the menu of the bars could hide the button.
            edge.toggleViewAction().setVisible(False)
            edge.addAction(action)
            self.addToolBar(area, edge)
        self.view_menu.addSeparator()
        self.view_menu.addActions([*self.folds, self.do_whole])

    def _make_looks(self, menu: QMenu) -> None:
        """Offer the looks that all the figures share."""
        self.looks: dict[str, dict[Any, QAction]] = {}
        for name, (title, choices, usual) in _LOOKS.items():
            now = usual
            if self.remember:
                # What a hand wrote in the settings can be anything.
                with contextlib.suppress(TypeError, ValueError):
                    now = type(usual)(self.settings.value(name, usual))
            if now not in choices.values():
                now = usual
            set_options(**{name: now})
            inner = menu.addMenu(title)
            group = QActionGroup(self)
            self.looks[name] = {}
            for text, value in choices.items():
                action = inner.addAction(text)
                action.setCheckable(True)
                action.setChecked(value == now)
                action.triggered.connect(
                    lambda _=False, name=name, value=value: (
                        self.set_look(name, value)
                    )
                )
                group.addAction(action)
                self.looks[name][value] = action

    def set_look(self, name: str, value: Any) -> None:
        """Change an option of watex for all the figures."""
        set_options(**{name: value})
        self.looks[name][value].setChecked(True)
        if self.remember:
            self.settings.setValue(name, value)
        for view in self.views():
            view.refresh()

    def _mark_fold(
        self, action: QAction, name: str, picture: str, on: bool
    ) -> None:
        verb = "Fold" if on else "Unfold"
        action.setText(f"{verb} the {name}")
        key = action.shortcut().toString()
        action.setToolTip(f"{verb} the {name} ({key})")
        action.setIcon(icon(picture))

    def show_whole(self) -> None:
        """Give all the window to the figure, or give it back."""
        docks = (self.tree_dock, self.panel_dock, self.bottom_dock)
        shown = [dock for dock in docks if not dock.isHidden()]
        for dock in shown or self._folded or docks:
            dock.setVisible(not shown)
        self._folded = shown

    # Messages

    def say(self, text: str) -> None:
        text = in_words(text)
        self.progress.say(text)
        LOG.info(text)

    def complain(self, text: str) -> None:
        """Show an error that the person must read."""
        self.say(text)
        QMessageBox.warning(self, "SBC", in_words(text))

    def confirm(self, text: str) -> bool:
        yes = QMessageBox.StandardButton.Yes
        no = QMessageBox.StandardButton.No
        return (
            QMessageBox.question(self, "SBC", text, yes | no, no)
            == yes
        )

    # Items and their windows

    @property
    def view(self) -> FigureView | None:
        window = self.area.currentSubWindow()
        return window.widget() if window else None

    @property
    def item(self) -> Item | None:
        return self.view.item if self.view else None

    def _window_of(self, item: Item) -> QMdiSubWindow | None:
        for window in self.area.subWindowList():
            if window.widget().item is item:
                return window
        return None

    def views(self) -> list[FigureView]:
        return [w.widget() for w in self.area.subWindowList()]

    def show(self) -> None:
        super().show()
        self.resizeDocks(
            [self.tree_dock, self.panel_dock],
            [220, 370],
            Qt.Orientation.Horizontal,
        )
        self.resizeDocks(
            [self.bottom_dock], [230], Qt.Orientation.Vertical
        )
        saved = self.settings.value("layout")
        if self.remember and saved is not None:
            self.restoreState(saved, _LAYOUT)

    def add(self, items: list[Item]) -> None:
        """Add items to the project, and look at the first one."""
        for item in items:
            self.project.add(item)
        self._refresh_tree()
        if items:
            self.open_item(items[0])

    def open_item(self, item: Item) -> None:
        window = self._window_of(item)
        if window is None:
            view = self._make_view(item)
            view.hovered.connect(self.place.setText)
            window = self.area.addSubWindow(view)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            window.setWindowIcon(icon(_ICONS[item.kind]))
            window.setWindowTitle(item.name)
            window.resize(760, 480)
            view.refresh()
            window.show()
        self.area.setActiveSubWindow(window)

    def _make_view(self, item: Item) -> FigureView:
        if isinstance(item, Sounding):
            view = SoundingView(item)
            view.log_spacing = self.do_log.isChecked()
            view.edited.connect(self._model_changed)
            view.asked_split.connect(self.split_layer)
            view.asked_join.connect(self.join_layer)
            return view
        if isinstance(item, Profile):
            return ProfileView(item)
        if isinstance(item, Line):
            view = LineView(item)
            view.asked_spectrum.connect(self.show_spectrum)
            view.asked_signal.connect(self.show_signal)
            view.asked_zone.connect(self.add_zone)
            return view
        if isinstance(item, FieldMap):
            return MapView(item)
        if isinstance(item, Fence):
            view = FenceView(item, self.project)
            view.asked_line.connect(self.open_named)
            return view
        return SectionView(item, self.project)

    def _activated(self, window: QMdiSubWindow | None) -> None:
        # Qt also calls this when the focus goes to another program.
        if window is None and self.area.currentSubWindow():
            return
        self._show_item(window.widget().item if window else None)

    def _show_item(self, item: Item | None) -> None:
        """Show the settings, tables and numbers of an item."""
        self._select_in_tree(item)
        if isinstance(item, Sounding):
            panel = SoundingPanel(item)
        elif isinstance(item, Profile):
            panel = ProfilePanel(item)
        elif isinstance(item, Line):
            panel = LinePanel(item)
            panel.asked_ground.connect(self.edit_ground)
            panel.asked_settings.connect(self.edit_settings)
            panel.asked_b.connect(lambda b: self._move_line(b=b))
        elif isinstance(item, CrossSection):
            panel = SectionPanel(item, self.project)
        elif isinstance(item, FieldMap):
            panel = MapPanel(item)
        elif isinstance(item, Fence):
            panel = FencePanel(item, self.project)
            panel.asked_places.connect(self.read_places)
            panel.asked_boreholes.connect(self.read_boreholes)
            panel.asked_bodies.connect(self.find_bodies)
        else:
            panel = QLabel("Open an item of the project")
            panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if item is not None:
            panel.changed.connect(self._setting_changed)
            panel.asked.connect(self.invert)
            panel.refused.connect(self.complain)
        self._panel = panel
        while self.panel_box.count():
            old = self.panel_box.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        self.panel_box.addWidget(panel)
        self._fill_tables()
        self._update_state()

    def _fill_tables(self) -> None:
        """Show the measurements and the layers of the open item."""
        item = self.item
        titles, editable, data = measurements(item)
        write = (
            self._write_line
            if isinstance(item, Line)
            else self._write_value
        )
        self.data_table.show(data, titles, editable, write)
        self._fill_model()

    def _fill_model(self) -> None:
        item = self.item
        sounding = isinstance(item, Sounding)
        self.model_page.setVisible(sounding)
        model = item.model if sounding else None
        self.model_page.setEnabled(model is not None)
        self.model_table.show(layer_table(model))

    def _update_state(self) -> None:
        """Update the numbers and what can be pressed."""
        item, busy = self.item, self.worker is not None
        sounding = isinstance(item, Sounding)
        model = item.model if sounding else None
        points = layers = rms = ""
        if sounding:
            points = f"{len(item.used())} points"
            if model is not None:
                layers = f"{model.n_layers} layers"
                error = calculations.misfit(item, model)
                rms = f"RMS {error:.2f}%"
        elif isinstance(item, Profile):
            points = f"{len(item.used())} stations"
        elif isinstance(item, FieldMap):
            points = f"{len(item.used())} places"
        elif isinstance(item, Fence):
            points = f"{len(self.project.lines_of(item))} lines"
            if item.result is not None and item.shown == "block":
                rms = _quality(item.result)
        elif isinstance(item, Line):
            points = f"{int(item.use.sum())} measurements"
            if item.result is not None:
                rms = _quality(item.result)
        for label, text in (
            (self.points, points),
            (self.layers, layers),
            (self.rms, rms),
        ):
            label.setText(text)
            label.setVisible(bool(text))

        self._explain()
        free = not busy
        steps = isinstance(item, Processed) and item.can_process
        # Results of an older SBC do not have their errors.
        checked = isinstance(item, Line) and hasattr(
            item.result, "differences_"
        )
        for action, possible in (
            (
                self.do_invert,
                isinstance(item, (Sounding, Profile, Line, Fence)),
            ),
            (
                self.do_invert_all,
                bool(self._to_invert()),
            ),
            (self.do_undo, self._can_undo(item)),
            (self.do_redo, steps and item.work.can_redo),
            (self.do_process, steps),
            (self.do_statistics, steps),
            (self.do_start, sounding),
            (self.do_split, model is not None),
            (self.do_join, model is not None and model.n_layers > 1),
            (
                self.do_equivalent,
                model is not None and model.covariance is not None,
            ),
            (
                self.do_section,
                len(self.project.of_kind("sounding")) > 1,
            ),
            (self.do_fence, bool(self.project.of_kind("line"))),
            (self.do_stack, bool(self.project.of_kind("line"))),
            (self.do_ground, isinstance(item, Line)),
            (self.do_settings, isinstance(item, Line)),
            (self.do_errors, checked),
            (self.do_rms, checked),
            (self.do_rename, item is not None),
            (self.do_remove, item is not None),
            (self.do_open, True),
            (self.do_open_data, True),
            (self.do_new, True),
            (self.do_sounding, True),
        ):
            action.setEnabled(free and possible)
        self.examples.setEnabled(free)
        self.do_figure.setEnabled(item is not None)
        self.do_export.setEnabled(
            model is not None
            or getattr(item, "result", None) is not None
            or isinstance(item, FieldMap)
        )
        self.do_stop.setEnabled(busy)
        # The data must not change under a calculation.
        self._panel.setEnabled(free)
        self.bottom.widget(0).setEnabled(free)
        self.model_page.setEnabled(free and model is not None)
        rows = sounding or isinstance(item, (Profile, Fence))
        section = isinstance(item, CrossSection)
        self.add_row.setVisible(rows)
        self.reject_rows.setVisible(item is not None and not section)
        self.use_rows.setVisible(item is not None and not section)
        self.remove_rows.setVisible(rows)
        for view in self.views():
            if isinstance(view, SoundingView):
                view.locked = busy
        name = self.project.path
        name = name.stem if name else "New project"
        star = "*" if self.project.changed else ""
        self.setWindowTitle(f"{name}{star} - SBC")

    def _explain(self) -> None:
        """Write what the result of the open item can mean."""
        text = describe(read_item(self.item), self.item)
        # The place of the reader stays when nothing changed.
        if text != self._meant:
            self._meant = text
            self.meaning.setHtml(text)

    def _can_undo(self, item: Item | None) -> bool:
        if isinstance(item, Sounding):
            return bool(item.undo)
        return isinstance(item, Processed) and bool(item.steps)

    # The tree

    def _refresh_tree(self) -> None:
        self.tree.clear()
        for kind, title in _GROUPS.items():
            items = self.project.of_kind(kind)
            if not items:
                continue
            group = QTreeWidgetItem(self.tree, [title])
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for item in items:
                row = QTreeWidgetItem(group, [item.name])
                row.setIcon(0, icon(_ICONS[kind]))
                row.setData(0, _FOUND, item)
            group.setExpanded(True)
        self._select_in_tree(self.item)

    def _rows(self) -> list[QTreeWidgetItem]:
        return [
            self.tree.topLevelItem(i).child(j)
            for i in range(self.tree.topLevelItemCount())
            for j in range(self.tree.topLevelItem(i).childCount())
        ]

    def _select_in_tree(self, item: Item | None) -> None:
        for row in self._rows():
            if row.data(0, _FOUND) is item:
                if not row.isSelected():
                    self.tree.setCurrentItem(row)
                return

    def _tree_clicked(self, row: QTreeWidgetItem) -> None:
        item = row.data(0, _FOUND)
        # Several rows are selected to make a section, not to look.
        if item is not None and len(self.tree.selectedItems()) < 2:
            self.open_item(item)

    def _tree_menu(self, place) -> None:
        if self.item is None:
            return
        menu = QMenu(self)
        menu.addActions(
            [
                self.do_invert,
                self.do_section,
                self.do_rename,
                self.do_remove,
            ]
        )
        menu.popup(self.tree.viewport().mapToGlobal(place))

    def _go(self, by: int) -> None:
        items = [row.data(0, _FOUND) for row in self._rows()]
        if items:
            now = next(
                (i for i, x in enumerate(items) if x is self.item), -by
            )
            self.open_item(items[(now + by) % len(items)])

    # Changes

    def _changed(self) -> None:
        self.project.changed = True
        self._update_state()

    def _setting_changed(self, name: str) -> None:
        item, view = self.item, self.view
        if isinstance(item, Line) and name == "method":
            self._panel.show_method()
            self._panel.show_views()
        if name in _DRAWN:
            view.refresh()
        if name == "array":
            self._fill_tables()
        if name in ("position", "elevation"):
            self._refresh_sections()
        self._changed()

    def _move_line(self, **values: Any) -> None:
        """Change the ground or the far electrode of the open line."""
        item = self.item
        try:
            with _patience():
                item.change(**values)
        except WatexError as error:
            self.complain(f"Nothing was changed. {error}")
        else:
            self.view.refresh()
            self._changed()
        self._soon(lambda: self._show_item(self.item))

    def edit_ground(self) -> None:
        """Read or write the topography of the open line."""
        dialog = TopographyDialog(self.item, self._folder(), self)
        dialog.refused.connect(self.complain)
        if dialog.exec():
            self.set_ground(**dialog.values)

    def set_ground(
        self, ground: pd.DataFrame | None, along_ground: bool
    ) -> None:
        had_result = self.item.result is not None
        self._move_line(ground=ground, along_ground=along_ground)
        self.say(
            f"{self.item.name}: the ground was changed."
            + (" Press Invert again." if had_result else "")
        )

    def edit_settings(self) -> SettingsWindow:
        """Open the finer settings of the inversion of a line."""
        window = SettingsWindow(
            self.item,
            self._folder(),
            others=len(self.project.of_kind("line")) > 1,
            parent=self,
        )
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.refused.connect(self.complain)
        window.accepted.connect(
            lambda: self.set_settings(
                window.settings, window.everywhere.isChecked()
            )
        )
        self.finer = window
        window.open()
        return window

    def add_zone(self, x: float, depth: float) -> None:
        """Open the settings with a known zone around a place."""
        item = self.item
        block = item.result.blocks_
        row = int(np.searchsorted(block.depth, depth)) - 1
        row = min(max(row, 0), len(block.depth) - 2)
        step = float(np.median(np.diff(item.places)))
        near = np.argmin(
            np.hypot(
                item.result.section_["x"] - x,
                item.result.section_["depth"] - depth,
            )
        )
        rho = item.result.section_["resistivity"].iloc[int(near)]
        window = self.edit_settings()
        window.add_zone(
            wx.KnownZone(
                float(f"{rho:.2g}"),
                x=(round(x - step, 1), round(x + step, 1)),
                depth=(
                    round(float(block.depth[row]), 1),
                    round(float(block.depth[row + 1]), 1),
                ),
            )
        )
        window.tabs.setCurrentIndex(2)
        window.show_blocks()

    def set_settings(
        self, settings: wx.SectionSettings, everywhere: bool = False
    ) -> None:
        """Keep the finer settings for the open line, or for all."""
        item = self.item
        had_result = item.result is not None
        item.settings = settings
        others = 0
        for line in self.project.of_kind("line") if everywhere else ():
            if line is not item:
                line.settings = settings.change(
                    zones=line.settings.zones,
                    borders=line.settings.borders,
                    boreholes=line.settings.boreholes,
                )
                others += 1
        self._panel.show_settings()
        self._changed()
        self.say(
            f"{item.name}: the settings of the inversion are kept"
            + (f", for {others} other lines too" if others else "")
            + (". Press Invert again." if had_result else ".")
        )

    def show_errors(self) -> None:
        """Show how far each measurement is from the section."""
        item = self.item
        window = ErrorsWindow(item, self)
        window.asked_reject.connect(
            lambda rows: self._step(rows, "use", False)
        )
        self.beside = window
        window.open()

    def show_rms(self) -> None:
        found = self.item.result
        self._beside(
            f"RMS after each iteration - {self.item.name}",
            lambda ax: found.plot_progress(ax),
        )

    def show_spectrum(self, x: float, depth: float) -> None:
        """Show the phase of a block at each frequency."""
        found = self.item.result
        self._beside(
            f"Spectrum - {self.item.name}",
            lambda ax: found.plot_spectrum(x, depth, ax),
        )

    def show_signal(self, a: float, m: float) -> None:
        """Show the phase of a measurement, and the coupling."""
        found = self.item.result
        self._beside(
            f"Signal - {self.item.name}",
            lambda ax: found.plot_signal(a, m, ax),
        )

    def _beside(self, title: str, draw: Callable[[Any], Any]) -> None:
        self.beside = FigureWindow(title, draw, self)
        self.beside.show()

    def _refresh_sections(self) -> None:
        for view in self.views():
            if isinstance(view, (SectionView, FenceView)):
                view.refresh()

    def _soon(self, run: Callable[[], None]) -> None:
        """Run after the cell that is being edited has closed."""
        QTimer.singleShot(0, run)

    def _write_value(self, row: int, name: str, value: Any) -> bool:
        """Write in the table of a sounding or of a profile."""
        item = self.item
        if isinstance(item, Fence):
            item.guessed = False
        elif name != "use" and value <= 0 and name != "station":
            self.complain("This value must be more than zero.")
            return False
        elif item.can_process and value == value:
            return self._step(row, name, value)
        else:
            # A row that is not complete can not be a step.
            item.forget_steps()
        item.data.loc[row, name] = value
        self._soon(self._data_changed)
        return True

    def _write_line(self, row: int, name: str, value: Any) -> bool:
        if name == "resistivity" and self.item.ground is not None:
            # The steps do not know the ground that was chosen here.
            factor = self.item.survey.geometric_factor[row]
            name, value = "resistance", value / factor
        return self._step(row, name, value)

    def _step(self, rows: Any, name: str, value: Any) -> bool:
        """Change some rows with a step, that can be undone."""
        rows = [int(row) for row in np.atleast_1d(rows)]
        try:
            if name == "use":
                how = "restore" if value else "reject"
                note = self.item.process(how, rows=rows)
            else:
                note = self.item.process(
                    "write", rows=rows, column=name, value=value
                )
        except WatexError as error:
            self.complain(str(error))
            return False
        self.say(f"{self.item.name}: {note}")
        self._soon(self._data_changed)
        return True

    def process(self, tab: str = "processing") -> None:
        """Open the window that corrects the data of the item."""
        item = self.item
        alike = [
            other
            for other in self.project.of_kind(item.kind)
            if other is not item and other.can_process
        ]
        try:
            with _patience():
                window = ProcessingWindow(
                    item, alike, self._folder(), self
                )
        except WatexError as error:
            self.complain(str(error))
            return
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.stepped.connect(self._stepped)
        window.said.connect(self.say)
        window.refused.connect(self.complain)
        window.asked_help.connect(
            lambda: HelpWindow(window).open_page("processing")
        )
        window.open_tab(tab)
        self.processing = window
        window.open()

    def _stepped(self, item: Item) -> None:
        """Show data that the other window changed."""
        if item is self.item:
            self._data_changed()
            return
        if not isinstance(item, Sounding):
            item.result = None
        window = self._window_of(item)
        if window is not None:
            window.widget().refresh()
        self._refresh_sections()
        self._changed()

    def _data_changed(self) -> None:
        item = self.item
        if isinstance(item, (Profile, Line)):
            # It was for the measurements before this change.
            item.result = None
        if isinstance(item, Sounding):
            self.view.equivalents = []
            self._refresh_sections()
        place = self.data_view.verticalScrollBar().value()
        index = self.data_view.currentIndex()
        self._fill_tables()
        self.data_view.setCurrentIndex(
            self.data_table.index(index.row(), index.column())
        )
        self.data_view.verticalScrollBar().setValue(place)
        if isinstance(item, Profile):
            self._panel.show_result()
        self.view.refresh()
        self._changed()

    def _add_row(self) -> None:
        item = self.item
        if isinstance(item, Fence):
            self._add_point()
            return
        item.forget_steps()
        item.data.loc[len(item.data)] = [
            True if c == "use" else np.nan for c in item.data
        ]
        item.data["use"] = item.data["use"].astype(bool)
        self._data_changed()
        self.data_view.scrollToBottom()

    def _add_point(self) -> None:
        """Add a point to the selected line, after its row."""
        item = self.item
        row = self.data_view.currentIndex().row()
        if not 0 <= row < len(item.data):
            self.say("Select a row of the line first.")
            return
        point = item.data.iloc[[row]].assign(
            easting=np.nan, northing=np.nan
        )
        item.data = pd.concat(
            [item.data[: row + 1], point, item.data[row + 1 :]],
            ignore_index=True,
        )
        self._data_changed()

    def _selected(self) -> list[int]:
        chosen = self.data_view.selectionModel().selection()
        return sorted({index.row() for index in chosen.indexes()})

    def _remove_rows(self) -> None:
        rows, item = self._selected(), self.item
        if not rows:
            return
        if (
            isinstance(item, Processed)
            and item.can_process
            and len(rows) < len(item.data)
        ):
            self.say(
                f"{item.name}: {item.process('delete', rows=rows)}"
            )
        else:
            if isinstance(item, Processed):
                item.forget_steps()
            data = item.data.drop(index=rows)
            item.data = data.reset_index(drop=True)
        self._data_changed()

    def _use_rows(self, use: bool) -> None:
        """Use the selected rows, or stop using them."""
        rows, item = self._selected(), self.item
        if not rows:
            self.say("Select some rows of the table first.")
        elif isinstance(item, Processed) and item.can_process:
            self._step(rows, "use", use)
        else:
            item.data.loc[rows, "use"] = use
            self._data_changed()

    def _write_model(self, row: int, name: str, value: Any) -> bool:
        model = self.item.model
        if not value > 0:
            self.complain("This value must be more than zero.")
            return False
        rho, thick = model.resistivity.copy(), model.thickness.copy()
        if name == "resistivity":
            rho[row] = value
        elif row >= len(thick):
            self.complain(
                "The last layer goes down without end. Split it to "
                "give it a bottom."
            )
            return False
        elif name == "thickness":
            thick[row] = value
        else:
            thick[row] = value - (model.depth[row] - thick[row])
            if thick[row] <= 0:
                self.complain(
                    "The bottom of a layer must be under its top."
                )
                return False
        self.item.set_model(model.edited(rho, thick))
        self._soon(self._model_changed)
        return True

    def _model_changed(self) -> None:
        """Show a model that was found or edited."""
        view = self.view
        view.equivalents = []
        view.refresh()
        self._fill_tables()
        with contextlib.suppress(AttributeError):
            self._panel.layers.setValue(self.item.n_layers)
        self._refresh_sections()
        self._changed()

    def _layer(self, layer: int | None) -> int:
        if layer is not None:
            return layer
        row = self.model_view.currentIndex().row()
        last = self.item.model.n_layers - 1
        return row if 0 <= row <= last else last

    def start_by_hand(self) -> None:
        try:
            model = calculations.start_model(self.item)
        except WatexError as error:
            self.complain(str(error))
            return
        self.item.set_model(model)
        self._model_changed()

    def split_layer(self, layer: int | None = None) -> None:
        self.item.set_model(self.item.model.split(self._layer(layer)))
        self._model_changed()

    def join_layer(self, layer: int | None = None) -> None:
        self.item.set_model(
            self.item.model.without(self._layer(layer))
        )
        self._model_changed()

    def undo(self) -> None:
        """Take back the last change of the open item."""
        item = self.item
        if not isinstance(item, Sounding):
            item.undo_step()
        elif item.undo[-1] == "data":
            item.step_back()
        else:
            item.step_back()
            self._model_changed()
            return
        self._data_changed()

    def redo(self) -> None:
        self.item.redo_step()
        self._data_changed()

    def find_equivalents(self) -> None:
        item = self.item
        self.view.equivalents = calculations.equivalent_models(
            item, item.model
        )
        self.view.refresh()
        self.say(
            f"{item.name}: {len(self.view.equivalents)} other models "
            "with almost the same misfit. The data can not choose "
            "between them."
        )

    def make_section(self) -> None:
        """Make a section of the selected soundings, or of all."""
        chosen = [
            row.data(0, _FOUND).name
            for row in self.tree.selectedItems()
            if isinstance(row.data(0, _FOUND), Sounding)
        ]
        if len(chosen) < 2:
            chosen = [s.name for s in self.project.of_kind("sounding")]
        self.add([CrossSection("Section", chosen)])

    def open_named(self, name: str) -> None:
        """Open the line that has a name."""
        for line in self.project.of_kind("line"):
            if line.name == name:
                self._soon(partial(self.open_item, line))
                return

    def make_stack(self) -> None:
        """Put the sections of the lines on one page."""
        self.make_fence("Lines to compare", "stack")

    def make_fence(
        self, name: str = "Lines in 3D", shown: str = "fence"
    ) -> None:
        """Put the selected lines together, or all of them."""
        lines = [
            row.data(0, _FOUND)
            for row in self.tree.selectedItems()
            if isinstance(row.data(0, _FOUND), Line)
        ]
        if len(lines) < 2:
            lines = self.project.of_kind("line")
        points = pd.DataFrame(
            {"line": [], "easting": [], "northing": []}
        )
        fence = Fence(name, points, shown=shown)
        for line in lines:
            fence.place(line)
        self.add([fence])

    def read_places(self) -> None:
        self._read_beside(
            "Places of the lines",
            self.set_places,
            "*.csv *.txt *.xlsx",
        )

    def read_boreholes(self) -> None:
        self._read_beside(
            "Boreholes", self.set_boreholes, "*.csv *.txt *.xlsx"
        )

    def _read_beside(
        self, title: str, use: Callable[[Path], None], kinds: str
    ) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            title,
            self._folder(),
            f"Tables ({kinds});;All files (*)",
        )
        if not path:
            return
        self._remember(path)
        try:
            use(Path(path))
        except WatexError as error:
            self.complain(str(error))
        except Exception as error:
            LOG.exception("Reading %s failed", path)
            self.complain(
                f"{Path(path).name} can not be read: {error}"
            )

    def set_places(self, path: Path) -> None:
        """Put the lines at the places of a file."""
        item = self.item
        found = reading.read_places(path, item.names)
        known = set(found["line"])
        lost = [n for n in item.names if n not in known]
        old = item.data[item.data["line"].isin(lost)]
        item.data = pd.concat(
            [found.assign(use=True), old], ignore_index=True
        )
        item.guessed = bool(lost)
        self.say(f"Places of {', '.join(sorted(known))}: {path.name}")
        if lost:
            self.say(f"  No place for {', '.join(lost)}")
        self._data_changed()

    def set_boreholes(self, path: Path) -> None:
        """Draw the boreholes of a file."""
        self.item.boreholes = reading.read_layers(path)
        self.say(f"Boreholes: {path.name}")
        self.view.refresh()
        self._changed()

    def rename(self) -> None:
        item = self.item
        name, good = QInputDialog.getText(
            self, "Rename", "New name", text=item.name
        )
        if good:
            self.project.rename(item, name)
            self._window_of(item).setWindowTitle(item.name)
            self._refresh_tree()
            self.view.refresh()
            self._refresh_sections()
            self._update_state()

    def remove(self) -> None:
        item = self.item
        if not self.confirm(f"Remove {item.name} from the project?"):
            return
        self.project.remove(item)
        self._window_of(item).close()
        self._refresh_tree()
        self._refresh_sections()
        self._update_state()

    def _log(self) -> None:
        for view in self.views():
            if isinstance(view, SoundingView):
                view.log_spacing = self.do_log.isChecked()
                view.refresh()

    def _mode(self, mode) -> None:
        self.area.setViewMode(mode)
        for window in self.area.subWindowList():
            if mode == QMdiArea.ViewMode.SubWindowView:
                window.showNormal()

    def _arrange(self, how: str) -> None:
        for action in self.findChildren(QAction):
            if action.text() == "&Separate windows":
                action.setChecked(True)
        self._mode(QMdiArea.ViewMode.SubWindowView)
        if how == "tile":
            self.area.tileSubWindows()
        else:
            self.area.cascadeSubWindows()

    # Calculations

    def invert(self) -> None:
        item = self.item
        if isinstance(item, Sounding):
            self._start(
                item.name,
                lambda: [(item, calculations.invert_sounding(item))],
            )
        elif isinstance(item, Profile):
            self._start(
                item.name,
                lambda: [(item, calculations.study_profile(item))],
            )
        elif isinstance(item, Line):
            self._start(
                item.name,
                lambda: [(item, calculations.invert_line(item))],
            )
        elif isinstance(item, FieldMap):
            self.add(item.profiles())
        elif isinstance(item, Fence):
            lines = self.project.lines_of(item)
            self._start(
                item.name,
                lambda: [
                    (item, calculations.invert_volume(item, lines))
                ],
            )

    def find_bodies(self) -> None:
        """Look for the bodies to drill in the block."""
        item = self.item
        self._start(
            f"{item.name}, bodies",
            lambda: [(item, calculations.find_bodies(item))],
        )

    def _to_invert(self) -> list[Item]:
        """Return what `Invert all` calculates.

        It is all the lines if a line is open, or lines in 3D, and
        all the soundings otherwise.
        """
        lines = self.project.of_kind("line")
        soundings = self.project.of_kind("sounding")
        if isinstance(self.item, Fence):
            return self.project.lines_of(self.item)
        if isinstance(self.item, Line) or not soundings:
            return lines
        return [s for s in soundings if len(s.used())]

    def invert_all(self) -> None:
        items = self._to_invert()
        calculate = {
            "sounding": calculations.invert_sounding,
            "line": calculations.invert_line,
        }

        def run() -> list[tuple[Item, Any]]:
            out = []
            for item in items:
                self.worker.check()
                try:
                    model = calculate[item.kind](item)
                except WatexError as error:
                    # The others can still be inverted.
                    self.worker.noted.emit(f"{item.name}: {error}")
                    continue
                out.append((item, model))
            return out

        lines = items and isinstance(items[0], Line)
        self._start(
            "All the lines" if lines else "All the soundings", run
        )

    def _start(self, name: str, run: Callable[[], Any]) -> None:
        if self.worker is not None:
            return
        self.worker = Worker(run, self)
        self.worker.progressed.connect(self._progress)
        self.worker.noted.connect(self.say)
        self.worker.succeeded.connect(self._succeeded)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._finished)
        self.bar.setRange(0, 0)
        self.bar.show()
        self.progress.start(name)
        self._update_state()
        self.worker.start()

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.progress.stopping()

    def _progress(self, step: dict[str, Any]) -> None:
        self.progress.follow(step)
        total = step["total"]
        self.bar.setRange(0, total or 0)
        self.bar.setValue(step["step"])
        self.place.setText(self.progress.name.text())

    def _tick(self, text: str) -> None:
        """Show, each second, that the calculation goes on."""
        self.place.setText(text)

    def _succeeded(self, found: list[tuple[Item, Any]]) -> None:
        for item, result in found:
            if isinstance(item, Sounding):
                item.set_model(result)
                notes = result.notes
                error = calculations.misfit(item, result)
                text = f"RMS {error:.2f}%"
            elif isinstance(result, wx.TargetBodies):
                item.bodies, notes = result, body_notes(result)
                item.bodies_of = item.body_key()
                item.shown = "bodies"
                count = result.n_bodies_
                text = f"{count} {'body' if count == 1 else 'bodies'}"
                self.bottom.setCurrentWidget(self.meaning)
            else:
                item.result, notes = result, result.fit_log_
                if isinstance(item, Line):
                    item.step = None
                if isinstance(item, Fence):
                    item.shown, item.inverted = "block", item.places()
                text = (
                    f"station {result.station_:g} m"
                    if isinstance(item, Profile)
                    else _quality(result)
                )
            self.say(f"{item.name}: {text}")
            for note in notes:
                self.say(f"  {note}")
            window = self._window_of(item)
            if window is not None:
                view = window.widget()
                if isinstance(view, SoundingView):
                    view.equivalents = []
                view.refresh()
        self._refresh_sections()
        if found:
            self.project.changed = True

    def _failed(self, error: Exception) -> None:
        if isinstance(error, StoppedError):
            self.say("Stopped. Nothing was changed.")
        elif isinstance(error, WatexError):
            self.complain(str(error))
        elif isinstance(error, MemoryError):
            self.complain(
                "There is not enough memory for this line. Close "
                "other programs, or leave out some measurements."
            )
        else:
            LOG.error("The calculation failed", exc_info=error)
            self.complain(
                "The calculation failed: "
                f"{type(error).__name__}: {error}"
            )

    def _finished(self) -> None:
        self.worker.deleteLater()
        self.worker = None
        self.progress.finish()
        self.bar.hide()
        self.place.clear()
        self._show_item(self.item)

    # Files

    def _may_lose(self) -> bool:
        """Return False if the person wants to keep the project."""
        if not self.project.changed or not len(self.project):
            return True
        choice = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            "SBC",
            "Save the changes of this project?",
            choice.Save | choice.Discard | choice.Cancel,
            choice.Save,
        )
        if answer == choice.Save:
            return self.save()
        return answer == choice.Discard

    def _set_project(self, project: Project) -> None:
        self.area.closeAllSubWindows()
        self.project = project
        self._refresh_tree()
        if len(project):
            self.open_item(project.items[0])
        else:
            self._show_item(None)

    def new_project(self) -> None:
        if self._may_lose():
            self._set_project(Project())

    def new_sounding(self) -> None:
        self.add([reading.new_sounding()])
        self.bottom.setCurrentIndex(0)

    def example(self, name: str) -> None:
        self.add(reading.EXAMPLES[name]())
        self.say(f"Example: {name}")

    def _folder(self) -> str:
        return str(self.settings.value("folder", ""))

    def _remember(self, path: str | Path) -> None:
        if self.remember:
            self.settings.setValue("folder", str(Path(path).parent))

    def open_data(self, kind: str | None = None) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open data", self._folder(), reading.FILTER
        )
        if paths:
            self._remember(paths[0])
            self.open_paths(paths, kind)

    def open_srs(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "All the recordings of one line",
            self._folder(),
            "Recordings (*.srs *.SRS)",
        )
        if paths:
            self._remember(paths[0])
            self.open_paths(paths)

    def open_paths(
        self, paths: list[str], kind: str | None = None
    ) -> None:
        """Open files. Those of the same line are opened together."""
        try:
            single, groups = reading.sort_files(
                [Path(p) for p in paths]
            )
        except (WatexError, OSError) as error:
            self.complain(str(error))
            return
        if kind not in (None, "line"):
            # The person said what they are.
            single, groups = [Path(p) for p in paths], []
        for path in single:
            self.open_path(path, kind)
        for files in groups:
            name = files[0].name
            if len(files) > 1:
                name += f" and {len(files) - 1} more"
            self._open(
                name,
                lambda files=files: reading.open_together(files),
                lambda error, files=files: self._one_by_one(
                    files, error
                ),
            )

    def _one_by_one(
        self, files: list[Path], error: Exception
    ) -> list[Item]:
        """Open the good files of a group, and name the bad ones."""
        if files[0].suffix.lower() == ".srs":
            self.complain(str(error))
            return []
        for path in files:
            self.open_path(path)
        return []

    def open_path(self, path: str, kind: str | None = None) -> None:
        """Open one file of data, or a project."""
        path = Path(path)
        if path.suffix.lower() == SUFFIX:
            self.load(path)
            return
        try:
            sheet, good = ask_sheet(path, self)
        except Exception as error:
            self.complain(f"{path.name} can not be read: {error}")
            return
        if good:
            self._open(
                path.name,
                lambda: reading.open_file(path, kind, sheet=sheet),
                lambda error: self._ask_columns(
                    path, kind, sheet, error
                ),
            )

    def _open(
        self,
        name: str,
        read: Callable[[], list[Item]],
        ask: Callable[[Exception], list[Item]] | None = None,
    ) -> None:
        """Read items and show them, or say what is wrong."""
        try:
            with _patience(), reading.as_notes() as doubts:
                items = read()
        except WatexError as error:
            if ask is None:
                self.complain(str(error))
                return
            items = ask(error)
        except Exception as error:
            # A file can be wrong in ways that nobody thought of.
            LOG.exception("Reading %s failed", name)
            self.complain(f"{name} can not be read: {error}")
            return
        if items:
            with _patience():
                self.add(items)
            self.say(f"Opened {name}")
            for note in [*doubts, *reading_notes(items)]:
                self.say(f"  {note}")

    def _ask_columns(
        self,
        path: Path,
        kind: str | None,
        sheet: str | None,
        error: Exception,
    ) -> list[Item]:
        """Ask the person for the columns, until they are right."""
        try:
            table, _ = read_table(path, sheet=sheet)
        except Exception:
            self.complain(str(error))
            return []
        dialog = ImportDialog(path, table, str(error), self)
        if kind is not None:
            dialog.kind.setCurrentIndex(dialog.kind.findData(kind))
        while dialog.exec():
            try:
                return reading.open_file(
                    path,
                    dialog.kind.currentData(),
                    columns=dialog.columns(),
                    sheet=sheet,
                )
            except Exception as wrong:
                self.complain(str(wrong))
        return []

    def open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open project",
            self._folder(),
            f"SBC project (*{SUFFIX})",
        )
        if path:
            self._remember(path)
            self.load(path)

    def load(self, path: str | Path) -> None:
        if not self._may_lose():
            return
        try:
            project = Project.load(path)
        except (ProjectError, OSError) as error:
            self.complain(str(error))
            return
        self._set_project(project)
        self.say(f"Opened {Path(path).name}")

    def save(self) -> bool:
        if self.project.path is None:
            return self.save_as()
        return self._save_to(self.project.path)

    def save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save project",
            self._folder(),
            f"SBC project (*{SUFFIX})",
        )
        if not path:
            return False
        self._remember(path)
        if not path.lower().endswith(SUFFIX):
            path += SUFFIX
        return self._save_to(path)

    def _save_to(self, path: str | Path) -> bool:
        try:
            self.project.save(path)
        except Exception as error:
            LOG.exception("Saving failed")
            self.complain(f"The project was not saved: {error}")
            return False
        if self.backup is not None:
            self.backup.forget()
        self.say(f"Saved {Path(path).name}")
        self._update_state()
        return True

    def save_figure(self) -> None:
        name = Path(self._folder()) / f"{self.item.name}.png"
        kinds = "Picture (*.png);;PDF (*.pdf);;SVG (*.svg)"
        if isinstance(self.item, Fence):
            kinds += ";;Web page that turns (*.html)"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the figure", str(name), kinds
        )
        if path:
            self._remember(path)
            self.save_figure_to(path)

    def save_figure_to(self, path: str | Path) -> None:
        page = Path(path).suffix.lower() == ".html"
        try:
            if page and isinstance(self.view, FenceView):
                with _patience():
                    self.view.save_page(path)
            else:
                self.view.figure.savefig(path, dpi=300)
        except Exception as error:
            self.complain(f"The figure was not saved: {error}")
            return
        self.say(f"Saved {Path(path).name}")

    def export(self) -> None:
        """Write the result as a table."""
        name = Path(self._folder()) / f"{self.item.name}.csv"
        formats = ["Table (*.csv)", "Excel (*.xlsx)"]
        if isinstance(self.item, FieldMap):
            formats += MAP_FORMATS.values()
        elif isinstance(self.item, Line):
            formats += LINE_FORMATS.values()
        elif isinstance(self.item, Fence):
            formats.insert(0, "ParaView (*.vtk)")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export results", str(name), ";;".join(formats)
        )
        if path:
            self._remember(path)
            self.export_to(path)

    def export_to(self, path: str | Path) -> None:
        table = result_table(self.item)
        suffix = Path(path).suffix.lower()
        try:
            if (
                isinstance(self.item, FieldMap)
                and suffix in MAP_FORMATS
            ):
                export_map(self.item, Path(path))
            elif isinstance(self.item, Line) and suffix == ".dat":
                export_points(self.item, Path(path))
            elif isinstance(self.item, Fence) and suffix == ".vtk":
                self.item.result.block_.save(path)
            elif Path(path).suffix.lower() == ".xlsx":
                with pd.ExcelWriter(path) as book:
                    table.to_excel(
                        book, sheet_name="Results", index=False
                    )
                    for name, rows in sheets(self.item).items():
                        rows.to_excel(
                            book, sheet_name=name, index=False
                        )
                    method_table(self.item).to_excel(
                        book, sheet_name="Method", index=False
                    )
            else:
                table.to_csv(path, index=False)
        except Exception as error:
            self.complain(f"The table was not saved: {error}")
            return
        self.say(f"Saved {Path(path).name}")

    # Help and events

    def show_help(self, name: str | None = None) -> None:
        """Open a page, or the one of what is open."""
        if self.help is None:
            self.help = HelpWindow(self)
        item = self.item
        if name is None:
            name = item.kind if item is not None else "start"
            name = "sounding" if name == "section" else name
            if isinstance(item, Line) and item.method.endswith("SIP"):
                name = "spectral"
        self.help.open_page(name)

    def show_license(self, keeper: Keeper) -> None:
        """Say how long the trial still is, or whose license it is."""
        self.keeper = keeper
        status = keeper.status()
        self.do_license.setVisible(bool(status.text))
        self.trial.setVisible(status.days is not None)
        self.trial.setText(status.text)
        last = status.days is not None and status.days <= 7
        self.trial.setStyleSheet(
            "color: #b3400a; font-weight: bold;" if last else ""
        )

    def ask_license(self) -> None:
        """Open the window of the license."""
        LicenseWindow(self.keeper, self).exec()
        self.show_license(self.keeper)

    # New versions

    def watch_updates(
        self, updater: Updater, *, first_start: bool = False
    ) -> None:
        """Tell what an update brought, and look for the next one."""
        updater.setParent(self)
        self.updates = UpdateWindow(updater, self)
        self.updates.told.connect(self.say)
        self.updates.chosen.connect(self.update_now)
        self.do_update.setVisible(True)
        before = updater.updated_from(first_start=first_start)
        if before is not None:
            old = f" from {before}" if before else ""
            self.say(
                f"SBC was updated{old} to {__version__}. What changed "
                "is in Help > What is new."
            )
            self.show_help("news")
        updater.answered.connect(self._announce)
        if updater.due():
            # The person first sees the window.
            QTimer.singleShot(3000, self, updater.look)

    def _announce(self, found: list[Release]) -> None:
        """Show the bar, unless the person knows this version."""
        if (
            found
            and not self.updates.isVisible()
            and self.updates.updater.wanted(found[0])
        ):
            self.update_bar.tell(found[0])
            self.say(f"SBC {found[0].version} is available.")

    def look_for_updates(self) -> None:
        """Ask now if there is a new version."""
        self.show_updates()
        self.updates.look()

    def show_updates(self) -> None:
        self.update_bar.hide()
        self.updates.show()
        self.updates.raise_()
        self.updates.activateWindow()

    def update_now(self, release: Release) -> None:
        """Close SBC and let the installer open the new one."""
        if not self.close():
            return
        if not self.updates.updater.install(release.version):
            self.complain(
                "The installer did not start. Choose Help > Check "
                "for updates at the next start of SBC."
            )
        QApplication.quit()

    # Accidents

    def protect(self, folder: Path | None = None) -> None:
        """Keep a log and copies, and offer those of an accident."""
        folder = folder or home()
        log = start_log(folder)
        catch_errors(
            lambda text, details: tell_problem(
                self, text, details, str(log or "no file")
            )
        )
        try:
            self.backup = Backup(
                folder / "copies", lambda: self.project, self
            )
        except OSError:
            self.say("SBC can not keep copies on this disk.")
            return
        self.recover()

    def recover(self) -> None:
        """Offer the work of a program that did not close well."""
        for path in self.backup.lost():
            when = datetime.fromtimestamp(path.stat().st_mtime)
            if not self.confirm(
                "SBC did not close well. Open the copy of your work "
                f"of {when:%Y-%m-%d, %H:%M}? If you answer No, it is "
                "deleted."
            ):
                path.unlink()
                continue
            try:
                project = Project.load(path)
            except (ProjectError, OSError) as error:
                self.complain(str(error))
                path.replace(path.with_suffix(".damaged"))
                continue
            # It is not saved anywhere that the person knows.
            project.path, project.changed = None, True
            self._set_project(project)
            self.say("Your work is back. Save it now.")
            self.backup.save()
            if self.backup.path.exists():
                path.unlink()
            # The older copies are offered at the next start.
            return

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls() and self.worker is None:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        self.open_paths(
            [url.toLocalFile() for url in urls if url.isLocalFile()]
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.worker is not None:
            if not self.confirm("Stop the calculation and close SBC?"):
                event.ignore()
                return
            # It may have ended while the question was open.
            if self.worker is not None:
                self.worker.stop()
                self.worker.wait()
        if not self._may_lose():
            event.ignore()
            return
        if self.remember:
            self.settings.setValue("layout", self.saveState(_LAYOUT))
        if self.backup is not None:
            self.backup.close()
        event.accept()
