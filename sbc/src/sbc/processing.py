"""The window that corrects the data and shows their quality."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from watex import DataStatistics
from watex.exceptions import WatexError
from watex.processing._compare import plot_changes
from watex.processing._processor import count_changes
from watex.processing._work import GROUPS, STEPS, Work
from watex.statistics import _registry

from .canvas import UNDER_SCALE, FigureView
from .forms import Choices, OptionForm, WrongValueError
from .project import Processed
from .tables import DataTable
from .views import in_words

_COLUMNS = {
    "resistivity": "Apparent resistivity",
    "resistance": "Resistance",
    "phase": "Phase",
    "chargeability": "Chargeability",
    "error": "Error",
    "phase_error": "Error of the phase",
}
_HISTORY = {
    "title": "Step",
    "note": "What it did",
    "rejected": "Rejected",
    "changed": "Changed",
}


class CompareView(FigureView):
    """The data before and after, where the mouse can choose points.

    ``picked`` has the rows inside the rectangle that was drawn, or
    the nearest one for a click.
    """

    picked = Signal(object)
    follows_size = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.before: Work | None = None
        self.after: Work | None = None
        self.column = "resistivity"
        self.frequency: float | None = None
        self.picking = False
        self._axes: list[Any] = []
        self._start: Any = None
        self._box: Rectangle | None = None
        connect = self.canvas.mpl_connect
        connect("button_press_event", self._press)
        connect("motion_notify_event", self._move)
        connect("button_release_event", self._release)

    def show_works(self, before: Work, after: Work) -> None:
        self.before, self.after = before, after
        self.refresh()

    def draw(self) -> None:
        self._start = self._box = None
        if self.after is None:
            return
        if self.after.is_line:
            axes = self.stack([0.05, 1.15], 0.75)
        else:
            axes = self.stack([UNDER_SCALE])
        self._axes = plot_changes(
            *(self.before, self.after, self.column, axes),
            self.frequency,
        )
        if self.after.is_line:
            # One scale of colors is enough for both.
            for scale in axes[0].child_axes:
                if scale.get_ylabel() == "" and scale.patches:
                    scale.set_visible(False)

    def places(self) -> np.ndarray:
        """Return where the figure draws each row."""
        work = self.after
        if work.is_line:
            place = work.survey().pseudo_position()
            return np.column_stack([place["x"], -place["depth"]])
        x = "ab2" if work.kind == "sounding" else "station"
        return work.table[[x, "resistivity"]].to_numpy(dtype=float)

    def _press(self, event: Any) -> None:
        free = not self.toolbar.mode
        if (
            self.picking
            and free
            and event.button == 1
            and event.inaxes in self._axes
        ):
            self._start = event
            self._box = event.inaxes.add_patch(
                Rectangle(
                    (event.xdata, event.ydata),
                    *(0, 0),
                    facecolor="#257de0",
                    edgecolor="#257de0",
                    alpha=0.2,
                )
            )

    def _move(self, event: Any) -> None:
        first = self._start
        if first is None or event.inaxes is not first.inaxes:
            return
        self._box.set_width(event.xdata - first.xdata)
        self._box.set_height(event.ydata - first.ydata)
        self.canvas.draw_idle()

    def _release(self, event: Any) -> None:
        first, self._start = self._start, None
        if first is None:
            return
        self._box.remove()
        self.canvas.draw_idle()
        # In pixels, so that a log axis needs nothing more.
        at = first.inaxes.transData.transform(self.places())
        low = np.minimum([first.x, first.y], [event.x, event.y])
        high = np.maximum([first.x, first.y], [event.x, event.y])
        if (high - low).max() < 4:
            away = np.hypot(*(at - [event.x, event.y]).T)
            near = int(np.nanargmin(away))
            rows = np.array([near] if away[near] < 15 else [], int)
        else:
            rows = np.flatnonzero(
                ((at >= low) & (at <= high)).all(axis=1)
            )
        if len(rows):
            self.picked.emit(rows)


class StatisticsView(FigureView):
    """One figure of the statistics."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.found: DataStatistics | None = None
        self.name, self.options, self.panels = "", {}, 1

    def draw(self) -> None:
        if self.found is None or not self.name:
            return
        axes = self.figure.subplots(1, self.panels, squeeze=False)
        self.found.plot(self.name, list(axes[0]), **self.options)


class ProcessingWindow(QDialog):
    """Correct the data of an item, and look at their quality.

    A step changes the item at once, and ``stepped`` says so. Undo
    takes it back, now or when the project is opened again.

    Parameters
    ----------
    item : Sounding, Profile or Line
    alike : list
        The other items that the same steps could correct.
    folder : str
        Where the file dialogs open.
    """

    stepped = Signal(object)
    said = Signal(str)
    refused = Signal(str)
    asked_help = Signal()

    def __init__(
        self,
        item: Processed,
        alike: list[Processed] | None = None,
        folder: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.item, self.alike = item, alike or []
        self.folder = folder
        self.setWindowTitle(f"Data processing - {item.name}")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.setModal(True)
        self.resize(1180, 740)
        self._later = QTimer(self, singleShot=True, interval=250)
        self._later.timeout.connect(self.preview)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._make_steps(), "Processing")
        self.tabs.addTab(self._make_statistics(), "Statistics")
        self.right = QStackedWidget()
        self.right.addWidget(self._make_compare())
        self.right.addWidget(self._make_figures())
        self.tabs.currentChanged.connect(self.right.setCurrentIndex)
        self.tabs.currentChanged.connect(lambda: self.show_state())
        middle = QSplitter()
        middle.setChildrenCollapsible(False)
        middle.addWidget(self.tabs)
        middle.addWidget(self.right)
        middle.setSizes([330, 850])
        middle.setStretchFactor(1, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        self.state = QLabel()
        last = QHBoxLayout()
        last.addWidget(self.state, 1)
        self.do_help = self._button(
            "Help", self.asked_help.emit, "How to process the data"
        )
        last.addWidget(self.do_help)
        last.addWidget(close)
        box = QVBoxLayout(self)
        box.addWidget(middle, 1)
        box.addLayout(last)
        self.show_state()

    # Building

    def _button(self, text: str, run: Any, tip: str) -> QPushButton:
        out = QPushButton(text)
        out.setAutoDefault(False)
        out.setToolTip(tip)
        out.clicked.connect(lambda *_: run())
        return out

    def _make_steps(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        self.steps = Choices()
        self.steps.chosen.connect(self._choose_step)
        self.tip = QLabel(wordWrap=True)
        self.form = OptionForm(())
        self.form_box = QVBoxLayout()
        self.form_box.addWidget(self.form)
        self.look = QCheckBox("Show the effect before applying")
        # The effect on many recordings takes seconds.
        self.look.setChecked(self.item.work.work_.recordings is None)
        self.look.toggled.connect(self.preview)
        self.effect = QLabel(wordWrap=True)
        self.do_apply = self._button(
            "Apply", self.apply, "Do this step. It can be undone."
        )
        self.do_apply.setObjectName("run")
        box.addWidget(self.steps, 1)
        box.addWidget(self.tip)
        box.addLayout(self.form_box)
        box.addWidget(self.look)
        box.addWidget(self.effect)
        box.addWidget(self.do_apply)
        return page

    def _make_compare(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        self.view = CompareView()
        self.view.picked.connect(self.pick)
        self.column = QComboBox()
        self.column.currentIndexChanged.connect(self._turn_column)
        self.by_hand = QButtonGroup(self)
        self.by_hand.setExclusive(False)
        top = QHBoxLayout()
        top.addWidget(self.column)
        self.band = QComboBox()
        self.band.setToolTip("The frequency that the figure shows")
        self.band.currentIndexChanged.connect(self._turn_column)
        top.addWidget(self.band)
        top.addStretch()
        for name, text, tip in (
            (
                *("reject", "Reject with the mouse"),
                "Then click a point, or draw a rectangle",
            ),
            (
                *("restore", "Take back with the mouse"),
                "Then click a cross, or draw a rectangle",
            ),
        ):
            button = QPushButton(text, checkable=True)
            button.setAutoDefault(False)
            button.setToolTip(tip)
            button.setObjectName(name)
            button.toggled.connect(
                lambda on, b=button: self._arm(b, on)
            )
            self.by_hand.addButton(button)
            top.addWidget(button)
        self.history = DataTable(_HISTORY, parent=self)
        table = self._table(self.history)
        table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self.do_undo = self._button(
            "Undo", self.undo, "Take the last step back"
        )
        self.do_redo = self._button("Redo", self.redo, "Do it again")
        self.do_reset = self._button(
            "Undo all", self.reset, "Return to the data of the file"
        )
        self.do_save = self._button(
            "Save the steps...",
            self.save_steps,
            "Keep them in a file, for other data. Changes by hand "
            "are left out.",
        )
        self.do_load = self._button(
            "Steps of a file...",
            self.load_steps,
            "Do the steps that were saved before",
        )
        self.do_all = self._button(
            "Do the same on the others",
            self.do_alike,
            "Do these steps on all the items of this kind in the "
            "project. Changes by hand are left out.",
        )
        row = QHBoxLayout()
        for button in (self.do_undo, self.do_redo, self.do_reset):
            row.addWidget(button)
        row.addStretch()
        for button in (self.do_save, self.do_load, self.do_all):
            row.addWidget(button)
        under = QWidget()
        inside = QVBoxLayout(under)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.addWidget(table)
        inside.addLayout(row)
        parts = QSplitter(Qt.Orientation.Vertical)
        parts.setChildrenCollapsible(False)
        parts.addWidget(self.view)
        parts.addWidget(under)
        parts.setSizes([540, 130])
        parts.setStretchFactor(0, 1)
        box.addLayout(top)
        box.addWidget(parts, 1)
        return page

    def _make_statistics(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        self.figures = Choices()
        self.figures.chosen.connect(self._choose_figure)
        self.figure_tip = QLabel(wordWrap=True)
        self.figure_form = OptionForm(())
        self.figure_box = QVBoxLayout()
        self.figure_box.addWidget(self.figure_form)
        self.which = QComboBox()
        self.which.addItem("Data after the steps", "after")
        self.which.addItem("Data of the file", "before")
        self.which.currentIndexChanged.connect(self.show_figure)
        self.score = QLabel(wordWrap=True)
        self._found: tuple[str, DataStatistics] | None = None
        box.addWidget(self.which)
        box.addWidget(self.score)
        box.addWidget(self.figures, 1)
        box.addWidget(self.figure_tip)
        box.addLayout(self.figure_box)
        return page

    def _make_figures(self) -> QWidget:
        self.stat_view = StatisticsView()
        self.stat_table = DataTable({}, parent=self)
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self._table(self.stat_table))
        self.do_save_table = self._button(
            "Save the table...", self.save_table, "CSV or Excel"
        )
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(self.do_save_table)
        box.addLayout(row)
        self.problem = QLabel(
            alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True
        )
        self.shown = QStackedWidget()
        for widget in (self.stat_view, page, self.problem):
            self.shown.addWidget(widget)
        return self.shown

    def _table(self, model: DataTable) -> QTableView:
        view = QTableView()
        view.setModel(model)
        view.verticalHeader().setDefaultSectionSize(22)
        view.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        view.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        return view

    # What is shown

    def show_state(self) -> None:
        """Show the data, the history and what can be pressed."""
        work = self.item.work
        now = work.work_
        self.steps.show_entries(
            GROUPS,
            [
                s
                for s in STEPS.values()
                if s.fits(now) and not s.hidden
            ],
        )
        self.figures.show_entries(
            _registry.GROUPS,
            [
                v
                for v in _registry.VIEWS.values()
                if v.fits(now, work.first_)
            ],
        )
        self._show_columns(now)
        self._show_band(work.first_)
        history = work.history_
        history["title"] = [STEPS[s].title for s in history["step"]]
        history["note"] = [in_words(n) for n in history["note"]]
        self.history.show(history)
        some = len(history) > 0
        self.do_undo.setEnabled(some)
        self.do_reset.setEnabled(some)
        self.do_redo.setEnabled(work.can_redo)
        recipe = bool(work.recipe())
        self.do_save.setEnabled(recipe)
        self.do_all.setEnabled(recipe and bool(self.alike))
        self.state.setText(
            f"{work.n_data_} measurements in use, "
            f"{work.n_rejected_} rejected"
        )
        if self.tabs.currentIndex() == 0:
            self.preview()
        else:
            if self.figures.current() is None:
                self.figures.choose("score")
            self.show_figure()

    def _show_columns(self, work: Work) -> None:
        names = [c for c in _COLUMNS if c in work.table]
        old = [
            self.column.itemData(i) for i in range(self.column.count())
        ]
        if names == old:
            return
        self.column.blockSignals(True)
        self.column.clear()
        for name in names:
            self.column.addItem(_COLUMNS[name], name)
        self.column.setCurrentIndex(
            max(self.column.findData(self.view.column), 0)
        )
        self.column.blockSignals(False)
        self.column.setVisible(work.is_line)
        self.view.column = self.column.currentData()

    def _show_band(self, first: Work) -> None:
        """Offer the frequencies of the file, once."""
        self.band.setVisible(first.spectra is not None)
        if first.spectra is None or self.band.count():
            return
        self.band.blockSignals(True)
        self.band.addItem("All the frequencies", None)
        for one in first.spectra["frequency"]:
            self.band.addItem(f"{one:.4g} Hz", float(one))
        self.band.blockSignals(False)

    def _turn_column(self) -> None:
        self.view.column = self.column.currentData()
        self.view.frequency = self.band.currentData()
        self.view.refresh()

    def _hidden(self) -> dict[str, set[str]]:
        """Return the values that these data do not have."""
        return {"column": set(_COLUMNS) - set(self.item.work.table_)}

    def _new_form(
        self, box: QVBoxLayout, old: OptionForm, entry: Any
    ) -> OptionForm:
        form = OptionForm(
            entry.options if entry else (), self._hidden()
        )
        box.replaceWidget(old, form)
        old.hide()
        old.deleteLater()
        return form

    # Steps

    def _choose_step(self, step: Any) -> None:
        self.form = self._new_form(self.form_box, self.form, step)
        self.form.changed.connect(self._later.start)
        self.tip.setText(step.tip if step else "")
        if step is not None:
            # A step and the mouse would draw two things at once.
            for button in self.by_hand.buttons():
                button.setChecked(False)
        self.preview()

    def preview(self) -> None:
        """Draw what the chosen step would do, or what was done."""
        self._later.stop()
        step, work = self.steps.current(), self.item.work
        self.do_apply.setEnabled(step is not None)
        self.effect.clear()
        now = work.work_
        if step is None:
            self.view.show_works(work.first_, now)
            return
        if not self.look.isChecked():
            self.view.show_works(work.first_, now)
            return
        try:
            after = work.preview(step.name, **self.form.values())
        except (WatexError, WrongValueError) as error:
            self.effect.setText(in_words(str(error)))
            self.view.show_works(work.first_, now)
            return
        lost = int(now.use.sum() - after.use.sum())
        self.effect.setText(
            f"<b>Would do:</b> {in_words(after.note)}<br>"
            f"{lost} rejected, {count_changes(now, after)} changed."
        )
        self.view.show_works(now, after)

    def apply(self) -> None:
        step = self.steps.current()
        try:
            options = self.form.values()
        except WrongValueError as error:
            self.refused.emit(str(error))
            return
        if self._do(lambda: self.item.process(step.name, **options)):
            self.steps.leave()

    def _do(self, run: Any) -> bool:
        """Change the data, and show them. False if it can not."""
        try:
            note = run()
        except WatexError as error:
            self.refused.emit(str(error))
            return False
        if note:
            self.said.emit(f"{self.item.name}: {note}")
        self.stepped.emit(self.item)
        self.show_state()
        return True

    def undo(self) -> None:
        self._do(self.item.undo_step)

    def redo(self) -> None:
        self._do(self.item.redo_step)

    def reset(self) -> None:
        self._do(self.item.reset_steps)

    def _arm(self, button: QPushButton, on: bool) -> None:
        """Let the mouse choose points, for one of two reasons."""
        if on:
            for other in self.by_hand.buttons():
                if other is not button:
                    other.setChecked(False)
            self.steps.leave()
        self.view.picking = any(
            b.isChecked() for b in self.by_hand.buttons()
        )
        shape = Qt.CursorShape.CrossCursor
        if self.view.picking:
            self.view.canvas.setCursor(shape)
        else:
            self.view.canvas.unsetCursor()

    def pick(self, rows: np.ndarray) -> None:
        """Reject the points that the mouse chose, or take them."""
        use = self.item.work.work_.use
        for button in self.by_hand.buttons():
            name = button.objectName()
            if button.isChecked():
                rows = rows[use[rows] == (name == "reject")]
                if len(rows):
                    self._do(
                        lambda n=name, r=rows: self.item.process(
                            n, rows=r.tolist()
                        )
                    )
                return

    # Steps for other data

    def save_steps(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save the steps",
                str(Path(self.folder) / "steps.json"),
                "Steps (*.json)",
            )
        if not path:
            return
        steps = [
            {"step": name, "options": options}
            for name, options in self.item.work.recipe()
        ]
        try:
            Path(path).write_text(
                json.dumps(steps, indent=2), encoding="utf-8"
            )
        except OSError as error:
            self.refused.emit(f"The steps were not saved: {error}")
            return
        self.said.emit(f"Saved {Path(path).name}")

    def load_steps(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Steps of a file", self.folder, "Steps (*.json)"
            )
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8")
            steps = [
                (str(one["step"]), dict(one["options"]))
                for one in json.loads(text)
            ]
        except (OSError, ValueError, KeyError, TypeError):
            self.refused.emit(
                f"{Path(path).name} does not hold steps of SBC."
            )
            return
        self._do(lambda: self._run(self.item, steps))

    def _run(self, item: Processed, steps: list[Any]) -> str:
        """Do some steps on an item: all of them, or none."""
        done = 0
        try:
            for name, options in steps:
                item.process(name, **options)
                done += 1
        except WatexError:
            for _ in range(done):
                item.undo_step()
            raise
        return f"{done} step(s) done."

    def do_alike(self) -> None:
        """Do the steps on the other items of this kind."""
        steps = self.item.work.recipe()
        done = 0
        for item in self.alike:
            try:
                self._run(item, steps)
            except WatexError as error:
                self.said.emit(f"{item.name}: not changed. {error}")
                continue
            done += 1
            self.stepped.emit(item)
        text = f"The steps were done on {done} of {len(self.alike)}."
        self.said.emit(text)
        self.state.setText(text)

    # Statistics

    def _choose_figure(self, entry: Any) -> None:
        self.figure_form = self._new_form(
            self.figure_box, self.figure_form, entry
        )
        self.figure_form.changed.connect(self.show_figure)
        self.figure_tip.setText(entry.tip if entry else "")
        self.show_figure()

    def show_figure(self) -> None:
        """Draw the figure, or fill the table, that was chosen."""
        entry = self.figures.current()
        if entry is None or self.tabs.currentIndex() != 1:
            return
        # Some views need both states.
        first = self.which.currentData() == "before"
        first = first and not entry.compares
        try:
            found = self._measure(first)
            self._show_score(found)
            options = self.figure_form.values()
            if entry.makes == "table":
                self._fill(found.table(entry.name, **options))
                self.shown.setCurrentIndex(1)
                return
        except (WatexError, WrongValueError) as error:
            self.problem.setText(in_words(str(error)))
            self.shown.setCurrentIndex(2)
            return
        view = self.stat_view
        view.found, view.name = found, entry.name
        view.options, view.panels = options, entry.panels
        self.shown.setCurrentIndex(0)
        view.refresh()

    def _measure(self, first: bool) -> DataStatistics:
        """Return the statistics, made once for each state."""
        work = self.item.work
        key = "" if first else repr(work.recipe(by_hand=True))
        if self._found is None or self._found[0] != key:
            data = work.first_ if first else work
            self._found = key, DataStatistics().fit(data)
        return self._found[1]

    def _show_score(self, found: DataStatistics) -> None:
        """Write the quality, and what to do first."""
        if np.isnan(found.score_):
            self.score.setText("Too few data for a quality score.")
            return
        lines = [f"<b>Quality: {found.score_:.0f} of 100</b>"]
        advice = [html.escape(in_words(a)) for a in found.advice_]
        lines += advice[:1]
        if len(advice) > 1:
            lines.append(f"<i>And {len(advice) - 1} more.</i>")
        self.score.setText("<br>".join(lines))
        self.score.setToolTip("<br><br>".join(advice))

    def _fill(self, table: pd.DataFrame) -> None:
        if table.index.name or table.index.dtype == object:
            table = table.reset_index()
        self.table = table
        titles = {
            c: str(c).replace("_", " ").capitalize() for c in table
        }
        shown = table.copy()
        for name in shown.select_dtypes("bool"):
            shown[name] = np.where(shown[name], "Yes", "No")
        self.stat_table.show(shown, titles)

    def save_table(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save the table",
                str(Path(self.folder) / f"{self.item.name}.csv"),
                "Table (*.csv);;Excel (*.xlsx)",
            )
        if not path:
            return
        try:
            if Path(path).suffix.lower() == ".xlsx":
                self.table.to_excel(path, index=False)
            else:
                self.table.to_csv(path, index=False)
        except Exception as error:
            self.refused.emit(f"The table was not saved: {error}")
            return
        self.said.emit(f"Saved {Path(path).name}")

    def open_tab(self, name: str) -> None:
        """Show ``"processing"`` or ``"statistics"``."""
        self.tabs.setCurrentIndex(int(name == "statistics"))
