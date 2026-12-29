"""Control samples: can the laboratory be trusted?"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..api.typing import PathLike
from ..compat.sklearn import POSITIVE, validate_params
from ..exceptions import SurveyError, ValidationError
from ..interpretation._drillholes import _open
from ..plotting import apply_look, data_color, fit_log_axis
from ..utils.validation import normalize_name
from ._plot import set_font
from ._read import Problem, _read_values, _rename

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_KINDS = {
    "standard": ("standard", "std", "crm", "srm", "etalon", "étalon"),
    "blank": ("blank", "blanc"),
    "duplicate": ("duplicate", "dup", "doublon", "repeat"),
}
_BAD = "#c8452d"
# Below this many times the limit, two values differ by nature.
_NEAR = 10


class AssayControl:
    """Check the control samples sent with the cores.

    A laboratory gives a number for everything. Standards, whose grade
    is known, say if its numbers are right. Blanks, without metal, say
    if one sample dirties the next one. Duplicates say how much a
    number changes when the same core is measured again.

    Parameters
    ----------
    controls : DataFrame or path
        One row for each control sample, in the order of the
        laboratory: ``kind`` (``"standard"``, ``"blank"`` or
        ``"duplicate"``), ``value``: the grade received, and
        ``expected``: the certified grade of a standard, or the first
        grade of a duplicate. ``deviation``, the certified standard
        deviation, is needed for the standards. A CSV file is
        accepted.
    limit : float
        Detection limit of the laboratory, in the unit of the grade.
    max_sigma : float, default=3.0
        A standard fails when it is farther than this many deviations
        from its grade, or when two in a row are farther than two
        deviations on the same side.
    blank_factor : float, default=5.0
        A blank fails above this many times the limit.
    max_error : float, default=20.0
        A duplicate fails when it differs from the first grade by more
        than this (percent of their mean). Those near the limit are
        not judged.
    columns : dict, optional
        Your names of the columns: ``{"Type": "kind"}``.

    Attributes
    ----------
    samples : DataFrame
        The control samples, with their ``score`` and ``failed``. The
        score is a number of deviations for a standard, of limits for
        a blank, and a difference in percent for a duplicate.
    summary : DataFrame
        One row for each kind: ``samples``, ``failed``, and ``error``
        (percent): the mean error of the standards, with its sign, and
        the mean coefficient of variation of the duplicates.
    limit : float
        The detection limit.

    See Also
    --------
    Boreholes : The tables of the boreholes.

    Notes
    -----
    The mean coefficient of variation is that of [1]_. It counts the
    whole way of the sample after the point where it was divided: a
    duplicate of the core holds more error than one of the powder.

    References
    ----------
    .. [1] Stanley, C. R., Lawie, D. (2007). Average relative error in
       geochemical determinations: clarification, calculation, and a
       plea for consistency. *Exploration and Mining Geology*, **16**,
       267-275.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> controls = pd.DataFrame(
    ...     {
    ...         "kind": ["standard", "blank", "duplicate", "standard"],
    ...         "value": [0.51, 0.004, 0.33, 0.62],
    ...         "expected": [0.50, None, 0.30, 0.50],
    ...         "deviation": [0.02, None, None, 0.02],
    ...     }
    ... )
    >>> control = wx.AssayControl(controls, limit=0.01)
    >>> control.summary.round(1)
                 samples  failed  error
    kind
    standard           2       1   13.0
    blank              1       0    NaN
    duplicate          1       0    6.7
    """

    @validate_params(
        {
            "limit": POSITIVE,
            "max_sigma": POSITIVE,
            "blank_factor": POSITIVE,
            "max_error": POSITIVE,
            "columns": [dict, None],
        }
    )
    def __init__(
        self,
        controls: pd.DataFrame | PathLike,
        limit: float,
        *,
        max_sigma: float = 3.0,
        blank_factor: float = 5.0,
        max_error: float = 20.0,
        columns: Mapping[str, str] | None = None,
    ) -> None:
        self.limit = float(limit)
        self.max_sigma = max_sigma
        self.blank_factor = blank_factor
        self.max_error = max_error
        table = _read(controls, dict(columns or {}))
        table["score"], table["failed"] = np.nan, False
        for judge, kind in (
            (self._judge_standards, "standard"),
            (self._judge_blanks, "blank"),
            (self._judge_duplicates, "duplicate"),
        ):
            some = table["kind"] == kind
            if some.any():
                score, failed = judge(table[some])
                table.loc[some, "score"] = score
                table.loc[some, "failed"] = failed
        self.samples = table
        self.summary = self._sum_up()

    def __repr__(self) -> str:
        return (
            f"AssayControl({len(self.samples)} samples, "
            f"{int(self.samples['failed'].sum())} failed)"
        )

    def _judge_standards(self, rows: pd.DataFrame) -> tuple[Any, Any]:
        score = (rows["value"] - rows["expected"]) / rows["deviation"]
        failed = score.abs() > self.max_sigma
        # Two in a row on one side: the machine has moved.
        before = score.groupby(rows["expected"]).shift()
        both = (score.abs() > 2) & (before.abs() > 2)
        failed |= both & (score * before > 0)
        return score, failed

    def _judge_blanks(self, rows: pd.DataFrame) -> tuple[Any, Any]:
        score = rows["value"].abs() / self.limit
        return score, score > self.blank_factor

    def _judge_duplicates(self, rows: pd.DataFrame) -> tuple[Any, Any]:
        middle = (rows["value"] + rows["expected"]) / 2
        score = 100 * (rows["value"] - rows["expected"]) / middle
        far = middle >= _NEAR * self.limit
        return score, (score.abs() > self.max_error) & far

    def _sum_up(self) -> pd.DataFrame:
        out = []
        for kind in _KINDS:
            rows = self.samples[self.samples["kind"] == kind]
            if rows.empty:
                continue
            error = np.nan
            if kind == "standard":
                error = 100 * (rows["value"] / rows["expected"] - 1)
                error = error.mean()
            elif kind == "duplicate":
                middle = (rows["value"] + rows["expected"]) / 2
                far = rows["score"][middle >= _NEAR * self.limit]
                if len(far):
                    # The deviation of two values, over their mean.
                    error = np.sqrt((far**2 / 2).mean())
            out.append((kind, len(rows), rows["failed"].sum(), error))
        names = ["kind", "samples", "failed", "error"]
        return pd.DataFrame(out, columns=names).set_index("kind")

    def plot(self, figure: Figure | None = None) -> Figure:
        """Draw the control samples, in the order of the laboratory.

        Parameters
        ----------
        figure : matplotlib Figure, optional
            Draw in this figure, such as that of a window.

        Returns
        -------
        matplotlib Figure
            One panel for each kind. The samples that fail are red.
        """
        kinds = list(self.summary.index)
        if figure is None:
            figure = plt.figure(
                figsize=(4.4 * len(kinds), 3.8), layout="constrained"
            )
        axes = figure.subplots(1, len(kinds), squeeze=False)
        for ax, kind in zip(axes[0], kinds, strict=True):
            rows = self.samples[self.samples["kind"] == kind]
            if kind == "duplicate":
                self._draw_pairs(ax, rows)
            else:
                self._draw_order(ax, rows, kind)
            apply_look(ax)
        set_font(figure)
        return figure

    def _draw_order(
        self, ax: Any, rows: pd.DataFrame, kind: str
    ) -> None:
        x = np.arange(1, len(rows) + 1)
        score = rows["score"].to_numpy(float)
        if kind == "standard":
            for size, color in (
                (self.max_sigma, "#e3ecf5"),
                (2, "#c6d8ea"),
            ):
                ax.axhspan(-size, size, color=color, zorder=0, lw=0)
            ax.axhline(0, color="0.5", linewidth=0.8)
            ax.set_ylabel("Error (deviations)")
            ax.set_title("Standards", loc="left")
            most = max(np.nanmax(np.abs(score)), self.max_sigma) * 1.12
            ax.set_ylim(-most, most)
        else:
            most = max(np.nanmax(score), self.blank_factor) * 1.12
            ax.axhspan(0, self.blank_factor, color="#e3ecf5", lw=0)
            ax.set_ylabel("Value / detection limit")
            ax.set_title("Blanks", loc="left")
            ax.set_ylim(0, most)
        ax.plot(x, score, color=data_color(), linewidth=0.8)
        bad = rows["failed"].to_numpy(bool)
        for some, color in ((~bad, "white"), (bad, _BAD)):
            ax.plot(
                *(x[some], score[some], "o"),
                markerfacecolor=color,
                markeredgecolor=data_color(),
                markersize=5,
            )
        ax.set_xlim(0, len(rows) + 1)
        ax.set_xlabel("Order of the samples")

    def _draw_pairs(self, ax: Any, rows: pd.DataFrame) -> None:
        one = rows["expected"].to_numpy(float)
        two = rows["value"].to_numpy(float)
        both = np.concatenate([one, two])
        low = max(np.nanmin(both[both > 0]) * 0.7, self.limit / 4)
        ends = np.array([low, np.nanmax(both) * 1.4])
        for axis in (ax.xaxis, ax.yaxis):
            fit_log_axis(axis, ends, low=ends[0], high=ends[1])
            axis.set_major_formatter("{x:g}")
        part = self.max_error / 200
        turn = (1 + part) / (1 - part)
        ax.fill_between(
            *(ends, ends / turn, ends * turn),
            color="#e3ecf5",
            linewidth=0,
        )
        ax.plot(ends, ends, color="0.5", linewidth=0.8)
        bad = rows["failed"].to_numpy(bool)
        for some, color in ((~bad, "white"), (bad, _BAD)):
            ax.plot(
                *(one[some], two[some], "o"),
                markerfacecolor=color,
                markeredgecolor=data_color(),
                markersize=5,
            )
        ax.set(xlim=ends, ylim=ends)
        ax.set_xlabel("First grade")
        ax.set_ylabel("Second grade")
        ax.set_title("Duplicates", loc="left")


def _read(given: Any, columns: Mapping[str, str]) -> pd.DataFrame:
    table = _open(given, "controls")
    # These names are used only here, so plain capitals are enough.
    names = {
        c: normalize_name(c)
        for c in table.columns
        if normalize_name(c)
        in ("kind", "value", "expected", "deviation")
        and c not in columns
    }
    table = _rename(
        table, "controls", [], [], {**names, **columns}, []
    )
    for name in ("kind", "value", "expected"):
        if name not in table:
            raise SurveyError(
                f"`controls` needs a column {name!r}. Columns are: "
                f"{', '.join(map(str, table.columns))}."
            )
    kinds = []
    for word in table["kind"]:
        plain = normalize_name(word)
        for kind, others in _KINDS.items():
            if any(plain.startswith(o) for o in others):
                kinds.append(kind)
                break
        else:
            raise SurveyError(
                f"{word!r} is not a kind of control sample. Use "
                "'standard', 'blank' or 'duplicate'."
            )
    if "deviation" not in table:
        table["deviation"] = np.nan
    table["hole"] = [f"row {i + 1}" for i in range(len(table))]
    problems: list[Problem] = []
    values = ["value", "expected", "deviation"]
    table = _read_values(table, "controls", values, problems, [])
    if problems:
        one = problems[0]
        raise SurveyError(f"`controls`, {one.hole}: {one.problem}.")
    table["kind"] = kinds
    for name, needed in (
        ("value", {"standard", "blank", "duplicate"}),
        ("expected", {"standard", "duplicate"}),
        ("deviation", {"standard"}),
    ):
        some = table["kind"].isin(needed)
        if not some.any():
            continue
        lost = some & ~pd.to_numeric(table[name], "coerce").notna()
        if lost.any():
            row = table[lost].iloc[0]
            raise SurveyError(
                f"`controls`, {row['hole']}: a {row['kind']} needs "
                f"its {name!r}."
            )
        table[name] = pd.to_numeric(table[name])
    wrong = table["deviation"] <= 0
    if wrong.any():
        raise ValidationError("A `deviation` must be above 0.")
    return table[["kind", *values]].reset_index(drop=True)
