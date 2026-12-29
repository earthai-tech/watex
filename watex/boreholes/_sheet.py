"""Draw the technical sheet of a water borehole."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ..exceptions import ValidationError
from ..plotting import apply_look
from ..plotting._arrows import set_arrows
from ..utils.validation import normalize_name
from ._plot import _draw_words, fill_layer, set_font, show_paint
from ._rocks import Paint
from ._well import is_open, read_parts

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..hydrogeology import PumpingTest

_WATER = "#2b7bba"
_TUBE = "#4d4d4d"
# What is around the tubes: parts of its name, and how it is drawn.
_FILLS = (
    (("cement", "ciment"), Paint("#a8a8a8", "x")),
    (
        ("gravel", "gravier", "sand", "sable"),
        Paint("#f1d9a0", "circles"),
    ),
    (("clay", "argil", "bentonit"), Paint("#a9815a", "dashes")),
    (
        ("cutting", "remblai", "fill", "toutvenant"),
        Paint("#d9d0c3", "dots"),
    ),
)
_OTHER = Paint("#e8e8e8", "")
# Half width of the drilled hole, and of the widest tube.
_HOLE, _WIDE = 0.34, 0.2


def draw_sheet(
    top: pd.Series,
    tables: Mapping[str, pd.DataFrame],
    column: str | None,
    paints: Mapping[str, Paint],
    *,
    test: PumpingTest | None,
    flow_unit: str,
    info: Mapping[str, object],
    title: str | None,
    height: float,
) -> Figure:
    """Draw the rocks, the tubes, the inflows and the main numbers."""
    if tables["tubes"].empty:
        raise ValidationError(
            f"The borehole {top['hole']!r} has no tube in the table."
        )
    end = float(top["length"])
    widths = [1.0, 2.2, 2.6] if column is not None else [2.2, 2.6]
    figure, axes = plt.subplots(
        1,
        len(widths),
        figsize=(sum(widths) + 1.7, height),
        gridspec_kw={"width_ratios": widths},
        layout="constrained",
    )
    axes = list(axes)
    handles = {}
    if column is not None:
        found = _draw_words(
            *(axes[0], tables["rocks"], column, paints),
            *(np.asarray, (0.0, end), "legend"),
        )
        handles = {w: show_paint(p) for w, p in found.items()}
        axes[0].set_title("Rocks", fontsize="medium")
    well, side = axes[-2:]
    marks = _draw_well(well, top, tables, flow_unit)
    well.set_title("Construction", fontsize="medium")
    for ax in axes[:-1]:
        # A little air for the head of the tubes.
        ax.set_ylim(end * 1.02, -0.03 * end)
        apply_look(ax)
        set_arrows(ax, False)
        ax.spines[:].set_visible(False)
        ax.set_xticks([])
    axes[0].set_ylabel("Depth (m)")
    axes[0].spines["left"].set_visible(True)
    for ax in axes[1:-1]:
        ax.set_yticks([])
    lines = _write_facts(top, tables, test, info)
    _fill_side(side, handles, marks, lines)
    name = top["hole"] if title is None else title
    figure.suptitle(name, x=0.01, ha="left", weight="bold")
    set_font(figure)
    return figure


def _draw_well(
    ax: Axes,
    top: pd.Series,
    tables: Mapping[str, pd.DataFrame],
    unit: str,
) -> dict[str, object]:
    end = float(top["length"])
    marks: dict[str, object] = {}
    ax.set_xlim(-0.4, 1.0)
    ax.add_patch(
        Rectangle(
            (-_HOLE, 0),
            2 * _HOLE,
            end,
            facecolor="#f7f4ef",
            edgecolor="0.35",
            linewidth=0.8,
        )
    )
    if "fill" in tables:
        table = tables["fill"]
        words = table[_name_fill(table)].astype(str)
        for start, stop, word in zip(
            table["from"], table["to"], words, strict=True
        ):
            paint = _paint_fill(word)
            box = (-_HOLE, start, 2 * _HOLE, stop - start)
            fill_layer(ax, box, paint, 0.3)
            marks[word] = show_paint(paint)
    tubes = tables["tubes"].assign(
        part=read_parts(tables["tubes"]).to_numpy()
    )
    wide = pd.Series(1.0, index=tubes.index)
    if "diameter" in tubes and tubes["diameter"].notna().any():
        wide = tubes["diameter"] / tubes["diameter"].max()
        wide = wide.fillna(1.0)
    # The wide tubes are behind the narrow ones.
    for i in wide.sort_values(ascending=False, kind="stable").index:
        row, half = tubes.loc[i], _WIDE * wide[i]
        start = -0.02 * end if row["from"] == 0 else row["from"]
        _draw_tube(ax, half, start, row["to"], is_open(row["part"]))
        marks[str(row["part"])] = (
            _show_screen() if is_open(row["part"]) else _show_tube()
        )
    _draw_water(ax, top, tables, marks, unit)
    return marks


def _draw_tube(
    ax: Axes, half: float, start: float, end: float, open_: bool
) -> None:
    ax.add_patch(
        Rectangle(
            (-half, start),
            2 * half,
            end - start,
            facecolor="white",
            linewidth=0,
        )
    )
    if open_:
        ax.add_patch(
            Rectangle(
                (-half, start),
                2 * half,
                end - start,
                facecolor="#dcecf7",
                edgecolor=_WATER,
                hatch="---",
                linewidth=1.0,
            )
        )
        return
    for side in (-half, half):
        ax.plot(
            [side, side],
            [start, end],
            color=_TUBE,
            linewidth=2.6,
            solid_capstyle="butt",
        )


def _show_tube() -> Line2D:
    return Line2D([], [], color=_TUBE, linewidth=2.6)


def _show_screen() -> Patch:
    return Patch(
        facecolor="#dcecf7", edgecolor=_WATER, hatch="---", linewidth=1
    )


def _draw_water(
    ax: Axes,
    top: pd.Series,
    tables: Mapping[str, pd.DataFrame],
    marks: dict[str, object],
    unit: str,
) -> None:
    level = top.get("static_level", np.nan)
    if isinstance(level, (int, float)) and np.isfinite(level):
        ax.plot([-_WIDE, _WIDE], [level, level], color=_WATER, lw=1.8)
        ax.plot(0, level, "v", color=_WATER, ms=8, mec="white")
        marks["static level"] = Line2D(
            *([], []), color=_WATER, marker="v", linewidth=1.8
        )
    if "inflows" not in tables or tables["inflows"].empty:
        return
    table = tables["inflows"]
    depth = (
        table["depth"]
        if "depth" in table
        else (table["from"] + table["to"]) / 2
    )
    flow = table["flow"] if "flow" in table else depth * np.nan
    most = flow.max()
    for at, q in zip(depth, flow, strict=True):
        size = 1.0 if not np.isfinite(q) else 0.7 + 1.5 * q / most
        ax.annotate(
            "",
            (_HOLE, at),
            (_HOLE + 0.2, at),
            arrowprops={
                "arrowstyle": "-|>",
                "color": _WATER,
                "linewidth": 1.6 * size,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        text = f"{at:g} m" + (
            f"\n{q:g} {unit}" if np.isfinite(q) else ""
        )
        ax.text(
            *(_HOLE + 0.22, at, text),
            va="center",
            fontsize="x-small",
            color=_WATER,
        )
    marks["inflow"] = Line2D(
        *([], []), color=_WATER, marker="<", linewidth=1.8
    )


def _name_fill(table: pd.DataFrame) -> str:
    for column in table.columns:
        if normalize_name(column) in ("fill", "material", "part"):
            return column
    raise ValidationError(
        "The table around the tubes needs a column 'fill', such as "
        "'gravel' or 'cement'."
    )


def _paint_fill(word: str) -> Paint:
    plain = normalize_name(word)
    for parts, paint in _FILLS:
        if any(part in plain for part in parts):
            return paint
    return _OTHER


def _write_facts(
    top: pd.Series,
    tables: Mapping[str, pd.DataFrame],
    test: PumpingTest | None,
    info: Mapping[str, object],
) -> list[tuple[str, str]]:
    out = [(str(k), str(v)) for k, v in info.items()]
    names = {
        "easting": ("Easting", "m"),
        "northing": ("Northing", "m"),
        "elevation": ("Elevation", "m"),
        "length": ("Depth", "m"),
        "static_level": ("Static level", "m"),
    }
    for key, (name, unit) in names.items():
        value = top.get(key, np.nan)
        if isinstance(value, (int, float)) and np.isfinite(value):
            out.append((name, f"{value:,.10g} {unit}"))
    tubes = tables["tubes"]
    open_ = tubes[read_parts(tubes).map(is_open).astype(bool)]
    metres = (open_["to"] - open_["from"]).sum()
    out.append(("Screen", f"{metres:g} m"))
    if test is not None:
        test._check_fitted()
        out.append(
            ("Transmissivity", f"{test.transmissivity_:.2g} m2/s")
        )
        if np.isfinite(test.storativity_):
            out.append(("Storativity", f"{test.storativity_:.2g}"))
    return out


def _fill_side(
    ax: Axes,
    rocks: Mapping[str, object],
    marks: Mapping[str, object],
    lines: list[tuple[str, str]],
) -> None:
    ax.set_axis_off()
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 1)
    step = 0.031
    y = 1.0
    for name, value in lines:
        ax.text(0.0, y, name, va="top", color="0.4", fontsize="small")
        ax.text(0.47, y, value, va="top", fontsize="small")
        y -= step
    legend = {**rocks, **marks}
    ax.legend(
        list(legend.values()),
        list(legend),
        loc="upper left",
        bbox_to_anchor=(-0.02, y - 0.02),
        frameon=False,
        fontsize="small",
        handlelength=2.0,
        handleheight=1.3,
        borderaxespad=0,
    )
