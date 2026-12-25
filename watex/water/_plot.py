from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..api.typing import NDArray
from ..exceptions import SurveyError
from ..plotting import (
    FORBIDDEN,
    MARK,
    apply_look,
    data_color,
    new_axes,
    tidy,
)
from ._quality import ion_shares

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._quality import WaterQuality

_H = np.sqrt(3) / 2
_GAP = 24.0  # between the two triangles, in percent
_LINE = "#8a8a8a"
_GRID = "#dcdcdc"
_MARKERS = "osD^vP"
_COLORS = (MARK, "#1a9e77", "#8a5cd1", "#c23b6b", "#6b6b6b")


def plot_piper(model: WaterQuality, ax: Axes | None) -> Axes:
    """Draw a Piper diagram: two triangles and a diamond."""
    plus, minus = ion_shares(model.milliequivalents_)
    known = ~np.isnan(plus + minus).any(axis=1)
    if not known.any():
        raise SurveyError(
            "No sample has all the ions of a Piper diagram: calcium, "
            "magnesium, sodium, bicarbonate, chloride and sulfate."
        )
    ax = new_axes(ax, (8, 7.4))
    _draw_frame(ax)
    left = _in_triangle(plus[known, 1], plus[known, 2])
    right = _in_triangle(minus[known, 1], minus[known, 2])
    right[:, 0] += 100 + _GAP
    places = np.stack([left, right, _in_diamond(left, right)])
    sites = model.site_[known]
    if len(sites) <= len(_MARKERS):
        for i, site in enumerate(sites):
            ax.plot(
                *places[:, i].T,
                linestyle="none",
                marker=_MARKERS[i],
                color=(data_color(), *_COLORS)[i],
                markeredgecolor="white",
                markersize=9,
                label=site,
            )
        ax.legend(loc="upper left", frameon=False, title="Samples")
    else:
        bad = model.status_[known] == "above a health limit"
        for chosen, color, label in (
            (~bad, data_color(), "Other samples"),
            (bad, MARK, "Above a health limit"),
        ):
            if chosen.any():
                ax.plot(
                    *places[:, chosen].reshape(-1, 2).T,
                    linestyle="none",
                    marker="o",
                    color=color,
                    markeredgecolor="white",
                    markersize=7,
                    label=label,
                )
        ax.legend(loc="upper left", frameon=False)
    ax.set_title("Piper diagram (% of meq/L)", loc="left")
    return apply_look(ax, frame=False, grid=False)


def _in_triangle(
    top: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.column_stack([right + top / 2, top * _H])


def _in_diamond(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Follow the outer sides of the triangles until they meet."""
    step = (right[:, 0] - left[:, 0]) / 2
    step += (right[:, 1] - left[:, 1]) / (4 * _H)
    return np.column_stack(
        [left[:, 0] + step, left[:, 1] + 2 * _H * step]
    )


def _draw_frame(ax: Axes) -> None:
    shift = 100 + _GAP
    middle = 50 + shift / 2
    bottom = _GAP * _H
    text = {"ha": "center", "va": "center", "fontsize": 9}

    def line(a, b, main):
        ax.plot(
            *np.transpose([a, b]),
            color=_LINE if main else _GRID,
            linewidth=1.0 if main else 0.7,
            zorder=1,
        )

    for part in np.arange(0, 101, 20):
        main = part in (0, 100)
        rest = 100 - part
        for x in (0, shift):
            line(
                (x + part / 2, part * _H),
                (x + 100 - part / 2, part * _H),
                main,
            )
            line((x + part, 0), (x + part + rest / 2, rest * _H), main)
            line((x + part, 0), (x + part / 2, part * _H), main)
        half = part / 2
        line(
            (middle - half, bottom + part * _H),
            (middle - half + 50, bottom + (part + 100) * _H),
            main,
        )
        line(
            (middle + half, bottom + part * _H),
            (middle + half - 50, bottom + (part + 100) * _H),
            main,
        )
    small = {**text, "fontsize": 7, "color": "#555555"}
    for part in (20, 40, 60, 80):
        up = part * _H
        # Magnesium, calcium and sodium.
        ax.text(part / 2 - 4, up, part, **small)
        ax.text(100 - part, -4, part, **small)
        ax.text(100 - part / 2 + 4, up, 100 - part, **small)
        # Bicarbonate, chloride and sulfate.
        ax.text(shift + part, -4, part, **small)
        ax.text(shift + part / 2 - 4, up, 100 - part, **small)
        ax.text(shift + 100 - part / 2 + 4, up, part, **small)
    ax.text(50, -11, "← Ca", **text)
    ax.text(shift + 50, -11, "Cl + NO$_3$ →", **text)
    side = 50 * _H
    ax.text(14, side, "Mg →", rotation=60, **text)
    ax.text(86, side, "Na + K →", rotation=-60, **text)
    ax.text(
        shift + 14, side, "← HCO$_3$ + CO$_3$", rotation=60, **text
    )
    ax.text(shift + 86, side, "← SO$_4$", rotation=-60, **text)
    high = bottom + 150 * _H
    ax.text(
        middle - 34,
        high,
        "SO$_4$ + Cl + NO$_3$ →",
        rotation=60,
        **text,
    )
    ax.text(middle + 34, high, "← Ca + Mg", rotation=-60, **text)
    ax.set_aspect("equal")
    ax.set_xlim(-12, shift + 112)
    ax.set_ylim(-16, bottom + 206 * _H)
    ax.axis("off")


def plot_limits(model: WaterQuality, ax: Axes | None) -> Axes:
    """Draw each value divided by its limit."""
    table = model.ratios_
    table = table[np.isfinite(table["ratio"])]
    table = table[table["ratio"].gt(0)]
    if table.empty:
        raise SurveyError(
            "No substance of your file has a limit to compare with."
        )
    worst = table.groupby("substance")["ratio"].max().sort_values()
    row = {name: i for i, name in enumerate(worst.index)}
    ax = new_axes(ax, (8, 1.8 + 0.32 * len(row)))
    ax.axvline(1, color=FORBIDDEN, linewidth=1.5, label="Limit")
    for kind, color, marker, label in (
        ("health", MARK, "o", "Health limit"),
        ("acceptability", data_color(), "s", "Taste, stains or scale"),
    ):
        part = table[table["kind"].eq(kind)]
        if len(part):
            ax.plot(
                part["ratio"],
                part["substance"].map(row),
                linestyle="none",
                marker=marker,
                markersize=8,
                markeredgecolor="white",
                color=color,
                label=label,
            )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter("{x:g}")
    above = table[table["ratio"].gt(1)]
    if len(above) <= 15:
        for site, name, ratio in zip(
            above["site"],
            above["substance"],
            above["ratio"],
            strict=True,
        ):
            ax.annotate(
                site,
                (ratio, row[name]),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize="small",
            )
    ax.set_yticks(
        range(len(row)),
        [n.replace("tds", "dissolved solids") for n in row],
    )
    ax.set_ylim(-0.6, len(row) - 0.4)
    ax.set_xlabel("Value divided by its limit")
    count = int((model.status_ != "no limit passed").sum())
    title = (
        f"{count} of {len(model.site_)} samples are outside a limit"
    )
    tidy(ax, title, below=-0.22 - 0.6 / len(row))
    ax.grid(axis="x", color=_GRID, linewidth=0.8)
    return ax
