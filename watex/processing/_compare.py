"""Figures of the data before and after the processing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..exceptions import ValidationError
from ..plotting import (
    MARK,
    data_color,
    fit_log_axis,
    new_axes,
    plain_axes,
    style_axes,
    tidy,
)
from ._work import Work

_OLD = "#adb5bd"


def plot_changes(
    before: Work,
    after: Work,
    kind: str,
    axes: Any,
    frequency: float | None = None,
) -> list[Any]:
    """Draw both, with what was rejected."""
    if frequency is not None:
        before, after = (
            work.at_frequency(frequency) for work in (before, after)
        )
    if kind not in after.table or kind in ("use", "a", "b", "m", "n"):
        raise ValidationError(f"These data have no {kind!r} to draw.")
    if axes is not None and not isinstance(axes, Sequence):
        axes = list(np.ravel(axes))
    if not after.is_line:
        return [_plot_points(before, after, axes and axes[0])]
    if axes is None:
        import matplotlib.pyplot as plt

        _, axes = plt.subplots(
            2, 1, figsize=(10, 6.4), layout="constrained"
        )
    if len(axes) < 2:
        raise ValidationError("A line needs two axes: `axes`.")
    return _plot_lines(before, after, kind, list(axes)[:2])


def _plot_points(before: Work, after: Work, ax: Any) -> Any:
    ax = new_axes(ax, (8, 4.8))
    x = "ab2" if after.kind == "sounding" else "station"
    old = before.table.sort_values(x)
    new = after.table.sort_values(x)
    use = new["use"].astype(bool)
    for rows, color, width, label in (
        (old, _OLD, 1.4, "Before"),
        (new[use], data_color(), 2, "After"),
    ):
        # Each MN of a sounding has its own curve.
        groups = [rows]
        if x == "ab2":
            parts = rows.groupby("mn2", dropna=False)
            groups = [part for _, part in parts]
        for i, part in enumerate(groups):
            ax.plot(
                part[x],
                part["resistivity"],
                color=color,
                marker="o",
                markersize=4.5,
                linewidth=width,
                label="_" if i else label,
            )
    if not use.all():
        ax.plot(
            new[x][~use],
            _as_measured(old, new[~use], x),
            linestyle="none",
            marker="x",
            markersize=8,
            markeredgewidth=2,
            color=MARK,
            label="Rejected",
        )
    values = np.append(old["resistivity"], new["resistivity"])
    values = values[values > 0]
    if values.size:
        fit_log_axis(ax.yaxis, values)
    ax.set_xlabel("AB/2 (m)" if x == "ab2" else "Station (m)")
    ax.set_ylabel("Apparent resistivity (ohm.m)")
    name = "Sounding" if x == "ab2" else "Profile"
    if x == "ab2" and (old[x] > 0).any():
        fit_log_axis(ax.xaxis, old[x][old[x] > 0])
    tidy(
        ax,
        f"{name}: {int(use.sum())} measurements",
        full=True,
        look=False,
    )
    return style_axes(ax) if x == "ab2" else plain_axes(ax)


def _as_measured(old: Any, lost: Any, x: str) -> np.ndarray:
    """Return the first value of rejected rows, on the first curve.

    A later step, such as a scale, also changes the rejected rows.
    """
    keys = [x, "mn2"] if x == "ab2" else [x]
    first = old.drop_duplicates(keys, keep=False)
    found = lost[keys].merge(
        first[[*keys, "resistivity"]], on=keys, how="left"
    )
    value = found["resistivity"].to_numpy()
    own = lost["resistivity"].to_numpy()
    return np.where(np.isnan(value), own, value)


def _plot_lines(
    before: Work, after: Work, kind: str, axes: list[Any]
) -> list[Any]:
    from ..plotting import section_levels

    values = after.table[kind].to_numpy()[after.use]
    log = kind not in ("phase", "chargeability")
    log = log and (values > 0).all()
    levels = section_levels(
        -values if kind == "phase" else values, log=log
    )
    for ax, work, title in zip(
        axes, (before, after), ("Before", "After"), strict=True
    ):
        if kind not in work.table:
            # A step gave these values, so there is no "before".
            ax.set_title(f"{title}: no such values yet", loc="left")
            continue
        survey = work.survey()
        shown = work.use
        if kind != "phase" and log:
            shown = shown & (work.table[kind] > 0).to_numpy()
        survey.select(shown).plot(
            kind, ax, style="points", levels=levels
        )
        ax.set_title(
            f"{title}: {int(work.use.sum())} measurements", loc="left"
        )
        lost = ~work.use
        if lost.any():
            place = survey.pseudo_position()[lost]
            ax.plot(
                place["x"],
                -place["depth"],
                linestyle="none",
                marker="x",
                markersize=5,
                color=MARK,
                label="Rejected",
            )
    if kind in before.table:
        axes[1].set_xlim(axes[0].get_xlim())
        axes[1].set_ylim(axes[0].get_ylim())
    else:
        axes[0].set_xlim(axes[1].get_xlim())
        axes[0].set_ylim(axes[1].get_ylim())
    return axes
