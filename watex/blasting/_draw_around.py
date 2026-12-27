"""Map of a quarry and of what is around it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..exceptions import ValidationError
from ..plotting import new_axes, tidy

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._around import BlastSurroundings

_STATUS = {
    "too close": "#c92a2a",
    "not sure": "#f08c00",
    "far enough": "#2b8a3e",
}
_TO_DO = {
    "empty": ("#c92a2a", "Nobody in it"),
    "close": ("#f08c00", "Close and guard"),
    "check": ("#7048e8", "Check"),
    "": ("#2b8a3e", "Outside"),
}
_LINES = {
    "road": ("#7a5c3e", 1.4),
    "path": ("#b59f86", 0.7),
    "railway": ("#333333", 1.4),
    "water": ("#1c7ed6", 1.4),
    "power line": ("#845ef7", 0.9),
    "protected area": ("#2f9e44", 1.2),
}


def draw_around(
    near: BlastSurroundings,
    background: str | None,
    around: float | None,
    ax: Axes | None,
    *,
    to_do: np.ndarray | None = None,
) -> Axes:
    """Draw the quarry and the places around it.

    The colors say if a place is far enough for the rules. With
    ``to_do``, one word for each place, they say what to do before a
    blast, and the distance of the rules is not drawn.
    """
    from matplotlib.collections import LineCollection, PolyCollection

    rules, table = near.rules_, near._table
    if around is None:
        around = 1.3 * max(rules.house_distance, 300.0)
    corners = near._corners
    low, high = (
        corners.min(axis=0) - around,
        corners.max(axis=0) + around,
    )
    limits = (low[0], high[0], low[1], high[1])
    picture = _load_picture(near, background, limits)
    wide = (high[0] - low[0]) / (high[1] - low[1])
    ax = new_axes(ax, (7.6, float(np.clip(7 / wide, 4, 9))))
    if picture is not None:
        ax.imshow(picture, extent=limits, zorder=0)
    credits = [near._credit] if near._credit else []
    if background is not None:
        from ..plotting._background import find_background

        credits.append(find_background(background, None).credit)

    if to_do is None:
        words = table["status"]
        marks = {s: (c, s.capitalize()) for s, c in _STATUS.items()}
    else:
        words, marks = to_do, _TO_DO
    shown = set()
    for kind, (color, width) in _LINES.items():
        some = table[table["kind"] == kind]
        parts = [p for o in some["outline"] for p in o if len(p) > 1]
        if parts:
            ax.add_collection(
                LineCollection(
                    parts, colors=color, linewidths=width, zorder=2
                )
            )
        if parts and _is_seen(parts, low, high):
            shown.add(kind)
    for word, (color, _) in marks.items():
        chosen = table[words == word]
        if word == "close":
            _draw_ways(ax, chosen, color)
        some = chosen[chosen["kind"] == "building"]
        parts = [p for o in some["outline"] for p in o if len(p) > 2]
        ax.add_collection(
            PolyCollection(
                parts,
                facecolors=color,
                edgecolors=color,
                lw=1,
                zorder=4,
            )
        )
        for kinds, marker in (
            (["building"], "s"),
            (["water point", "sacred place"], "D"),
        ):
            # A house is too small on a wide map without a mark.
            spots = [
                p.mean(axis=0)
                for o in chosen.loc[
                    chosen["kind"].isin(kinds), "outline"
                ]
                for p in o
            ]
            if spots:
                ax.plot(
                    *np.transpose(spots),
                    marker,
                    color=color,
                    mec="white",
                    mew=0.4,
                    ms=5 if marker == "s" else 7,
                    zorder=5,
                )
    if to_do is None:
        _draw_ground(near, ax)
    ax.plot(*corners.T, color="black", lw=1.8, zorder=6)
    ring = to_do is None and rules.house_distance > 0
    if ring:
        draw_ring(ax, corners, limits, rules.house_distance)
    ax.set_xlim(limits[:2])
    ax.set_ylim(limits[2:])
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(style="plain", useOffset=False)
    if credits:
        ax.text(
            *(1, 1.01),
            "\n".join(credits),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6,
            color="#666666",
        )
    _write_legend(ax, near, shown, ring, marks.values())
    tidy(ax, "", below=None)
    if picture is not None:
        ax.grid(False)
    return ax


def _is_seen(parts, low, high) -> bool:
    return any(
        ((p.min(axis=0) < high) & (p.max(axis=0) > low)).all()
        for p in parts
    )


def _load_picture(near, background, limits):
    if background is None:
        return None
    from ..plotting._background import find_background, load_background

    if near._crs is None:
        raise ValidationError(
            "A background needs the coordinate system. Read the "
            "places with load_places, or set places.attrs['crs']."
        )
    return load_background(
        find_background(background, None), limits, near._crs
    )


def _draw_ways(ax: Axes, table, color: str) -> None:
    """Draw the roads to close, also those known by one point."""
    for part in (p for o in table["outline"] for p in o):
        marker = "o" if len(part) == 1 else ""
        ax.plot(*part.T, marker, ls="-", color=color, lw=3, zorder=3)


def _draw_ground(near: BlastSurroundings, ax: Axes) -> None:
    ground = near.ground_
    for status, color in _STATUS.items():
        some = ground[ground["status"] == status]
        ax.scatter(
            some["easting"],
            some["northing"],
            marker="s",
            s=4,
            color=color,
            alpha=0.45,
            lw=0,
            zorder=3,
        )


def draw_ring(ax, corners, limits, distance, color="#c92a2a") -> None:
    """Draw the line at a distance of the quarry."""
    from ._shapes import measure

    x = np.linspace(limits[0], limits[1], 160)
    y = np.linspace(limits[2], limits[3], 160)
    grid = np.column_stack([v.ravel() for v in np.meshgrid(x, y)])
    away, _ = measure(
        corners, [[g[None]] for g in grid], ["point"] * len(grid)
    )
    ax.contour(
        x,
        y,
        away.reshape(len(y), len(x)),
        levels=[distance],
        colors=color,
        linestyles="--",
        linewidths=1.4,
        zorder=6,
    )


def _write_legend(
    ax: Axes, near: BlastSurroundings, shown, ring: bool, marks
) -> None:
    """Name the colors: `tidy` makes the legend from these labels."""
    ax.plot([], [], color="black", lw=1.8, label="Quarry")
    if ring:
        name = f"{near.rules_.house_distance:g} m around"
        ax.plot([], [], "--", color="#c92a2a", label=name)
    for color, label in marks:
        ax.plot([], [], "s", color=color, label=label)
    for kind, (color, width) in _LINES.items():
        if kind in shown:
            name = kind.capitalize()
            ax.plot([], [], color=color, lw=width, label=name)
