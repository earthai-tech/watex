from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
)

from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import (
    POSITIVE,
    YES_NO,
    StrOptions,
    validate_params,
)
from ..exceptions import SurveyError, ValidationError
from ..plotting import draw_scale, section_colors, section_levels
from ..utils.validation import find_columns, normalize_name
from ._block import UNITS, GroundBlock
from ._build import (
    _find_ground,
    _pair,
    _read_line,
    _read_places,
    make_block,
)
from ._scene import (
    Eye,
    Label,
    Panel,
    Scene,
    Stroke,
    bar_length,
    best_view,
    limits,
    paint,
    put,
    visible,
)
from ._site import PARTS, add_storeys, has_volume
from ._spread import ALIGN, FRAMES, Spread, add_box, choose_height

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_INK = "#222222"
_CROSSING = "#f5c400"
_CORNER = "#d6336c"
# Marks are read against all the colors of the sections.
_MARKS = ("#111111", "#e64980", "#ffffff", "#7048e8", "#0b7285")
_WIDE, _TALL = 700, 220
# The color of a rock, by a part of its name in English or French.
_ROCKS = {
    ("fill", "remblai"): "#6b6b6b",
    ("soil", "terre"): "#5c4433",
    ("clay", "argil"): "#a9815a",
    ("silt", "limon"): "#c9ad84",
    ("gravel", "gravier"): "#e3b778",
    ("sand", "sable"): "#f3dfa2",
    ("laterit", "cuirasse"): "#a8492a",
    ("weather", "alter", "saprol"): "#d8cbb6",
    ("fractur", "fissur"): "#8d9aa5",
    ("granit",): "#b9b9b9",
    ("schist", "shale"): "#75806f",
    ("limestone", "calcaire"): "#e9e4d2",
    ("rock", "roche", "socle", "bedrock"): "#9a9a9a",
}
_OTHERS = ("#c7d3c0", "#b7a8bf", "#a7bfcb", "#d9b8b0", "#cfcf9f")
_NO_ROCK = "#f4f4f4"


class _Wall(NamedTuple):
    """A section, on a regular grid, and its place on the map."""

    x: NDArray
    place: NDArray
    elevation: NDArray
    bottom: float
    values: dict[str, NDArray]


class _Layout(NamedTuple):
    """How the sections of a fence are placed and framed."""

    spacing: float | str | None = None
    align: str = "map"
    depth: float | None = None
    flat: bool = False
    frame: str = "ruler"


class View3D:
    """Sections of several lines, in three dimensions.

    The lines stand at their places on the map, as a fence. They can
    also be cut at some depths, as maps one over the other. Turn the
    figure with the mouse, and save it as a picture or as one web
    page that anyone can turn.

    Parameters
    ----------
    lines : mapping or GroundBlock
        For each name, a fitted :class:`~watex.ERT` or
        :class:`~watex.IP` and its path: ``(ert, path)``, as in
        :func:`~watex.make_block`. The path has the points (easting,
        northing) from the first electrode to the last one (m). A
        block is accepted too.
    boreholes : DataFrame, optional
        One row for each layer: ``name``, ``easting``, ``northing``,
        ``top`` and ``bottom`` (m), and ``rock``.
    marks : mapping, optional
        What you want to show on the sections, such as a fault or the
        top of the rock: ``{"Fault": {"L1": [(60, 0), (72, 25)]}}``.
        Each point has the distance on the line and the depth (m).
        One point gives a vertical line down to its depth.
    fractures : mapping of str to mapping, optional
        For each fracture, its place on some lines: a distance (m),
        or points with the distance and the depth. It is drawn on the
        sections, and joined from one line to the next.
    plan : mapping, optional
        What is on the ground, such as a road or a house: for each
        name, its points (easting, northing). An area ends where it
        starts.
    topography : DataFrame, optional
        ``easting``, ``northing`` and ``elevation`` of points of the
        ground (m). By default, that of the lines.
    name : str, default="resistivity"
        ``"resistivity"``, ``"chargeability"`` or ``"phase"``. The
        phase is drawn as minus the phase, as in the sections of
        :class:`~watex.IP`.
    levels : array-like, optional
        Limits between the colors.
    rock_colors : mapping, optional
        A color for each rock. Usual rocks have one by default.
    height : float, optional
        How many times the heights are larger than the distances. By
        default, WATex chooses it and writes it on the figure.

    Attributes
    ----------
    crossings : DataFrame
        Where two lines cross: ``line``, ``other``, the distance on
        each, ``easting`` and ``northing`` (m).
    log : list of str
        What WATex decided, and what to check.

    See Also
    --------
    make_block : The volume between the lines.
    TargetBodies : Find rock, water or ore in it.

    Examples
    --------
    >>> import numpy as np
    >>> import watex as wx
    >>> plan = wx.make_survey(n_electrodes=16, spacing=5)
    >>> mesh = wx.Mesh2D.from_survey(plan)
    >>> rock = mesh.box(depth=(6, np.inf))
    >>> line = wx.Ground2D(mesh, np.where(rock, 900, 90)).simulate(
    ...     plan, random_state=0
    ... )
    >>> ert = wx.ERT().fit(line)
    >>> view = wx.View3D(
    ...     {
    ...         "L1": (ert, [(0, 0), (75, 0)]),
    ...         "L2": (ert, [(30, -40), (30, 35)]),
    ...     }
    ... )
    >>> view
    View3D(2 lines, 1 crossing, 0 boreholes)
    >>> view.crossings[["line", "x", "other", "other_x"]]
      line     x other  other_x
    0   L1  30.0    L2     40.0
    >>> ax = view.plot()
    """

    @validate_params(
        {
            "name": [StrOptions(UNITS)],
            "height": [*POSITIVE, None],
        }
    )
    def __init__(
        self,
        lines: Mapping[str, tuple[Any, ArrayLike]] | GroundBlock,
        *,
        boreholes: pd.DataFrame | None = None,
        marks: Mapping[str, Mapping[str, ArrayLike]] | None = None,
        fractures: Mapping[str, Mapping[str, Any]] | None = None,
        plan: Mapping[str, ArrayLike] | None = None,
        topography: pd.DataFrame | None = None,
        name: str = "resistivity",
        levels: ArrayLike | None = None,
        rock_colors: Mapping[str, str] | None = None,
        height: float | None = None,
    ) -> None:
        self.name, self.height = name, height
        self.log: list[str] = []
        self._lines, self._topography = lines, topography
        self._block = lines if isinstance(lines, GroundBlock) else None
        if self._block is None:
            self._read_lines(lines, topography)
        else:
            self._read_block(self._block, topography)
        lacking = [
            n for n, w in self._walls.items() if name not in w.values
        ]
        if lacking:
            raise ValidationError(
                f"Line {lacking[0]!r} has no {name}. An ERT gives "
                "the resistivity, and an IP also the chargeability "
                "or the phase."
            )
        if levels is None:
            shown = [
                w.values[name].ravel() for w in self._walls.values()
            ]
            levels = section_levels(
                np.concatenate(shown), log=name == "resistivity"
            )
        self.levels = np.asarray(levels, dtype=float)
        self.crossings = _find_crossings(self._walls)
        self._holes = _read_holes(boreholes)
        self._rocks = _choose_colors(self._holes, rock_colors)
        self._marks = self._read_marks(marks)
        self._fractures = self._read_fractures(fractures)
        self._plan = {
            str(n): _read_places(str(n), p)
            for n, p in (plan or {}).items()
        }
        self._scenes: dict[Any, Scene] = {}
        self._turns: dict[Any, tuple[float, float]] = {}

    def __repr__(self) -> str:
        counts = (
            (len(self._walls), "line"),
            (len(self.crossings), "crossing"),
            (len(self._holes), "borehole"),
        )
        texts = [f"{n} {w}{'' if n == 1 else 's'}" for n, w in counts]
        return f"View3D({', '.join(texts)})"

    @property
    def lines(self) -> list[str]:
        """The names of the lines."""
        return list(self._walls)

    @property
    def block(self) -> GroundBlock:
        """The volume between the lines, for the maps at depths."""
        if self._block is None:
            if len(self._walls) < 2:
                raise SurveyError(
                    "Maps at some depths need two lines or more."
                )
            self._block = make_block(
                self._lines, topography=self._topography
            )
            self.log.extend(self._block.log)
        return self._block

    @validate_params(
        {
            "kind": [StrOptions(["fence", "slices", "site"])],
            "distances": YES_NO,
            "spacing": [*POSITIVE, StrOptions(["auto"]), None],
            "align": [StrOptions(ALIGN)],
            "depth": [*POSITIVE, None],
            "flat": YES_NO,
            "frame": [StrOptions(FRAMES)],
        }
    )
    def plot(
        self,
        kind: str = "fence",
        ax: Axes | None = None,
        *,
        lines: Sequence[str] | None = None,
        depths: ArrayLike | None = None,
        parts: Sequence[str] | None = None,
        view: tuple[float, float] | None = None,
        distances: bool = True,
        spacing: float | str | None = None,
        align: str = "map",
        depth: float | None = None,
        flat: bool = False,
        frame: str = "ruler",
    ) -> Axes:
        """Draw the ground, and let the mouse turn it.

        Parameters
        ----------
        kind : {"fence", "slices", "site"}, default="fence"
            The sections at their places, maps at some depths, or the
            whole site: the ground surface, the sections under it, and
            the volume between the lines.
        ax : matplotlib Axes, optional
            Usual axes, not those in 3D. New ones by default.
        lines : sequence of str, optional
            The lines to draw. All by default. Leave out those in
            front, when they hide the others.
        depths : array-like, optional
            Depths of the maps (m). By default, five.
        parts : sequence of str, optional
            What the site has: ``"surface"``, ``"sections"`` and
            ``"volume"``. All by default, but the volume needs lines
            that are not on one straight line.
        view : tuple of float, optional
            Angles of the eye (degrees): over the ground, and around
            it. -90 is from the south, and 0 from the east. By
            default, the view that shows the sections best.
        distances : bool, default=True
            Write the distances on the ground of each line.
        spacing : float or "auto", optional
            Distance to draw between parallel sections (m). By
            default, the true one. ``"auto"`` moves them apart until
            none hides the next one. The figure says it.
        align : {"map", "start", "middle", "end"}, default="map"
            Keep the lines at their places on the map, or put their
            starts, middles or ends side by side.
        depth : float, optional
            Draw the sections down to this depth (m) only.
        flat : bool, default=False
            Leave out the topography: all the lines start at 0, and
            the heights are depths.
        frame : {"ruler", "box", "none"}, default="ruler"
            A ruler with the elevations, a box with the coordinates
            and a scale bar, or nothing. This option and the four
            before are for the fence.

        Returns
        -------
        matplotlib Axes
        """
        layout = _Layout(spacing, align, depth, flat, frame)
        if kind != "fence" and layout != _Layout():
            raise ValidationError(
                "`spacing`, `align`, `depth`, `flat` and `frame` are "
                "for the fence."
            )
        scene, view = self._scene(
            kind, lines, depths, parts, view, layout
        )
        if ax is None:
            tall = 10.5 if kind == "site" else 6.4
            _, ax = plt.subplots(figsize=(10, tall))
            ax.figure.subplots_adjust(
                left=0.03, right=0.97, top=0.97, bottom=1.09 / tall
            )
        drawing = _Drawing(self, scene, ax, distances)
        drawing.draw(view)
        drawing.finish()
        return ax

    def save(
        self,
        path: str | Path,
        kind: str = "fence",
        *,
        title: str = "Sections in 3D",
        dpi: float = 200,
        **options: Any,
    ) -> Path:
        """Save a picture, or a web page that turns with the mouse.

        Parameters
        ----------
        path : str or path-like
            ``.html`` gives one page that works without internet, on
            a computer or a phone. It has the fence, the whole site
            and, with two lines or more, the maps. ``.png``,
            ``.pdf`` and ``.svg`` give a picture.
        kind : {"fence", "slices", "site"}, default="fence"
            What the picture has, or what the page shows first.
        title : str
            Title of the page.
        dpi : float, default=200
            Points per inch of the picture.
        **options
            ``lines``, ``depths``, ``view`` and the other options of
            :meth:`plot`.

        Returns
        -------
        Path
            The file.
        """
        path = Path(path)
        if path.suffix.lower() not in (".html", ".htm"):
            figure = self.plot(kind, **options).figure
            figure.savefig(path, dpi=dpi)
            plt.close(figure)
            return path
        from ._page import write_page

        known = {"lines", "depths", "parts", "view", "distances"}
        known |= set(_Layout._fields)
        if set(options) - known:
            wrong = sorted(set(options) - known)[0]
            raise ValidationError(f"`save` has no option {wrong!r}.")
        kinds = ["fence", "site"]
        if len(self._walls) > 1 or self._block is not None:
            kinds.insert(1, "slices")
        if kind not in kinds:
            raise ValidationError(
                f"`kind` can be {' or '.join(kinds)}, got {kind!r}."
            )
        wanted = [
            options.get(n)
            for n in ("lines", "depths", "parts", "view")
        ]
        layout = _Layout(
            **{n: options[n] for n in _Layout._fields if n in options}
        )
        scenes = [
            self._scene(one, *wanted, layout)
            for one in sorted(kinds, key=lambda k: k != kind)
        ]
        write_page(
            path,
            scenes,
            title=title,
            levels=self.levels,
            label=UNITS[self.name],
            distances=options.get("distances", True),
        )
        return path

    def _turn(self, key: Any, scene: Scene) -> tuple[float, float]:
        if scene.view is not None:
            return scene.view
        if key not in self._turns:
            self._turns[key] = (
                best_view(scene)
                if scene.kind == "fence"
                else (24.0, -60.0)
            )
        return self._turns[key]

    def _scene(
        self,
        kind: str,
        lines: Sequence[str] | None = None,
        depths: ArrayLike | None = None,
        parts: Sequence[str] | None = None,
        view: tuple[float, float] | None = None,
        layout: _Layout | None = None,
    ) -> tuple[Scene, tuple[float, float]]:
        """Return what to draw, and the angles of the eye."""
        lines = [lines] if isinstance(lines, str) else lines
        chosen = tuple(self._walls if lines is None else lines)
        for line in chosen:
            self._check(line)
        if not chosen:
            raise ValidationError("`lines` needs one line or more.")
        if view is not None and np.shape(view) != (2,):
            raise ValidationError(
                "`view` needs two angles, such as (28, -60)."
            )
        if depths is not None:
            depths = np.sort(np.atleast_1d(np.asarray(depths, float)))
            depths = tuple(depths.tolist())
        if kind == "site":
            return self._make_site(chosen, parts, view)
        layout = layout or _Layout()
        key = (kind, chosen, depths, layout)
        if key not in self._scenes:
            self._scenes[key] = (
                self._make_fence(chosen, layout)
                if kind == "fence"
                else self._make_slices(chosen, depths)
            )
        scene = self._scenes[key]
        return scene, view or self._turn(key, scene)

    def _make_site(
        self,
        chosen: tuple[str, ...],
        parts: Sequence[str] | None,
        view: tuple[float, float] | None,
    ) -> tuple[Scene, tuple[float, float]]:
        fence, turn = self._scene("fence", chosen)
        parts = [parts] if isinstance(parts, str) else parts
        wrong = set(parts or ()) - set(PARTS)
        if wrong or (parts is not None and not len(parts)):
            raise ValidationError(
                f"`parts` can have {', '.join(PARTS)}, got {parts!r}."
            )
        # The same angle around as the fence, but from higher.
        view = view or (24.0, turn[1])
        block = None
        if "volume" in (parts or PARTS):
            many = self._block is not None or len(self._walls) > 1
            if many and has_volume(self.block):
                block = self.block
            elif parts is not None:
                raise SurveyError(
                    "The volume needs lines that are not on one "
                    "straight line."
                )
        some = tuple(p for p in PARTS if p in (parts or PARTS))
        # The open corner is the one in front.
        angle = np.radians(view[1])
        front = np.cos(angle) >= 0, np.sin(angle) >= 0
        key = ("site", chosen, some, block is None, front)
        if key not in self._scenes:
            traces = {}
            for name in chosen:
                wall = self._walls[name]
                points = np.column_stack([wall.place, wall.elevation])
                traces[name] = points[:: _WIDE // 100]
            self._scenes[key] = add_storeys(
                fence,
                traces,
                self._ground,
                block,
                *(self.name, self._picture, view[1], some),
            )
        return self._scenes[key], view

    def _check(self, line: str) -> None:
        if line not in self._walls:
            raise ValidationError(
                f"No line is called {line!r}. The lines are: "
                f"{', '.join(self._walls)}."
            )

    # What the user gives.

    def _read_lines(
        self,
        lines: Mapping[str, tuple[Any, ArrayLike]],
        topography: pd.DataFrame | None,
    ) -> None:
        if not isinstance(lines, Mapping) or not lines:
            raise ValidationError(
                "`lines` needs a name for each line, such as "
                "{'L1': (ert, [(0, 0), (155, 0)])}."
            )
        tracks = {
            str(name): _read_line(
                str(name), *_pair(name, item), self.log
            )
            for name, item in lines.items()
        }
        self._ground = _find_ground(tracks, topography)
        self._walls = {}
        for name, track in tracks.items():
            x = np.linspace(track.start, track.end, _WIDE)
            down = (np.arange(_TALL) + 0.5) / _TALL * track.deepest
            place = track.locate(x)
            ground = track.model.survey_.topography
            self._walls[name] = _Wall(
                x,
                place,
                np.interp(x, ground["x"], ground["elevation"])
                if topography is None
                else self._ground(place),
                track.deepest,
                {n: track.read(n, x, down).T for n in track.grids},
            )

    def _read_block(
        self, block: GroundBlock, topography: pd.DataFrame | None
    ) -> None:
        near = distance_transform_edt(
            ~np.isfinite(block.elevation),
            return_distances=False,
            return_indices=True,
        )
        find = RegularGridInterpolator(
            (block.northing, block.easting),
            block.elevation[tuple(near)],
            bounds_error=False,
            fill_value=None,
        )
        low = block.northing[0], block.easting[0]
        high = block.northing[-1], block.easting[-1]
        self._ground = lambda p: find(
            np.clip(np.asarray(p)[:, ::-1], low, high)
        )
        bottom = float(block.depth[-1] + block.cell[1] / 2)
        self._walls = {}
        for name, sheet in block.sheets.items():
            x = np.linspace(sheet.x[0], sheet.x[-1], _WIDE)
            column = np.interp(x, sheet.x, np.arange(len(sheet.x)))
            row = (np.arange(_TALL) + 0.5) / _TALL * len(block.depth)
            self._walls[name] = _Wall(
                x,
                np.column_stack(
                    [
                        np.interp(x, sheet.x, sheet.place[:, i])
                        for i in (0, 1)
                    ]
                ),
                np.interp(x, sheet.x, sheet.elevation),
                bottom,
                {
                    n: _smooth(v.T, row - 0.5, column, n)
                    for n, v in sheet.values.items()
                },
            )
        if topography is not None:
            # It can be known around the block too.
            self._ground = _find_ground({}, topography)
            self._walls = {
                n: w._replace(elevation=self._ground(w.place))
                for n, w in self._walls.items()
            }

    def _read_marks(self, marks: Any) -> dict[str, dict[str, NDArray]]:
        out: dict[str, dict[str, NDArray]] = {}
        for name, places in (marks or {}).items():
            if not isinstance(places, Mapping):
                raise ValidationError(
                    f"Mark {name!r} needs its line, such as "
                    "{'L1': [(60, 0), (72, 25)]}."
                )
            out[str(name)] = {}
            for line, points in places.items():
                self._check(line)
                points = np.atleast_2d(np.asarray(points, float))
                if points.shape[1] != 2:
                    raise ValidationError(
                        f"The points of mark {name!r} need two "
                        "numbers: distance and depth."
                    )
                if len(points) == 1:
                    points = np.array([[points[0, 0], 0], points[0]])
                out[str(name)][line] = points
        return out

    def _read_fractures(self, fractures: Any) -> dict[str, Any]:
        """Read a distance, or points, on each line."""
        out: dict[str, dict[str, NDArray]] = {}
        for name, places in (fractures or {}).items():
            if not isinstance(places, Mapping):
                raise ValidationError(
                    f"Fracture {name!r} needs its lines, such as "
                    "{'L1': 60, 'L2': 72}."
                )
            out[str(name)] = {}
            for line, points in places.items():
                self._check(line)
                points = np.asarray(points, float)
                if points.ndim == 0:
                    points = np.array([[points, 0.0]])
                points = np.atleast_2d(points)
                wall, x = self._walls[line], points[:, 0]
                if (
                    points.shape[1] != 2
                    or not ((x >= wall.x[0]) & (x <= wall.x[-1])).all()
                ):
                    raise ValidationError(
                        f"Fracture {name!r} needs a distance on "
                        f"{line!r}, from {wall.x[0]:g} to "
                        f"{wall.x[-1]:g} m, or points with the "
                        "distance and the depth."
                    )
                out[str(name)][line] = points
        return out

    # What is drawn.

    def _picture(self, values: NDArray) -> NDArray:
        """Return the colors, and nothing where nothing is known."""
        tint, norm = section_colors(self.levels)
        known = np.isfinite(values)
        image = tint(norm(np.where(known, values, 1)), bytes=True)
        image[~known] = (255, 255, 255, 0)
        return image

    def _scale(self, walls: list[_Wall]) -> float:
        if self.height is not None:
            return float(self.height)
        places = np.vstack([w.place for w in walls])
        wide = np.ptp(places, axis=0).max()
        high = max(w.elevation.max() for w in walls)
        low = min((w.elevation - w.bottom).min() for w in walls)
        return float(np.clip(round(0.36 * wide / (high - low)), 1, 10))

    def _make_fence(
        self, lines: tuple[str, ...], layout: _Layout
    ) -> Scene:
        true = {
            n: _cut(self._walls[n], layout.depth, layout.flat)
            for n in lines
        }
        scale = self._scale(list(true.values()))
        box = layout.frame == "box"
        spaced = box or layout.spacing is not None
        if self.height is None and spaced and len(true) > 1:
            wanted = layout.spacing
            wanted = None if wanted == "auto" else wanted
            scale = min(scale, choose_height(true, wanted))
        tall = scale * max(w.bottom for w in true.values())
        spread = Spread(true, layout.spacing, layout.align, tall)
        walls = {
            n: w._replace(place=spread.move(n, w.place))
            for n, w in true.items()
        }
        every = np.vstack([w.place for w in walls.values()])
        size = float(np.ptp(every, axis=0).max())
        lift = 0.004 * size / scale
        panels, strokes, labels, legend = [], [], [], []
        for name, wall in walls.items():
            at = np.unique(np.linspace(0, _WIDE - 1, 90).astype(int))
            top = np.column_stack([wall.place, wall.elevation])[at]
            count = len(at) - 1
            panels.append(
                Panel(
                    name,
                    "wall",
                    self._picture(wall.values[self.name]),
                    top[:-1],
                    np.diff(top, axis=0),
                    np.tile([0.0, 0.0, -wall.bottom], (count, 1)),
                    np.column_stack([at[:-1], at[1:]]) / (_WIDE - 1),
                    np.ones(count),
                    wall.values[self.name][::4, ::6],
                    (wall.x[0], wall.x[-1], 0.0, wall.bottom),
                )
            )
            above = top + [0, 0, lift]
            strokes.append(Stroke(name, above, _INK, 1.6))
            labels.append(
                Label(
                    name,
                    above[[0, -1]] if box else above[[0]],
                    name,
                    "right" if box else "name",
                    10.0,
                    True,
                )
            )
            self._write_distances(wall, name, lift, size, labels)
        if not spread.moved:
            self._add_crossings(walls, lift, strokes, legend)
        self._add_marks(walls, strokes, legend)
        self._add_fractures(
            walls, spread.names, lift, strokes, labels, legend
        )

        def stand(place: NDArray) -> tuple[NDArray, float]:
            """Return a place in the figure, and its ground."""
            ground = 0.0
            if not layout.flat:
                ground = float(self._ground(place[None])[0])
            if spread.moved:
                name = spread.nearest(true, place)
                place = spread.move(name, place)
            return place, ground

        self._add_holes(
            size, scale, stand, panels, strokes, labels, legend
        )
        # A road has no place between lines that were moved.
        plan = {} if spread.moved or layout.flat else self._plan
        for name, points in plan.items():
            path = _densify(points, size / 60)
            z = self._ground(path) + lift
            strokes.append(
                Stroke("Plan", np.column_stack([path, z]), "#6c757d")
            )
            middle = path.mean(axis=0)[None]
            labels.append(
                Label(
                    "Plan",
                    np.column_stack([middle, self._ground(middle)]),
                    name,
                    "middle",
                )
            )
        if layout.frame == "ruler":
            self._add_ruler(walls, labels)
        elif box:
            heights = _reach(walls, self.name)
            add_box(spread, walls, heights, scale, strokes, labels)
        times = (
            "Heights and distances have the same scale"
            if scale == 1
            else f"Heights are drawn {scale:g} times larger"
        )
        spaced = box or spread.moved
        return Scene(
            *("fence", panels, strokes, labels, legend, scale),
            spread.note + times,
            box,
            spread.view
            if spaced and spread.parallel and len(walls) > 1
            else None,
        )

    def _write_distances(
        self,
        wall: _Wall,
        name: str,
        lift: float,
        size: float,
        labels: list[Label],
    ) -> None:
        long = wall.x[-1] - wall.x[0]
        count = int(np.clip(round(9 * long / size), 2, 9))
        ticks = MaxNLocator(count, steps=[1, 2, 5, 10]).tick_values(
            wall.x[0], wall.x[-1]
        )
        for tick in ticks:
            if not wall.x[0] <= tick <= wall.x[-1]:
                continue
            if tick - wall.x[0] < 0.06 * size:
                continue
            i = np.abs(wall.x - tick).argmin()
            place = [*wall.place[i], wall.elevation[i] + lift]
            labels.append(
                Label(name, np.array([place]), f"{tick:g}", "tick", 7)
            )

    def _add_crossings(self, walls, lift, strokes, legend) -> None:
        found = False
        for row in self.crossings.itertuples():
            if row.line not in walls or row.other not in walls:
                continue
            wall = walls[row.line]
            deep = max(
                _known_to(w, x, self.name)
                for w, x in (
                    (wall, row.x),
                    (walls[row.other], row.other_x),
                )
            )
            z = np.interp(row.x, wall.x, wall.elevation)
            strokes.append(
                Stroke(
                    "Crossings",
                    np.array(
                        [
                            [row.easting, row.northing, z + 2 * lift],
                            [row.easting, row.northing, z - deep],
                        ]
                    ),
                    _CROSSING,
                    2.2,
                )
            )
            found = True
        if found:
            legend.append(("Lines cross", _CROSSING, "line"))

    def _add_marks(self, walls, strokes, legend) -> None:
        for i, (name, places) in enumerate(self._marks.items()):
            color = _MARKS[i % len(_MARKS)]
            some = False
            for line, points in places.items():
                if line not in walls:
                    continue
                wall = walls[line]
                every = (wall.x[-1] - wall.x[0]) / 150
                path = _densify(points, every)
                across = np.column_stack(
                    [
                        np.interp(path[:, 0], wall.x, column)
                        for column in (*wall.place.T, wall.elevation)
                    ]
                )
                across[:, 2] -= path[:, 1]
                strokes.append(Stroke(name, across, color, 2.0, True))
                some = True
            if some:
                legend.append((name, color, "dashes"))

    def _add_fractures(
        self, walls, order, lift, strokes, labels, legend
    ) -> None:
        """Draw each fracture on its sections, and between them."""
        found = False
        for name, places in self._fractures.items():
            tops = []
            for line in order:
                if line not in places:
                    continue
                wall, points = walls[line], places[line]
                if len(points) == 1:
                    x = points[0, 0]
                    deep = _known_to(wall, x, self.name)
                    points = np.array([points[0], [x, deep]])
                every = (wall.x[-1] - wall.x[0]) / 150
                path = _densify(points, every)
                path = path[path[:, 1] <= wall.bottom]
                across = np.column_stack(
                    [
                        np.interp(path[:, 0], wall.x, column)
                        for column in (*wall.place.T, wall.elevation)
                    ]
                )
                tops.append(across[0] + [0, 0, 2 * lift])
                across[:, 2] -= path[:, 1]
                strokes.append(
                    Stroke("Fractures", across, _INK, 1.8, True)
                )
            if not tops:
                continue
            found = True
            if len(tops) > 1:
                path = np.array(tops)
                strokes.append(
                    Stroke("Fractures", path, _INK, 1.2, True)
                )
            place = tops[-1][None]
            labels.append(
                Label("Fractures", place, name, "above", 8.0, True)
            )
        if found:
            legend.append(("Fractures", _INK, "dashes"))

    def _add_holes(
        self, size, scale, stand, panels, strokes, labels, legend
    ) -> None:
        radius = 0.008 * size
        turn = np.linspace(0, 2 * np.pi, 13)
        ring = radius * np.column_stack([np.cos(turn), np.sin(turn)])
        light = 0.84 + 0.16 * np.cos(turn[:-1] - np.radians(-100))
        used = []
        for name, hole in self._holes.items():
            place, top = stand(hole.place)
            top += 0.03 * size / scale
            head = 0.03 * size / scale
            bottom = hole.layers["bottom"].max()
            rows = 400
            depth = (np.arange(rows) + 0.5) / rows * (bottom + head)
            depth -= head
            image = np.zeros((rows, 1, 4), dtype=np.uint8)
            image[:] = _bytes(_NO_ROCK)
            image[depth < 0] = _bytes("#ffffff")
            for layer in hole.layers.itertuples():
                inside = (depth >= layer.top) & (depth < layer.bottom)
                image[inside] = _bytes(self._rocks[layer.rock])
                used.append(layer.rock)
                edge = np.abs(depth - layer.top).argmin()
                image[max(edge - 1, 0) : edge + 2] = _bytes(_INK)
            image[-2:] = image[:2] = _bytes(_INK)
            corner = np.column_stack(
                [place + ring[:-1], np.full(12, top)]
            )
            panels.append(
                Panel(
                    "Boreholes",
                    "column",
                    image,
                    corner,
                    np.column_stack(
                        [np.diff(ring, axis=0), 0 * light]
                    ),
                    np.tile([0.0, 0.0, -(bottom + head)], (12, 1)),
                    np.tile([0.0, 1.0], (12, 1)),
                    light,
                )
            )
            labels.append(
                Label(
                    "Boreholes",
                    np.array([[*place, top]]),
                    name,
                    "above",
                    8.5,
                    True,
                )
            )
        for rock in dict.fromkeys(used):
            legend.append((rock, self._rocks[rock], "box"))

    def _add_ruler(self, walls, labels) -> None:
        """Write the elevations at the end that is most to the left."""
        low, high = _reach(walls, self.name)
        ends = [
            [*wall.place[i], wall.elevation[i]]
            for wall in walls.values()
            for i in (0, -1)
        ]
        ends = np.array(ends)
        ticks = MaxNLocator(6, steps=[1, 2, 5, 10]).tick_values(
            low, high
        )
        for tick in ticks[(ticks >= low) & (ticks <= high)]:
            places = np.column_stack(
                [ends[:, :2], np.full(len(ends), tick)]
            )
            labels.append(
                Label("Elevation", places, f"{tick:g} m", "ruler", 7.5)
            )

    def _make_slices(
        self, lines: tuple[str, ...], depths: tuple[float, ...] | None
    ) -> Scene:
        block = self.block
        values = block.values.get(self.name)
        if values is None:
            raise ValidationError(f"The block has no {self.name}.")
        last = float(block.depth[-1])
        if depths is None:
            some = np.linspace(0.08, 0.9, 5) * last
            depths = tuple(np.unique([_simple(d) for d in some]))
        if min(depths) < 0 or max(depths) > last + block.cell[1] / 2:
            raise ValidationError(
                f"`depths` must be between 0 and {last:.3g} m, the "
                "bottom of the block."
            )
        side = block.cell[0]
        x0, y0 = block.easting[0], block.northing[0]
        wide, tall = np.ptp(block.easting), np.ptp(block.northing)
        size = max(wide, tall)
        gap = 0.3 * size
        nx = 420
        ny = max(int(nx * tall / max(wide, side)), 2)
        ny = min(ny, 900)
        column = (np.arange(nx) + 0.5) / nx * wide / side
        row = (np.arange(ny) + 0.5) / ny * tall / side
        if block.reach is not None:
            # Nothing was measured there.
            far = _smooth(block.distance, row, column, "distance")
            far = far > block.reach
        panels, strokes, labels, legend = [], [], [], []
        box = np.array(
            [
                (x0, y0),
                (x0 + wide, y0),
                (x0 + wide, y0 + tall),
                (x0, y0 + tall),
            ]
        )
        ring = np.vstack([box, box[:1]])
        for i, depth in enumerate(depths):
            z = -i * gap
            layer = _at_depth(values, block.depth, depth, self.name)
            fine = _smooth(layer, row, column, self.name)[::-1]
            if block.reach is not None:
                fine = np.where(far[::-1], np.nan, fine)
            name = f"{depth:g} m"
            panels.append(
                Panel(
                    name,
                    "map",
                    self._picture(fine),
                    np.array([[x0, y0 + tall, z]]),
                    np.array([[wide, 0.0, 0.0]]),
                    np.array([[0.0, -tall, 0.0]]),
                    np.array([[0.0, 1.0]]),
                    np.ones(1),
                    fine[::4, ::4],
                    (x0, x0 + wide, y0 + tall, y0),
                )
            )
            level = np.full((5, 1), z)
            strokes.append(
                Stroke(name, np.hstack([ring, level]), "#868e96", 0.8)
            )
            labels.append(
                Label(
                    name,
                    np.hstack([box, level[:4]]),
                    f"Depth {name}",
                    "level",
                    9.0,
                    True,
                )
            )
            up = 0.002 * size
            for line in lines:
                place = self._walls[line].place[:: _WIDE // 50]
                path = np.column_stack(
                    [place, np.full(len(place), z + up)]
                )
                strokes.append(Stroke("Lines", path, _INK, 0.8))
                if i == 0:
                    labels.append(
                        Label("Lines", path[[0]], line, "above", 8.5)
                    )
        lowest = -(len(depths) - 1) * gap
        for corner in box:
            strokes.append(
                Stroke(
                    "Corners",
                    np.array([[*corner, 0.0], [*corner, lowest]]),
                    _CORNER,
                    1.4,
                )
            )
        order = np.arange(len(depths))
        for name, hole in self._holes.items():
            bottom = hole.layers["bottom"].max()
            end = -gap * np.interp(bottom, depths, order)
            strokes.append(
                Stroke(
                    "Boreholes",
                    np.array(
                        [
                            [*hole.place, 0.12 * gap],
                            [*hole.place, end],
                        ]
                    ),
                    "#111111",
                    2.2,
                )
            )
            labels.append(
                Label(
                    "Boreholes",
                    np.array([[*hole.place, 0.12 * gap]]),
                    name,
                    "above",
                    8.5,
                    True,
                )
            )
        for axis, long in ((0, wide), (1, tall)):
            ticks = MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(
                0, long
            )
            for tick in ticks[(ticks > 0) & (ticks <= long)]:
                place = np.array([x0, y0, lowest])
                place[axis] += tick
                text = f"{tick:g}"
                labels.append(
                    Label("Corners", place[None], text, "below", 7)
                )
        return Scene(
            "slices",
            panels,
            strokes,
            labels,
            legend,
            1.0,
            "Maps at some depths. The space between them is not to "
            "scale",
        )


class _Hole(NamedTuple):
    place: NDArray
    layers: pd.DataFrame


class _Drawing:
    """A scene on usual axes, which the mouse turns."""

    def __init__(
        self, owner: View3D, scene: Scene, ax: Axes, distances: bool
    ) -> None:
        self.owner, self.scene, self.ax = owner, scene, ax
        self.distances = distances
        self.drawn: list[Any] = []
        self.held: tuple[float, float, float, float] | None = None
        self.zoomed: tuple[float, float, float, float] | None = None
        #: Whether the mouse chose the angles.
        self.turned = False
        # The axes keep the drawing, or the mouse would lose it.
        ax._watex_view = self
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_axis_off()
        connect = ax.figure.canvas.mpl_connect
        connect("button_press_event", self._press)
        connect("motion_notify_event", self._move)
        connect("button_release_event", self._release)
        connect("scroll_event", self._scroll)

    def _frame(self, eye: Eye) -> tuple[float, float, float, float]:
        x0, x1, y0, y1 = limits(self.scene, eye)
        box = self.ax.get_position()
        inches = self.ax.figure.get_size_inches()
        ratio = (inches[1] * box.height) / (inches[0] * box.width)
        # Room for the names and the elevations around.
        wide = 1.14 * max(x1 - x0, (y1 - y0) / ratio)
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        return (
            x - wide / 2,
            x + wide / 2,
            y - wide * ratio / 2,
            y + wide * ratio / 2,
        )

    def draw(
        self,
        view: tuple[float, float],
        *,
        fast: bool = False,
    ) -> None:
        for artist in self.drawn:
            artist.remove()
        self.view = view
        ax, scene, eye = self.ax, self.scene, Eye(self.scene, view)
        frame = self.zoomed or self._frame(eye)
        self.frame = frame
        ax.set(xlim=frame[:2], ylim=frame[2:])
        found = paint(scene, eye, frame, 640 if fast else 2400)
        self.drawn = [
            ax.imshow(found.colors, extent=frame, zorder=1),
        ]
        ax.set_aspect("equal", adjustable="datalim")
        for stroke in scene.strokes:
            parts = visible(stroke.points, eye, found, frame)
            some = LineCollection(
                parts,
                colors=stroke.color,
                linewidths=stroke.width,
                linestyles="--" if stroke.dashed else "-",
                zorder=2,
            )
            if stroke.color == "#ffffff":
                some.set_path_effects(_halo(_INK, 3.0))
            self.drawn.append(ax.add_collection(some, autolim=False))
        self._write_labels(eye)
        self._compass(eye)
        if scene.bar:
            self._draw_bar()

    def _write_labels(self, eye: Eye) -> None:
        """Write the texts, the important ones first.

        A text that would cover another one is left out.
        """
        points = 72 * self.ax.figure.get_size_inches()[0]
        points *= self.ax.get_position().width
        points /= self.frame[1] - self.frame[0]
        order = sorted(self.scene.labels, key=lambda a: not a.bold)
        taken: list[tuple[float, float, float, float]] = []
        ruler = []
        for label in order:
            if label.side == "tick" and not self.distances:
                continue
            found = put(label, eye)
            if found is None:
                continue
            (x, y), way = found
            shift, ha, va = _SIDES[label.side]
            if way.any():
                far = 13 if label.side == "axis" else 34
                shift = tuple(far * way)
            if label.side == "ruler":
                # Beside the line, or it would cover its name.
                x -= 12 / points
                ruler.append((x, y))
            wide = 0.6 * label.size * len(label.text) + 2
            left = x * points + shift[0]
            left -= {"left": 0, "center": wide / 2, "right": wide}[ha]
            low = y * points + shift[1]
            low -= {"bottom": 0, "center": 0.5, "top": 1}[
                va
            ] * label.size
            box = (left, low, left + wide, low + label.size)
            if any(
                box[0] < b[2]
                and b[0] < box[2]
                and box[1] < b[3]
                and b[1] < box[3]
                for b in taken
            ):
                continue
            taken.append(box)
            self.drawn.append(
                self.ax.annotate(
                    label.text,
                    (x, y),
                    xytext=shift,
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=label.size,
                    weight="bold" if label.bold else "normal",
                    color=_INK,
                    path_effects=_halo("white", 2.0),
                    zorder=5,
                    annotation_clip=False,
                )
            )
        if ruler:
            self.drawn += self.ax.plot(
                *zip(*ruler, strict=True),
                color="#868e96",
                linewidth=0.9,
                marker="_",
                markersize=6,
                zorder=0,
            )

    def _draw_bar(self) -> None:
        """Draw a length, which is true from left to right."""
        left, right, bottom, _ = self.frame
        wide = right - left
        long = bar_length(wide)
        x, y = right - 0.13 * wide - long, bottom + 0.035 * wide
        for i, color in enumerate((_INK, "white")):
            part = Rectangle(
                (x + i * long / 2, y),
                long / 2,
                0.007 * wide,
                facecolor=color,
                edgecolor=_INK,
                linewidth=0.8,
                zorder=6,
            )
            self.drawn.append(self.ax.add_patch(part))
        for part in (0, 0.5, 1):
            unit = " m" if part == 1 else ""
            self.drawn.append(
                self.ax.annotate(
                    f"{part * long:g}{unit}",
                    (x + part * long, y),
                    xytext=(0, -3),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=7.5,
                    color=_INK,
                    zorder=6,
                )
            )

    def _compass(self, eye: Eye) -> None:
        for text, way in (("N", (0, 1, 0)), ("E", (1, 0, 0))):
            x, y = eye.point(np.array(way, dtype=float))[:2]
            for tip in (26, 34):
                self.drawn.append(
                    self.ax.annotate(
                        "" if tip == 26 else text,
                        (0.95, 0.09),
                        xycoords="axes fraction",
                        xytext=(tip * x, tip * y),
                        textcoords="offset points",
                        ha="center",
                        va="center",
                        weight="bold" if text == "N" else "normal",
                        fontsize=9,
                        color=_INK if text == "N" else "#868e96",
                        arrowprops={
                            "arrowstyle": "<-",
                            "color": _INK
                            if text == "N"
                            else "#adb5bd",
                            "shrinkA": 0,
                            "shrinkB": 0,
                        }
                        if tip == 26
                        else None,
                        zorder=6,
                    )
                )

    def finish(self) -> None:
        """Add what does not turn: the colors and the names."""
        ax, scene = self.ax, self.scene
        draw_scale(ax, self.owner.levels, UNITS[self.owner.name])
        ax.text(
            1,
            -0.02,
            scene.note,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            color="#495057",
        )
        handles = []
        for text, color, shape in scene.legend:
            if shape == "box":
                handle = Patch(
                    facecolor=color, edgecolor=_INK, linewidth=0.6
                )
            else:
                handle = Line2D(
                    [],
                    [],
                    color=color,
                    linewidth=2,
                    linestyle="--" if shape == "dashes" else "-",
                )
                if color == "#ffffff":
                    handle.set_path_effects(_halo(_INK, 3.0))
            handle.set_label(text)
            handles.append(handle)
        if handles:
            ax.legend(
                handles=handles,
                loc="upper left",
                fontsize=8,
                frameon=True,
                framealpha=0.85,
                edgecolor="none",
            )

    def read(self, x: float, y: float) -> str:
        """Return the value under the mouse, in words."""
        eye = Eye(self.scene, self.view)
        best, text = -np.inf, ""
        for panel in self.scene.panels:
            if panel.values is None:
                continue
            start = eye.place(panel.corner)
            a, b = eye.point(panel.across), eye.point(panel.down)
            area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            area = np.where(np.abs(area) < 1e-9, np.nan, area)
            dx, dy = x - start[:, 0], y - start[:, 1]
            s = (dx * b[:, 1] - dy * b[:, 0]) / area
            t = (dy * a[:, 0] - dx * a[:, 1]) / area
            near = start[:, 2] + s * a[:, 2] + t * b[:, 2]
            for i in np.flatnonzero(
                (abs(s - 0.5) <= 0.5) & (abs(t - 0.5) <= 0.5)
            ):
                u = panel.span[i] @ [1 - s[i], s[i]]
                rows, columns = panel.values.shape
                value = panel.values[
                    min(int(t[i] * rows), rows - 1),
                    min(int(u * columns), columns - 1),
                ]
                if near[i] <= best or not np.isfinite(value):
                    continue
                best = near[i]
                x0, x1, y0, y1 = panel.limits
                one, two = x0 + u * (x1 - x0), y0 + t[i] * (y1 - y0)
                text = (
                    f"{panel.group}, {one:.0f} m, depth {two:.1f} m"
                    if panel.kind == "wall"
                    else f"Depth {panel.group}, easting {one:.0f} m, "
                    f"northing {two:.0f} m"
                )
                title, unit = UNITS[self.owner.name][:-1].split(" (")
                text += f": {title.lower()} {value:.3g} {unit}"
        return text

    def _busy(self) -> bool:
        """Say if the toolbar uses the mouse for something else."""
        bar = getattr(self.ax.figure.canvas, "toolbar", None)
        return bool(getattr(bar, "mode", ""))

    def _press(self, event: Any) -> None:
        if event.inaxes is self.ax and event.button == 1:
            if self._busy():
                return
            self.held = (event.x, event.y, *self.view)
            now = (*self.ax.get_xlim(), *self.ax.get_ylim())
            if not np.allclose(now, self.frame, rtol=1e-3):
                # The toolbar changed what is seen.
                self.zoomed = now

    def _move(self, event: Any) -> None:
        if self.held is None:
            return
        x, y, up, around = self.held
        up = float(np.clip(up - 0.4 * (event.y - y), 0, 90))
        around = around - 0.4 * (event.x - x)
        around = (around + 180) % 360 - 180
        self.turned = True
        self.draw((up, around), fast=True)
        self.ax.figure.canvas.draw_idle()

    def _release(self, event: Any) -> None:
        if self.held is not None:
            self.held = None
            self.draw(self.view)
            self.ax.figure.canvas.draw_idle()

    def _scroll(self, event: Any) -> None:
        """Show more or less around the mouse."""
        if event.inaxes is not self.ax:
            return
        part = 0.85 if event.button == "up" else 1 / 0.85
        left, right, bottom, top = self.frame
        x, y = event.xdata, event.ydata
        self.zoomed = (
            x + (left - x) * part,
            x + (right - x) * part,
            y + (bottom - y) * part,
            y + (top - y) * part,
        )
        self.draw(self.view)
        self.ax.figure.canvas.draw_idle()


# The move of a text from its place, in points, and how it stands.
_SIDES = {
    "above": ((0, 4), "center", "bottom"),
    "name": ((0, 7), "center", "bottom"),
    "tick": ((0, 3), "center", "bottom"),
    "below": ((-3, -4), "center", "top"),
    "ruler": ((-7, 0), "right", "center"),
    "level": ((-7, 0), "right", "center"),
    "middle": ((0, 0), "center", "center"),
    # The sides of the names and numbers around a box.
    "right": ((6, 4), "left", "bottom"),
    "height": ((-7, 0), "right", "center"),
    "axis": ((0, 0), "center", "center"),
    "title": ((0, 0), "center", "center"),
}


def _halo(color: str, width: float) -> list[Any]:
    return [
        patheffects.Stroke(linewidth=width, foreground=color),
        patheffects.Normal(),
    ]


def _cut(wall: _Wall, depth: float | None, flat: bool) -> _Wall:
    """Keep the top of a section, and leave out its topography."""
    if flat:
        wall = wall._replace(elevation=np.zeros_like(wall.elevation))
    if depth is None or depth >= wall.bottom:
        return wall
    # The same number of rows, over a smaller depth.
    row = (np.arange(_TALL) + 0.5) * depth / wall.bottom
    row = row.astype(int)
    values = {n: v[row] for n, v in wall.values.items()}
    return wall._replace(bottom=float(depth), values=values)


def _reach(
    walls: Mapping[str, _Wall], name: str
) -> tuple[float, float]:
    """Return the lowest and the highest places of the sections."""
    low, high = np.inf, -np.inf
    for wall in walls.values():
        known = np.isfinite(wall.values[name])
        last = _TALL - known[::-1].argmax(axis=0)
        deep = np.where(known.any(axis=0), last, 0) / _TALL
        under = wall.elevation - wall.bottom * deep
        low = min(low, float(under.min()))
        high = max(high, float(wall.elevation.max()))
    return low, high


def _known_to(wall: _Wall, x: float, name: str) -> float:
    """Return the depth where a section ends, at a distance."""
    known = np.isfinite(wall.values[name])
    column = known[:, np.abs(wall.x - x).argmin()]
    if not column.any():
        return 0.0
    last = np.flatnonzero(column)[-1] + 1
    return wall.bottom * last / len(column)


def _bytes(color: str) -> list[int]:
    return [round(255 * c) for c in mcolors.to_rgba(color)]


def _simple(depth: float) -> float:
    """Return a depth that is easy to read."""
    step = 0.5 if depth < 5 else 1 if depth < 20 else 5
    return max(step, step * round(depth / step))


def _densify(points: NDArray, step: float) -> NDArray:
    """Add points on the straight parts of a line."""
    parts = [points[:1]]
    for a, b in itertools.pairwise(points):
        count = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        part = np.arange(1, count + 1)[:, None] / count
        parts.append(a + part * (b - a))
    return np.vstack(parts)


def _smooth(
    values: NDArray, row: NDArray, column: NDArray, name: str
) -> NDArray:
    """Return values between the cells, and NaN outside of them."""
    known = np.isfinite(values)
    if not known.any():
        return np.full((len(row), len(column)), np.nan)
    near = distance_transform_edt(
        ~known, return_distances=False, return_indices=True
    )
    whole = values[tuple(near)]
    if name == "resistivity":
        whole = np.log(whole)
    places = np.stack(np.meshgrid(row, column, indexing="ij"))
    out = map_coordinates(whole, places, order=1, mode="nearest")
    # The steps of the cells at the limit are not in the ground.
    known = gaussian_filter(known.astype(float), 0.8, mode="nearest")
    cover = map_coordinates(known, places, order=1, mode="nearest")
    out = np.exp(out) if name == "resistivity" else out
    return np.where(cover >= 0.5, out, np.nan)


def _at_depth(
    values: NDArray, depths: NDArray, depth: float, name: str
) -> NDArray:
    """Return the map at a depth, between two layers of cells."""
    place = np.interp(depth, depths, np.arange(len(depths)))
    low = int(place)
    high = min(low + 1, len(depths) - 1)
    part = place - low
    one, two = values[low], values[high]
    if name == "resistivity":
        return np.exp((1 - part) * np.log(one) + part * np.log(two))
    return (1 - part) * one + part * two


def _find_crossings(walls: Mapping[str, _Wall]) -> pd.DataFrame:
    rows = []
    for (name, one), (other, two) in itertools.combinations(
        walls.items(), 2
    ):
        p, q = one.place[::7], two.place[::7]
        p = np.vstack([p, one.place[-1:]])
        q = np.vstack([q, two.place[-1:]])
        r, s = np.diff(p, axis=0)[:, None], np.diff(q, axis=0)[None]
        gap = q[None, :-1] - p[:-1, None]
        across = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
        across = np.where(across == 0, np.nan, across)
        t = (
            gap[..., 0] * s[..., 1] - gap[..., 1] * s[..., 0]
        ) / across
        u = (
            gap[..., 0] * r[..., 1] - gap[..., 1] * r[..., 0]
        ) / across
        hit = (abs(t - 0.5) <= 0.5) & (abs(u - 0.5) <= 0.5)
        x1 = np.append(one.x[::7], one.x[-1])
        x2 = np.append(two.x[::7], two.x[-1])
        old: list[float] = []
        for i, j in zip(*np.nonzero(hit), strict=True):
            x = x1[i] + t[i, j] * (x1[i + 1] - x1[i])
            # A crossing at the end of a piece is found twice.
            if any(abs(x - o) < 1e-6 * np.ptp(x1) for o in old):
                continue
            old.append(x)
            place = p[i] + t[i, j] * r[i, 0]
            rows.append(
                {
                    "line": name,
                    "x": float(x),
                    "other": other,
                    "other_x": float(
                        x2[j] + u[i, j] * (x2[j + 1] - x2[j])
                    ),
                    "easting": float(place[0]),
                    "northing": float(place[1]),
                }
            )
    names = ["line", "x", "other", "other_x", "easting", "northing"]
    return pd.DataFrame(rows, columns=names)


def check_boreholes(table: pd.DataFrame) -> None:
    """Say what is wrong in a table of boreholes, or nothing."""
    _read_holes(table)


def _read_holes(table: pd.DataFrame | None) -> dict[str, _Hole]:
    if table is None:
        return {}
    if not isinstance(table, pd.DataFrame):
        raise ValidationError(
            "`boreholes` needs a table with name, easting, northing, "
            "top, bottom and rock."
        )
    found, _ = find_columns(table, ["easting", "northing"])
    plain = {normalize_name(c): c for c in table.columns}
    for name, others in {
        "name": ("site", "borehole", "forage", "well"),
        "bottom": ("depth", "to", "base"),
        "top": ("from",),
        "rock": ("lithology", "formation", "roche", "lithologie"),
    }.items():
        for one in (name, *others):
            if one in plain:
                found[name] = plain[one]
                break
    for name in ("name", "bottom"):
        if name not in found:
            raise SurveyError(
                f"`boreholes` needs a column {name!r}. Columns are: "
                f"{', '.join(map(str, table.columns))}."
            )
    clean = pd.DataFrame({n: table[c] for n, c in found.items()})
    if "rock" not in clean:
        # Without the rocks, a column shows the depth only.
        clean["top"], clean["rock"] = 0.0, "Borehole"
    elif "top" not in clean:
        raise SurveyError("`boreholes` needs the `top` of each rock.")
    if not (clean["bottom"] > clean["top"]).all():
        wrong = clean.loc[~(clean["bottom"] > clean["top"]), "name"]
        raise ValidationError(
            f"In borehole {wrong.iloc[0]!r}, a layer ends over its "
            "start. Depths are in metres, down from the ground."
        )
    return {
        str(name): _Hole(
            rows[["easting", "northing"]].to_numpy(float)[0],
            rows.sort_values("top").astype({"rock": str}),
        )
        for name, rows in clean.groupby("name", sort=False)
    }


def _choose_colors(
    holes: Mapping[str, _Hole], given: Mapping[str, str] | None
) -> dict[str, str]:
    rocks = dict.fromkeys(
        rock for hole in holes.values() for rock in hole.layers["rock"]
    )
    out, others, taken = {}, itertools.cycle(_OTHERS), set()
    for rock in rocks:
        if given and rock in given:
            out[rock] = given[rock]
            continue
        plain = normalize_name(rock)
        color = next(
            (
                color
                for parts, color in _ROCKS.items()
                if any(p in plain for p in parts)
            ),
            None,
        )
        if color is None or color in taken:
            color = next(others)
        taken.add(color)
        out[rock] = color
    return out
