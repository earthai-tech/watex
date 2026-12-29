"""Finer settings of the inversion of a section."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path as FilePath
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.path import Path

from ...api.typing import NDArray, PathLike
from ...compat.sklearn import (
    COUNT,
    POSITIVE,
    YES_NO,
    StrOptions,
    check_params,
)
from ...exceptions import ValidationError
from ...mesh import TERRAINS

if TYPE_CHECKING:
    import pandas as pd

    from ...survey import ElectricalSurvey

__all__ = ["KnownZone", "SectionSettings"]


@dataclass(frozen=True)
class KnownZone:
    """A part of the ground whose resistivity is known.

    For instance from a borehole, or from an outcrop. The inversion
    stays near this value, and the ground around follows it as far as
    the data allow.

    Parameters
    ----------
    resistivity : float
        Its resistivity (ohm.m).
    x, depth : (float, float), optional
        Limits of a rectangle (m).
    corners : sequence of (float, float), optional
        For any other shape, ``x`` and depth of its corners (m), in
        order. Three or more.
    error : float, default=0.1
        How well the values are known, as a part of them. With
        0.01, the zone hardly changes. With 0.5, it is only a hint.
    sharp : bool, default=False
        The zone ends at its limits: what is around is not made
        similar to it.
    polarization : float, optional
        Its chargeability (mV/V) or the size of its phase (mrad), for
        instance from core samples. Only for IP, SIP and SSIP.

    Examples
    --------
    >>> import watex as wx
    >>> rock = wx.KnownZone(800, x=(40, 60), depth=(12, 20))
    >>> rock.resistivity
    800
    """

    resistivity: float
    x: tuple[float, float] | None = None
    depth: tuple[float, float] | None = None
    corners: Sequence[tuple[float, float]] | None = None
    error: float = 0.1
    sharp: bool = False
    polarization: float | None = None

    def __post_init__(self) -> None:
        check_params(
            {
                "resistivity": POSITIVE,
                "error": POSITIVE,
                "sharp": YES_NO,
                "polarization": [*POSITIVE, None],
            },
            vars(self),
        )
        if self.corners is None:
            if self.x is None or self.depth is None:
                raise ValidationError(
                    "A known zone needs `x` and `depth`, or `corners`."
                )
            for name in ("x", "depth"):
                pair = _pair(getattr(self, name), name)
                object.__setattr__(self, name, pair)
        elif self.x is not None or self.depth is not None:
            raise ValidationError(
                "Give `x` and `depth`, or `corners`, not both."
            )
        else:
            corners = _points(self.corners, "corners", 3)
            object.__setattr__(self, "corners", corners)

    def contains(self, x: NDArray, depth: NDArray) -> NDArray:
        """Tell which points are in the zone."""
        if self.corners is None:
            return (
                (x > self.x[0])
                & (x < self.x[1])
                & (depth > self.depth[0])
                & (depth < self.depth[1])
            )
        return Path(self.corners).contains_points(
            np.column_stack([x, depth])
        )


@dataclass(frozen=True)
class SectionSettings:
    """Finer settings of ERT, IP, SIP and SSIP.

    The usual values suit most lines. Change one when you know why:
    a layer that a borehole found, a strong hill, a very long line.

    Parameters
    ----------
    block_width : float, default=0.5
        Width of the blocks, as a part of the electrode spacing. With
        1, there is one block between two electrodes, and the
        inversion is faster. With 0.25, a small shallow body has a
        better shape.
    first_row : float, default=0.25
        Thickness of the first row of blocks, as a part of the
        electrode spacing.
    row_growth : float, default=1.18
        Each row is this many times thicker than the one above.
    rows : sequence of float, optional
        Depths of the limits between the rows (m), if you prefer to
        choose them. The nearest limits of the mesh are taken.
    cells : int, default=4
        Cells of the calculation between two electrodes. With 2, it
        is about two times faster, and less exact.
    terrain : {"follow", "flatten", "slope"}, default="follow"
        How the rows go under a hill. ``"follow"``: all of them are
        parallel to the ground surface. ``"flatten"``: they become
        horizontal with depth, as the top of the rock often does.
        ``"slope"``: they become parallel to the general slope.
    smoothing : float, default=1.0
        More than 1 for a simpler section, less than 1 for more
        details. WATex chooses the usual amount from the data.
    deep_smoothing : float, default=1.0
        Each row is smoothed this many times more than the one above.
        With 1.1, false zones at depth are rarer.
    cooling : float, default=5.0
        Largest decrease of the smoothing in one iteration. The first
        section is very simple, and detail comes little by little.
        With 2 or 3, a ground with strong contrasts is found more
        safely, in more iterations.
    sharpness : float, default=1.0
        Only for ``style="sharp"``, from 0 to 1. With 1, a limit
        between two layers costs the same whatever its contrast. With
        0, a strong contrast costs more, so it comes out weaker.
    edge : float, default=0.1
        Only for ``style="sharp"``. A change of the resistivity below
        this part, from a block to the next, is not a limit and stays
        smooth.
    bounds : (float, float), optional
        Lowest and highest resistivity of the section (ohm.m).
    start : float, optional
        Resistivity of the first section (ohm.m). By default, the
        middle of the measured values.
    enough : float, optional
        Stop when the RMS is below this value (%).
    zones : sequence of KnownZone, optional
        Parts of the ground that are known. The rows of blocks get a
        limit at the top and at the bottom of each one.
    borders : sequence, optional
        Lines where the ground can change suddenly, such as a fault or
        the top of the rock. Each one is a list of points ``(x,
        depth)`` (m). Nothing is smoothed across them.
    ip_smoothing : float, default=1.0
        As ``smoothing``, for the polarization alone. Less than 1
        for a small strong body, such as an ore.
    ip_style : {"smooth", "blocky"}, optional
        Style of the polarization, if it is not that of the
        resistivity. An ore with sharp limits is ``"blocky"``.
    ip_bounds : (float, float), optional
        Lowest and highest chargeability (mV/V) or size of the phase
        (mrad) of the section. The lowest can be 0.
    boreholes : sequence of (float, float), optional
        Distance and depth of the rock (m) of the boreholes to draw on
        the section. They do not change the result:
        :meth:`with_rock` also writes the borders and the zones.

    Examples
    --------
    >>> import watex as wx
    >>> settings = wx.SectionSettings(
    ...     block_width=1, borders=[[(20, 0), (28, 15)]]
    ... )
    >>> ert = wx.ERT(settings=settings)
    """

    block_width: float = 0.5
    first_row: float = 0.25
    row_growth: float = 1.18
    rows: Sequence[float] | None = None
    cells: int = 4
    terrain: str = "follow"
    smoothing: float = 1.0
    deep_smoothing: float = 1.0
    cooling: float = 5.0
    sharpness: float = 1.0
    edge: float = 0.1
    bounds: tuple[float, float] | None = None
    start: float | None = None
    enough: float | None = None
    zones: Sequence[KnownZone] = ()
    borders: Sequence[Sequence[tuple[float, float]]] = ()
    ip_smoothing: float = 1.0
    ip_style: str | None = None
    ip_bounds: tuple[float, float] | None = None
    boreholes: Sequence[tuple[float, float]] = ()

    def __post_init__(self) -> None:
        check_params(
            {
                "block_width": POSITIVE,
                "first_row": POSITIVE,
                "row_growth": POSITIVE,
                "cells": COUNT,
                "terrain": [StrOptions(TERRAINS)],
                "smoothing": POSITIVE,
                "deep_smoothing": POSITIVE,
                "cooling": POSITIVE,
                "edge": POSITIVE,
                "start": [*POSITIVE, None],
                "enough": [*POSITIVE, None],
                "ip_smoothing": POSITIVE,
                "ip_style": [StrOptions({"smooth", "blocky"}), None],
            },
            vars(self),
        )
        if self.row_growth < 1:
            raise ValidationError(
                "`row_growth` must be 1 or more: the data see less "
                "detail with depth."
            )
        if self.cooling <= 1:
            raise ValidationError(
                "`cooling` must be more than 1: the smoothing has to "
                "decrease."
            )
        try:
            fair = 0 <= self.sharpness <= 1
        except TypeError:
            fair = False
        if not fair:
            raise ValidationError(
                "`sharpness` must be from 0 to 1, got "
                f"{self.sharpness!r}."
            )
        if self.cells < 2:
            raise ValidationError("`cells` must be 2 or more.")
        put = object.__setattr__
        if self.rows is not None:
            rows = np.asarray(self.rows, dtype=float).ravel()
            if (
                not rows.size
                or not np.isfinite(rows).all()
                or rows[0] < 0
                or (np.diff(rows) <= 0).any()
            ):
                raise ValidationError(
                    "`rows` must be depths in order, from the top "
                    "down, such as [1, 2.5, 5, 9]."
                )
            put(self, "rows", tuple(rows.tolist()))
        if self.bounds is not None:
            bounds = _pair(self.bounds, "bounds")
            if bounds[0] <= 0:
                raise ValidationError(
                    "`bounds` must be more than 0 ohm.m."
                )
            put(self, "bounds", bounds)
        if self.ip_bounds is not None:
            limits = _pair(self.ip_bounds, "ip_bounds")
            if limits[0] < 0:
                raise ValidationError("`ip_bounds` must be 0 or more.")
            put(self, "ip_bounds", limits)
        zones = tuple(
            KnownZone(**zone) if isinstance(zone, Mapping) else zone
            for zone in self.zones
        )
        if not all(isinstance(zone, KnownZone) for zone in zones):
            raise ValidationError(
                "`zones` must be a list of KnownZone."
            )
        put(self, "zones", zones)
        lines = tuple(
            _points(line, "borders", 2) for line in self.borders
        )
        put(self, "borders", lines)
        places = tuple(_pair_of(b) for b in self.boreholes)
        put(self, "boreholes", places)

    @classmethod
    def make(cls, given: Any) -> SectionSettings:
        """Return settings from None, a mapping, a file or settings."""
        if given is None:
            return cls()
        if isinstance(given, cls):
            return given
        if isinstance(given, (str, FilePath)):
            return cls.read(given)
        if isinstance(given, Mapping):
            known = {field.name for field in fields(cls)}
            wrong = sorted(set(given) - known)
            if wrong:
                raise ValidationError(
                    f"Unknown setting {wrong[0]!r}. Settings are: "
                    f"{', '.join(sorted(known))}."
                )
            return cls(**given)
        raise ValidationError(
            "`settings` must be SectionSettings, a dictionary or the "
            f"name of a file, got {type(given).__name__}."
        )

    @property
    def known_depths(self) -> list[float]:
        """Depths where the rows must have a limit (m).

        They are the top and the bottom of the known zones, and the
        flat parts of the borders.
        """
        out = [d for z in self.zones for d in z.depth or ()]
        for line in self.borders:
            for start, end in zip(line[:-1], line[1:], strict=True):
                if start[1] == end[1]:
                    out.append(start[1])
        return sorted(set(out))

    def change(self, **values: Any) -> SectionSettings:
        """Return the same settings with some other values."""
        return replace(self, **values)

    def with_known(self, survey: ElectricalSurvey) -> SectionSettings:
        """Return settings with what the file says of the ground.

        A file of Res2dinv can give known regions and known limits.
        They are in ``survey.known``, and come after those of these
        settings. :class:`~watex.ERT` does it by itself.

        Parameters
        ----------
        survey : ElectricalSurvey
            The line that :func:`~watex.read_ert` gave.

        Returns
        -------
        SectionSettings
        """
        known = dict(getattr(survey, "known", None) or {})
        # The water is over the ground, not a part of the section.
        known.pop("water", None)
        if not known:
            return self
        more = SectionSettings(**known)
        return self.change(
            zones=[
                *self.zones,
                *(z for z in more.zones if z not in self.zones),
            ],
            borders=[
                *self.borders,
                *(b for b in more.borders if b not in self.borders),
            ],
        )

    def with_rock(
        self,
        survey: ElectricalSurvey,
        boreholes: Mapping[float, float] | pd.DataFrame | None = None,
        *,
        soundings: Mapping[float, Any] | None = None,
        rock: float | None = None,
        reach: float | None = None,
    ) -> SectionSettings:
        """Return settings with the rock at the depths that you know.

        They have a border at the top of the rock, and a known zone
        under it where the resistivity is given. :meth:`ERT.refine
        <watex.ERT.refine>` does the same and inverts the line.

        Parameters
        ----------
        survey : ElectricalSurvey
            The line, for its electrodes.
        boreholes, soundings, rock, reach
            As in :meth:`ERT.refine <watex.ERT.refine>`.

        Returns
        -------
        SectionSettings
        """
        from ._refine import add_rock, read_known

        # As deep as the usual section.
        deepest = 1.5 * float(survey.pseudo_position()["depth"].max())
        known = read_known(boreholes, soundings, rock)
        return add_rock(self, survey, known, reach, deepest)

    def to_dict(self) -> dict[str, Any]:
        """Return what is not the usual value."""
        usual = {field.name: field.default for field in fields(self)}
        return {
            name: value
            for name, value in asdict(self).items()
            if value != usual[name]
        }

    def save(self, path: PathLike) -> None:
        """Write the settings in a file, to use them on other lines."""
        FilePath(path).write_text(
            json.dumps(self.to_dict(), indent=2), encoding="utf-8"
        )

    @classmethod
    def read(cls, path: PathLike) -> SectionSettings:
        """Read settings that :meth:`save` wrote."""
        try:
            text = FilePath(path).read_text(encoding="utf-8")
            given = json.loads(text)
        except OSError as error:
            raise ValidationError(
                f"The settings {str(path)!r} can not be read: "
                f"{error.strerror}."
            ) from None
        except ValueError:
            given = None
        if not isinstance(given, dict):
            raise ValidationError(
                f"{str(path)!r} is not a file of settings."
            )
        return cls.make(given)


def _pair_of(borehole: Any) -> tuple[float, float]:
    """Return the place and the depth of a borehole."""
    given = np.asarray(borehole, dtype=float).ravel()
    if (
        given.size != 2
        or not np.isfinite(given).all()
        or given[1] <= 0
    ):
        raise ValidationError(
            "`boreholes` must be a list of (distance, depth), with "
            "depths of more than 0 m."
        )
    return float(given[0]), float(given[1])


def _pair(value: Any, name: str) -> tuple[float, float]:
    try:
        low, high = (float(v) for v in value)
    except (TypeError, ValueError):
        low = high = 0.0
    if not low < high:
        raise ValidationError(
            f"`{name}` must be two values, the lowest first, got "
            f"{value!r}."
        )
    return low, high


def _points(
    value: Any, name: str, least: int
) -> tuple[tuple[float, float], ...]:
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        points = np.empty(0)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < least
        or not np.isfinite(points).all()
    ):
        raise ValidationError(
            f"`{name}` needs {least} or more points (x, depth), such "
            "as [(20, 0), (25, 10)]."
        )
    return tuple(tuple(point) for point in points.tolist())


SettingsLike = SectionSettings | Mapping[str, Any] | PathLike | None
