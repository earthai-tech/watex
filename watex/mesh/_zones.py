from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.path import Path

from ..api.typing import NDArray
from ..compat.sklearn import POSITIVE, YES_NO, check_params
from ..exceptions import ValidationError
from ..survey._surface import make_surface, read_points

__all__ = ["KnownVolume"]


@dataclass(frozen=True, eq=False)
class KnownVolume:
    """A part of a site whose resistivity is known.

    For instance from boreholes, an excavation or a lake. In an
    inversion, the volume stays near this value, and the ground around
    follows it as far as the data allow. In a :class:`~watex.Ground3D`
    it is a body.

    Parameters
    ----------
    resistivity : float
        Its resistivity (ohm.m).
    easting, northing : (float, float), optional
        Limits on the map (m). By default, all the site.
    depth : (depth, depth), optional
        Top and bottom under the ground surface (m). Each one is a
        number, or a table of points with ``easting``, ``northing``
        and ``depth`` for a limit that goes up and down. By default,
        from the surface to any depth.
    corners : sequence of (float, float), optional
        For any other shape on the map, the places (easting,
        northing) of its corners (m), in order. Three or more, in the
        place of ``easting`` and ``northing``.
    error : float, default=0.1
        How well the values are known, as a part of them. With
        0.01, the zone hardly changes. With 0.5, it is only a hint.
    sharp : bool, default=False
        The zone ends at its limits: what is around is not made
        similar to it.
    polarization : float, optional
        Its chargeability (mV/V) or the size of its phase (mrad).

    Examples
    --------
    A clay layer from 3 to 8 m under a part of the site:

    >>> import watex as wx
    >>> clay = wx.KnownVolume(20, easting=(0, 40), depth=(3, 8))
    >>> clay.resistivity
    20

    Rock whose top is known in three boreholes:

    >>> top = [(0, 0, 12.0), (60, 0, 15.0), (30, 50, 9.0)]
    >>> rock = wx.KnownVolume(2000, depth=(top, None), error=0.3)
    """

    resistivity: float
    easting: tuple[float, float] | None = None
    northing: tuple[float, float] | None = None
    depth: tuple[Any, Any] | None = None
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
        put = object.__setattr__
        for name in ("easting", "northing"):
            pair = getattr(self, name)
            if pair is None:
                continue
            if self.corners is not None:
                raise ValidationError(
                    "Give `corners`, or `easting` and `northing`, "
                    "not both."
                )
            put(self, name, _read_pair(pair, name))
        if self.corners is not None:
            put(self, "corners", _read_corners(self.corners))
        top, bottom = 0.0, np.inf
        if self.depth is not None:
            try:
                top, bottom = self.depth
            except (TypeError, ValueError):
                raise ValidationError(
                    "`depth` needs two limits, the top and the bottom."
                ) from None
        top = _read_limit(0.0 if top is None else top)
        bottom = _read_limit(np.inf if bottom is None else bottom)
        if (
            not isinstance(top, np.ndarray)
            and not isinstance(bottom, np.ndarray)
            and not 0 <= top < bottom
        ):
            raise ValidationError(
                "`depth` needs the top first, then a deeper bottom."
            )
        put(self, "depth", (top, bottom))

    @property
    def levels(self) -> list[float]:
        """Depths of its flat limits (m)."""
        return [
            d
            for d in self.depth
            if not isinstance(d, np.ndarray) and 0 < d < np.inf
        ]

    def contains(self, place: NDArray, depth: NDArray) -> NDArray:
        """Tell which points are in the volume.

        Parameters
        ----------
        place : ndarray of shape (n, 2)
            Easting and northing (m).
        depth : ndarray of shape (n,)
            Depth under the ground (m).
        """
        inside = np.ones(len(place), dtype=bool)
        for pair, values in (
            (self.easting, place[:, 0]),
            (self.northing, place[:, 1]),
        ):
            if pair is not None:
                inside &= (values >= pair[0]) & (values <= pair[1])
        if self.corners is not None:
            inside &= Path(self.corners).contains_points(place)
        top, bottom = (_find_depth(d, place) for d in self.depth)
        return inside & (depth >= top) & (depth < bottom)


def _read_pair(pair: Any, name: str) -> tuple[float, float]:
    try:
        low, high = (float(v) for v in pair)
    except (TypeError, ValueError):
        low = high = np.nan
    if not low < high:
        raise ValidationError(
            f"`{name}` needs two limits, the lowest first, got "
            f"{pair!r}."
        )
    return low, high


def _read_corners(corners: Any) -> tuple[tuple[float, float], ...]:
    try:
        out = np.asarray(corners, dtype=float)
    except (TypeError, ValueError):
        out = np.empty(0)
    if (
        out.ndim != 2
        or out.shape[1:] != (2,)
        or len(out) < 3
        or not np.isfinite(out).all()
    ):
        raise ValidationError(
            "`corners` needs three places (easting, northing) or more."
        )
    return tuple(map(tuple, out.tolist()))


def _read_limit(value: Any) -> float | NDArray:
    if np.isscalar(value):
        try:
            return float(value)
        except ValueError:
            pass
    return read_points(value, "depth", "depth")


def _find_depth(
    limit: float | NDArray, place: NDArray
) -> float | NDArray:
    if isinstance(limit, np.ndarray):
        return make_surface(limit)(place)
    return limit
