from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from ..api.typing import NDArray
from ..compat.sklearn import (
    COUNT,
    NOT_NEGATIVE,
    POSITIVE,
    YES_NO,
    StrOptions,
    check_params,
)
from ..exceptions import ValidationError
from ..mesh import KnownVolume
from ..survey._surface import make_surface, read_points
from ._block import GroundBlock

__all__ = ["VolumeSettings"]


@dataclass(frozen=True, eq=False)
class VolumeSettings:
    """Finer settings of ERT3D and IP3D.

    The usual values suit most sites. Change one when you know why: a
    layer that a borehole found, a fault, a very large site.

    Parameters
    ----------
    block_width : float, default=1.0
        Width of the blocks, as a part of the electrode spacing. With
        0.5, a small shallow body has a better shape. With 2, a large
        site needs four times less memory.
    cells : int, default=2
        Cells of the calculation between two electrodes. With 3, it
        is more exact and about ten times slower.
    part_size : int, default=700
        Most electrodes that are calculated together. A larger site is
        calculated in parts, which needs less memory. The inversion
        stays one, for all the site.
    layers : sequence of float, optional
        Depths of the limits between the layers (m), if you prefer to
        choose them, such as ``[1, 2.5, 5, 9]``.
    first_layer : float, optional
        Thickness of the first layer, as a part of the electrode
        spacing. By default, about 0.6.
    layer_growth : float, optional
        Each layer is this many times thicker than the one above. By
        default, 1.25.
    smoothing : float, default=1.0
        More than 1 for a simpler volume, less than 1 for more
        details. WATex chooses the usual amount from the data.
    across_smoothing : float, default=1.0
        Smoothing from one line to the next, compared with that along
        the lines. With 2, false stripes that follow the lines are
        weaker.
    first_smoothing : float, default=1.0
        Smoothing of the first layer, compared with the others. With
        0.5, it takes the small stones and wet places of the surface
        better, and they disturb the ground below less.
    deep_smoothing : float, default=1.0
        Each layer is smoothed this many times more than the one
        above.
    bounds : (float, float), optional
        Lowest and highest resistivity of the volume (ohm.m).
    start : float or GroundBlock, optional
        The first volume: a resistivity (ohm.m), or what another
        inversion found. By default, the middle of the measured
        values.
    stay : float, default=0.0
        How strongly the volume stays near ``start`` where the data
        say little, compared with the smoothing: 0.01 is a little,
        0.1 much.
    enough : float, optional
        Stop when the difference to the data is below this value (%).
    zones : sequence of KnownVolume, optional
        Parts of the ground that are known.
    borders : sequence, optional
        Limits where the ground can change suddenly. Either points
        ``(easting, northing, depth)`` of a surface, such as the top of
        the rock, or points ``(easting, northing)`` of a line on the
        map, for a vertical fault. Nothing is smoothed across them.
    negative : bool, optional
        Use the measurements with a negative apparent resistivity.
        They are possible when the electrodes are not on one line. By
        default, they are used only where the arrangement of the
        electrodes explains them.
    place_error : float, optional
        Usual error of the places of the electrodes (m). It counts for
        the measurements whose voltages nearly cancel. By default, 1%
        of the spacing, and 0 for lines that were measured alone.
    trust : bool, default=True
        Find how well each part of the volume is known.
    ip_smoothing : float, default=1.0
        As ``smoothing``, for the polarization alone.
    ip_style : {"smooth", "blocky"}, optional
        Style of the polarization, if it is not that of the
        resistivity.
    ip_bounds : (float, float), optional
        Lowest and highest chargeability (mV/V) or size of the phase
        (mrad). The lowest must be more than 0.

    Examples
    --------
    >>> import watex as wx
    >>> settings = wx.VolumeSettings(
    ...     zones=[wx.KnownVolume(20, depth=(0, 2))],
    ...     borders=[[(0, 0), (40, 35)]],
    ... )
    >>> model = wx.ERT3D(settings=settings)
    """

    block_width: float = 1.0
    cells: int = 2
    part_size: int = 700
    layers: Sequence[float] | None = None
    first_layer: float | None = None
    layer_growth: float | None = None
    smoothing: float = 1.0
    across_smoothing: float = 1.0
    first_smoothing: float = 1.0
    deep_smoothing: float = 1.0
    bounds: tuple[float, float] | None = None
    start: float | GroundBlock | None = None
    stay: float = 0.0
    enough: float | None = None
    zones: Sequence[KnownVolume] = ()
    borders: Sequence[Any] = ()
    negative: bool | None = None
    place_error: float | None = None
    trust: bool = True
    ip_smoothing: float = 1.0
    ip_style: str | None = None
    ip_bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        check_params(
            {
                "block_width": POSITIVE,
                "cells": COUNT,
                "part_size": COUNT,
                "first_layer": [*POSITIVE, None],
                "layer_growth": [*POSITIVE, None],
                "smoothing": POSITIVE,
                "across_smoothing": POSITIVE,
                "first_smoothing": POSITIVE,
                "deep_smoothing": POSITIVE,
                "start": [*POSITIVE, GroundBlock, None],
                "stay": NOT_NEGATIVE,
                "enough": [*POSITIVE, None],
                "negative": [*YES_NO, None],
                "place_error": [*NOT_NEGATIVE, None],
                "trust": YES_NO,
                "ip_smoothing": POSITIVE,
                "ip_style": [StrOptions({"smooth", "blocky"}), None],
            },
            vars(self),
        )
        put = object.__setattr__
        if self.layer_growth is not None and self.layer_growth < 1:
            raise ValidationError(
                "`layer_growth` must be 1 or more: the data see less "
                "detail with depth."
            )
        if self.layers is not None:
            if self.first_layer or self.layer_growth:
                raise ValidationError(
                    "Give `layers`, or `first_layer` and "
                    "`layer_growth`, not both."
                )
            layers = np.asarray(self.layers, dtype=float).ravel()
            if layers.size and layers[0] == 0:
                layers = layers[1:]
            if (
                not layers.size
                or not np.isfinite(layers).all()
                or (np.diff(layers, prepend=0) <= 0).any()
            ):
                raise ValidationError(
                    "`layers` must be depths in order, from the top "
                    "down, such as [1, 2.5, 5, 9]."
                )
            put(self, "layers", tuple(layers.tolist()))
        for name in ("bounds", "ip_bounds"):
            pair = getattr(self, name)
            if pair is None:
                continue
            try:
                low, high = (float(v) for v in pair)
            except (TypeError, ValueError):
                low = high = 0.0
            if not 0 < low < high:
                raise ValidationError(
                    f"`{name}` needs two values above 0, the lowest "
                    f"first, got {pair!r}."
                )
            put(self, name, (low, high))
        zones = tuple(self.zones)
        if not all(isinstance(z, KnownVolume) for z in zones):
            raise ValidationError(
                "`zones` must be a list of KnownVolume."
            )
        put(self, "zones", zones)
        put(
            self,
            "borders",
            tuple(_read_border(b) for b in self.borders),
        )

    @classmethod
    def make(cls, given: Any) -> VolumeSettings:
        """Return settings from None, a mapping or settings."""
        if given is None:
            return cls()
        if isinstance(given, cls):
            return given
        known = {field.name for field in fields(cls)}
        wrong = sorted(set(given) - known)
        if wrong:
            raise ValidationError(
                f"Unknown setting {wrong[0]!r}. Settings are: "
                f"{', '.join(sorted(known))}."
            )
        return cls(**given)

    def change(self, **values: Any) -> VolumeSettings:
        """Return the same settings with some other values."""
        return replace(self, **values)

    def with_known(self, known: Mapping[str, Any]) -> VolumeSettings:
        """Return settings with what a file says of the ground.

        Parameters
        ----------
        known : mapping
            ``survey.known`` of a :class:`~watex.SiteSurvey`.
        """
        return self.change(
            zones=[*self.zones, *known.get("zones", ())],
            borders=[*self.borders, *known.get("borders", ())],
        )

    @property
    def levels(self) -> list[float]:
        """Depths where a layer must end (m)."""
        out = [d for z in self.zones for d in z.levels]
        for border in self.borders:
            if border.shape[1] == 3 and np.ptp(border[:, 2]) == 0:
                out.append(float(border[0, 2]))
        return sorted(set(out))


def _read_border(border: Any) -> NDArray:
    if not hasattr(border, "columns"):
        try:
            points = np.asarray(border, dtype=float)
        except (TypeError, ValueError):
            points = np.empty(0)
        if (
            points.ndim == 2
            and points.shape[1] == 2
            and len(points) > 1
            and np.isfinite(points).all()
        ):
            return points
    return read_points(border, "depth", "borders")


def is_cut(
    border: NDArray, one: NDArray, two: NDArray
) -> NDArray[np.bool_]:
    """Tell which pairs of points a border separates.

    Parameters
    ----------
    border : ndarray
        A surface with three columns, or a line on the map with two.
    one, two : ndarray of shape (n, 3)
        Easting, northing and depth (m).
    """
    if border.shape[1] == 3:
        surface = make_surface(border)
        return (one[:, 2] > surface(one[:, :2])) != (
            two[:, 2] > surface(two[:, :2])
        )
    out = np.zeros(len(one), dtype=bool)
    way = two[:, :2] - one[:, :2]
    for start, end in zip(border[:-1], border[1:], strict=True):
        side = end - start
        across = way[:, 0] * side[1] - way[:, 1] * side[0]
        gap = start - one[:, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (gap[:, 0] * side[1] - gap[:, 1] * side[0]) / across
            u = (
                gap[:, 0] * way[:, 1] - gap[:, 1] * way[:, 0]
            ) / across
        out |= (t >= 0) & (t < 1) & (u >= 0) & (u <= 1)
    return out
