"""Guide an inversion with the depths of the rock that are known."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from ...exceptions import ValidationError
from ._settings import KnownZone, SectionSettings

if TYPE_CHECKING:
    from ...survey import ElectricalSurvey
    from ._section import ERT

# How far a borehole guides the section, in electrode spacings.
_REACH = 10
# How well the resistivity of the rock is known, as a part of it.
_ERROR = 0.5


def add_rock(
    settings: SectionSettings,
    survey: ElectricalSurvey,
    known: pd.DataFrame,
    reach: float | None,
    deepest: float,
) -> SectionSettings:
    """Return settings with a border at the known depths."""
    place = survey.electrodes["x"].to_numpy()
    first, last = place.min(), place.max()
    spacing = _spacing(survey)
    outside = known["x"][~known["x"].between(first, last)]
    if len(outside):
        raise ValidationError(
            f"The rock is known at {outside.iloc[0]:g} m, but the "
            f"line goes from {first:g} to {last:g} m. Give the "
            "distance along the line."
        )
    lost = known[known["rock_depth"] >= deepest]
    if len(lost):
        raise ValidationError(
            f"The rock at {lost['x'].iloc[0]:g} m is "
            f"{lost['rock_depth'].iloc[0]:g} m deep, and the section "
            f"stops at {deepest:.3g} m. The line does not see it."
        )
    zones = [
        KnownZone(
            row.resistivity,
            x=(row.x - spacing, row.x + spacing),
            depth=(
                row.rock_depth,
                min(1.5 * row.rock_depth, deepest),
            ),
            error=_ERROR,
        )
        for row in known.itertuples()
        if np.isfinite(row.resistivity)
    ]
    reach = _REACH * spacing if reach is None else reach
    borders = _make_borders(known, reach, first, last)
    return settings.change(
        zones=[*settings.zones, *zones],
        borders=[*settings.borders, *borders],
        boreholes=[
            *settings.boreholes,
            *known.loc[
                known["source"] == "borehole", ["x", "rock_depth"]
            ].itertuples(index=False, name=None),
        ],
    )


def refine_section(
    ert: ERT,
    data: Any,
    known: pd.DataFrame,
    reach: float | None,
) -> ERT:
    """Return a new inversion that follows the known depths."""
    settings = add_rock(
        SectionSettings.make(ert.settings),
        ert.survey_,
        known,
        reach,
        float(ert.blocks_.depth[-1]),
    )
    out = clone(ert).set_params(settings=settings)
    out.fit(data)
    out._name = ert._name
    spacing = _spacing(ert.survey_)
    known["before"] = _read_rock(ert, known, spacing)
    known["after"] = _read_rock(out, known, spacing)
    out.guides_ = known
    out.fit_log_.append(
        f"The depth of the rock is given at {len(known)} place(s). "
        f"The RMS was {ert.misfit_:.1f}% without them, and is "
        f"{out.misfit_:.1f}% with them."
    )
    if out.misfit_ > 1.15 * ert.misfit_:
        out.fit_log_.append(
            "The measurements do not agree with the given depths. "
            "Check them, and their places on the line."
        )
    return out


def _spacing(survey: ElectricalSurvey) -> float:
    place = np.sort(survey.electrodes["x"].to_numpy())
    return float(np.median(np.diff(place)))


def read_known(
    boreholes: Any, soundings: Any, rock: float | None
) -> pd.DataFrame:
    """Return one row for each place where the rock is known."""
    parts = []
    if boreholes is not None:
        parts.append(_read_boreholes(boreholes, rock))
    if soundings is not None:
        parts.append(_read_soundings(soundings))
    parts = [part for part in parts if len(part)]
    if not parts:
        raise ValidationError(
            "Give `boreholes` or `soundings`: the places where the "
            "depth of the rock is known."
        )
    known = pd.concat(parts, ignore_index=True)
    values = known[["x", "rock_depth"]].to_numpy()
    if not np.isfinite(values).all() or (values[:, 1] <= 0).any():
        raise ValidationError(
            "Each place needs a distance `x`, and a depth of the rock "
            "that is more than 0 m."
        )
    if (known["resistivity"] <= 0).any():
        raise ValidationError(
            "The resistivity of the rock must be more than 0 ohm.m."
        )
    if known["x"].duplicated().any():
        twice = known["x"][known["x"].duplicated()].iloc[0]
        raise ValidationError(
            f"The rock is given twice at {twice:g} m. Keep one depth."
        )
    return known.sort_values("x", ignore_index=True)


def _read_boreholes(given: Any, rock: float | None) -> pd.DataFrame:
    if isinstance(given, Mapping):
        given = pd.DataFrame(
            {"x": list(given), "rock_depth": list(given.values())}
        )
    if not isinstance(given, pd.DataFrame):
        raise ValidationError(
            "`boreholes` must be a mapping such as {120: 38.5}, or a "
            f"table, got {type(given).__name__}."
        )
    if "rock_depth" not in given and "weathered" in given:
        given = given.assign(rock_depth=given["weathered"])
    missing = [n for n in ("x", "rock_depth") if n not in given]
    if missing:
        raise ValidationError(
            f"The table of boreholes needs a column {missing[0]!r}: "
            "the distance `x` along the line, and `rock_depth` or "
            "`weathered` (m)."
        )
    out = given[["x", "rock_depth"]].astype(float)
    # A borehole that did not reach the rock says nothing here.
    out = out.assign(
        resistivity=given["resistivity"].astype(float)
        if "resistivity" in given
        else np.nan,
        source="borehole",
    )
    out["resistivity"] = out["resistivity"].fillna(
        np.nan if rock is None else rock
    )
    return out.dropna(subset=["rock_depth"])


def _read_soundings(given: Any) -> pd.DataFrame:
    from ..ves import VerticalSounding

    if not isinstance(given, Mapping):
        raise ValidationError(
            "`soundings` must give the place of each one: "
            "{250: sounding}."
        )
    rows = []
    for x, sounding in given.items():
        if not isinstance(sounding, VerticalSounding):
            raise ValidationError(
                f"The sounding at {x} is a {type(sounding).__name__}. "
                "Give a fitted VerticalSounding."
            )
        sounding._check_fitted()
        rows.append(
            {
                "x": float(x),
                "rock_depth": float(sounding.depth_[-1]),
                "resistivity": float(sounding.resistivity_[-1]),
                "source": "sounding",
            }
        )
    return pd.DataFrame(rows)


def _make_borders(
    known: pd.DataFrame, reach: float, first: float, last: float
) -> list[list[tuple[float, float]]]:
    """Return the top of the rock around the places.

    It joins two places that are close enough. Farther from them, only
    the measurements decide.
    """
    x = known["x"].to_numpy()
    depth = known["rock_depth"].to_numpy()
    cuts = np.flatnonzero(np.diff(x) > 2 * reach) + 1
    out = []
    for part in np.split(np.arange(len(x)), cuts):
        ends = [
            max(first, x[part[0]] - reach),
            *x[part],
            min(last, x[part[-1]] + reach),
        ]
        depths = [depth[part[0]], *depth[part], depth[part[-1]]]
        points = dict(zip(ends, depths, strict=True))
        out.append([(float(a), float(b)) for a, b in points.items()])
    return out


def _read_rock(
    ert: ERT, known: pd.DataFrame, spacing: float
) -> list[float]:
    """Return the resistivity of the section under each depth."""
    table = ert.section_
    out = []
    for row in known.itertuples():
        near = (table["x"] - row.x).abs() <= 2 * spacing
        depth = table["depth"]
        below = depth.between(row.rock_depth, 1.5 * row.rock_depth)
        if not (near & below).any():
            gap = (depth - row.rock_depth).where(
                depth > row.rock_depth
            )
            below = gap <= gap[near].min()
        values = table["resistivity"][near & below]
        out.append(float(np.exp(np.log(values).mean())))
    return out
