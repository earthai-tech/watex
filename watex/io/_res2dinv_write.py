"""Write a line for Res2dinv, as its manual describes the files."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import SurveyError, WatexWarning
from ..survey import ElectricalSurvey
from ..survey._survey import POLES
from ._res2dinv import _FREE, _GENERAL

__all__ = ["write_res2dinv"]

# Resistances measured with electrodes in boreholes.
_HOLES = 13
# Most boreholes that the program accepts.
_MOST_HOLES = 20


def write_res2dinv(survey: ElectricalSurvey, path: Path) -> None:
    """Write the general format, or that of electrodes in boreholes.

    The values are the measured resistances, so that nothing depends
    on a geometric factor.
    """
    if survey.beside:
        raise SurveyError(
            "Some electrodes are beside the line, and the general "
            "format of Res2dinv has no place for them. Write a table "
            "(.csv)."
        )
    lost: list[str] = []
    rows = survey.data[list(POLES)].to_numpy()
    buried = survey.buried
    out = ["Written by watex", f"{survey.spacing:.10g}"]
    if buried:
        out += [str(_HOLES), str(len(rows)), "2"]
    else:
        out += [
            str(_GENERAL),
            "0",
            "Type of measurement (0=app. resistivity,1=resistance)",
            "1",
            str(len(rows)),
            # Horizontal distances.
            "1",
        ]
    head, values = _find_values(survey, lost)
    # In a file with boreholes, their electrodes come before the
    # errors.
    count = 4 if head[0] == "1" else 1
    out += head[:count]
    relief = bool(survey.topography["elevation"].any())
    if buried:
        out += _write_holes(survey, relief)
        place = _hole_places(survey)
    else:
        place = np.column_stack(
            [survey.electrodes["x"], np.zeros(len(survey.electrodes))]
        )
    out += head[count:]
    if buried:
        out.append("Measured Data")
    text = [f"{x:.10g} {z:.10g}" for x, z in place]
    order = {2: (0, 2), 3: (0, 2, 3), 4: (0, 1, 2, 3)}
    for row, some in zip(rows, values, strict=True):
        if row[1] >= 0 and row[3] < 0:
            # B alone is near: it is the same as M and N exchanged
            # with A and B.
            row = row[[2, 3, 0, 1]]
        used = int((row >= 0).sum())
        places = "  ".join(text[row[k]] for k in order[used])
        numbers = " ".join(f"{v:.8g}" for v in some)
        out.append(f"{used} {places}  {numbers}")
    out += _write_end(survey, relief and not buried, lost)
    if lost:
        warnings.warn(
            "This file of Res2dinv can not hold "
            f"{' and '.join(lost)}. The rest was written.",
            WatexWarning,
            stacklevel=4,
        )
    # Res2dinv is a program of Windows.
    path.write_text(
        "\n".join(out) + "\n", encoding="utf-8", newline="\r\n"
    )


def _find_values(
    survey: ElectricalSurvey, lost: list[str]
) -> tuple[list[str], NDArray]:
    """Return the headers of the values, and the values."""
    data = survey.data
    columns = [data["resistance"]]
    ip = next(
        (n for n in ("chargeability", "phase") if n in data), None
    )
    head = ["0"]
    if ip == "chargeability":
        head = ["1", "Chargeability", "mV/V", "0.1,1.0"]
    elif ip == "phase":
        frequency = survey.frequency or 0
        head = ["1", "Phase Angle", "mrad", f"0.0,{frequency:.10g}"]
    paired = ip is None or f"{ip}_error" in data
    if "error" in data and paired:
        head += [
            "Error estimate for data present",
            "Type of error estimate (0=same unit as data)",
            "0",
        ]
        columns.append(data["error"] * data["resistance"].abs())
    elif "error" in data:
        lost.append(
            f"the errors of the resistance without those of the {ip}"
        )
    if ip is not None:
        # A polarized ground is positive in Res2dinv.
        columns.append(-data[ip] if ip == "phase" else data[ip])
        if "error" in data and paired:
            columns.append(data[f"{ip}_error"])
    return head, np.column_stack(columns)


def _tops(survey: ElectricalSurvey) -> pd.DataFrame:
    """Return the ground at each place that has electrodes."""
    x = survey.stations
    ground = survey.topography
    return pd.DataFrame(
        {
            "x": x,
            "elevation": np.interp(
                x, ground["x"], ground["elevation"]
            ),
        }
    )


def _write_holes(survey: ElectricalSurvey, relief: bool) -> list[str]:
    """Return the lists of the electrodes, as Appendix I asks."""
    out = []
    if relief:
        out += [
            "Topography Present",
            "Topography information mode (0=wrt surface electrodes)",
            "0",
            "Type of x-distances",
            "1",
        ]
    # The top of each borehole is there too: it gives the elevation.
    tops = _tops(survey)
    out += ["Surface Electrodes", str(len(tops))]
    out += [f"{x:.10g} {z:.10g}" for x, z in tops.to_numpy()]
    table = survey.electrodes
    under = table[table["depth"] > 0]
    holes = list(under.groupby("x"))
    if len(holes) > _MOST_HOLES:
        raise SurveyError(
            f"Res2dinv accepts up to {_MOST_HOLES} boreholes, and "
            f"this line has buried electrodes at {len(holes)} "
            "distances."
        )
    if len(holes) != 2:
        out += ["Number of boreholes", str(len(holes))]
    for i, (_, hole) in enumerate(holes, 1):
        out += [f"Borehole {i} Electrodes", str(len(hole))]
        hole = hole.sort_values("depth")
        out += [
            f"{x:.10g} {d:.10g}"
            for x, d in hole[["x", "depth"]].to_numpy()
        ]
    return out


def _hole_places(survey: ElectricalSurvey) -> NDArray:
    """Return the distance, and the depth or the elevation."""
    table = survey.electrodes
    deep = survey.depth
    return np.column_stack(
        [table["x"], np.where(deep > 0, deep, table["elevation"])]
    )


def _write_end(
    survey: ElectricalSurvey, relief: bool, lost: list[str]
) -> list[str]:
    """Return what follows the measurements."""
    out = ["0"]
    if relief:
        ground = (
            pd.concat([_tops(survey), survey.topography])
            .drop_duplicates("x")
            .sort_values("x", ignore_index=True)
        )
        first = int(np.searchsorted(ground["x"], survey.stations[0]))
        out = [
            "Topography in separate list",
            "1",
            str(len(ground)),
            *(f"{x:.10g} {z:.10g}" for x, z in ground.to_numpy()),
            str(first + 1),
        ]
        if survey.coordinates is None:
            out.append("0")
    points = survey.coordinates
    if points is not None:
        out += [
            "Global Coordinates present",
            "Number of coordinate points",
            str(len(points)),
            "Local Longitude Latitude",
            *(
                f"{x:.10g} {e:.12g} {n:.12g}"
                for x, e, n in points.to_numpy(float)
            ),
        ]
    zones = _write_zones(survey, lost)
    out += [
        str(len(zones)),
        *(line for zone in zones for line in zone),
    ]
    water = survey.water
    if water is None:
        out.append("0")
    else:
        x = survey.stations
        low, high = water.x or (x[0], x[-1])
        if water.x is not None:
            lost.append("dry ground lower than the water")
        out += [
            "1",
            f"{water.resistivity:.8g},{low:.10g},{high:.10g}",
            f"{water.level:.10g}",
            # The usual geometric factor.
            "1",
        ]
    borders = survey.known.get("borders", ())
    if len(borders):
        out += ["Sharp layers present", "Number of boundaries"]
        out.append(str(len(borders)))
    for i, border in enumerate(borders, 1):
        out += [
            f"Boundary {i} parameters",
            "Boundary type",
            "Layer",
            "Group weight",
            "1.0",
            "Number of points on boundary",
            str(len(border)),
            "x and z coordinates of points",
            *(f"{x:.10g} {z:.10g}" for x, z in border),
        ]
    return out + ["0"] * 4


def _write_zones(
    survey: ElectricalSurvey, lost: list[str]
) -> list[list[str]]:
    """Return the known regions: rectangles and triangles."""
    out, bad = [], 0
    for zone in survey.known.get("zones", ()):
        if not isinstance(zone, Mapping):
            zone = vars(zone)
        shape = _write_shape(zone)
        if shape is None:
            bad += 1
            continue
        weight = max(_FREE / zone.get("error", 0.1), 1.0)
        out.append(
            [*shape, f"{zone['resistivity']:.8g}", f"{weight:.4g}"]
        )
    if bad:
        lost.append(
            f"{bad} known zone(s) with more than three corners"
        )
    return out


def _write_shape(zone: Mapping[str, Any]) -> list[str] | None:
    corners = zone.get("corners")
    if corners is None:
        (left, right), (top, bottom) = zone["x"], zone["depth"]
        return [
            "R",
            f"{left:.10g},{top:.10g}",
            f"{right:.10g},{bottom:.10g}",
        ]
    if len(corners) != 3:
        return None
    return ["T", *(f"{x:.10g},{z:.10g}" for x, z in corners)]
