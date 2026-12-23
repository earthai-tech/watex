"""Read the soundings of WinSev (``.ws3``)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..exceptions import SurveyError


def read_winsev(path: Path, log: list[str]) -> pd.DataFrame:
    """Return the readings. The layers of the file go to the log.

    The distances AB/2 are in decimeters, and the other values are
    in hundredths of their unit.
    """
    text = path.read_text(encoding="cp1252", errors="replace")
    readings, layers = [], []
    for row in text.splitlines()[1:]:
        try:
            values = [float(v) for v in row.split(",")]
        except ValueError:
            continue
        if not values[0]:
            continue
        if len(values) == 6:
            readings.append(values[:3])
        elif len(values) == 3:
            layers.append(values)
    if not readings:
        raise SurveyError(
            f"{path.name!r} has no reading that WATex knows. It may "
            "come from another version of WinSev."
        )
    data = pd.DataFrame(readings, columns=["ab2", "rho", "mn2"])
    if layers:
        parts = [
            f"{rho / 100:g} ohm.m over {thick / 100:g} m"
            if thick
            else f"{rho / 100:g} ohm.m below"
            for rho, thick, _ in layers
        ]
        log.append(
            f"The file also has a model of WinSev: {', '.join(parts)}."
        )
    return pd.DataFrame(
        {
            "ab2": data["ab2"] / 10,
            "mn2": data["mn2"] / 100,
            "resistivity": data["rho"] / 100,
        }
    )
