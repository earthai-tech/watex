"""Read the sections where a target is looked for."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...api.progress import current_tracker
from ...exceptions import SurveyError
from ...io import read_ert
from ...survey import ElectricalSurvey
from ...utils.validation import find_columns
from ..ert import ERT
from ..ip import IP
from ..madf._line import Line, read_line

#: What a survey can have measured beside the resistivity.
MEASURED = ("chargeability", "phase")


def read_one(
    data: Any, name: str, log: list[str], **reading: Any
) -> Line:
    """Return the points of one line, with its polarization."""
    if isinstance(data, pd.DataFrame) and _is_section(data, reading):
        return _from_table(data, name, log, **reading)
    if not isinstance(data, (ERT, ElectricalSurvey)):
        if isinstance(data, (str, Path)):
            name = name or Path(data).stem
        data = read_ert(data, **reading)
        log += data.log
    elif reading.get("topography") is not None:
        # The usual reader says what to do.
        read_line(data, "section", log=log, **reading)
    if isinstance(data, ElectricalSurvey):
        kind = IP if set(MEASURED) & set(data.data) else ERT
        with current_tracker().stage("inversion"):
            data = kind().fit(data)
        log.append(
            f"The section was found with the usual settings of "
            f"{kind.__name__}, with a misfit of {data.misfit_:.1f} %. "
            f"Give a fitted {kind.__name__} to choose them."
        )
    line = read_line(data, "section", log=log)
    line.name = name or line.name
    table = data.section_
    for each in MEASURED:
        if each in table:
            line.more[each] = table[each].to_numpy(float)[line.kept]
    if hasattr(data, "sections_"):
        blocks = data.blocks_
        area = np.outer(np.diff(blocks.depth), np.diff(blocks.x))
        line.area = area.ravel()[line.kept]
        line.drawn = {
            each: values[:, line.kept]
            for each, values in data._explored().items()
        }
    return line


def _is_section(data: pd.DataFrame, reading: dict[str, Any]) -> bool:
    names = data.rename(columns=reading.get("columns") or {})
    return {"x", "depth", "resistivity"} <= set(names)


def _from_table(
    data: pd.DataFrame, name: str, log: list[str], **reading: Any
) -> Line:
    columns = reading.pop("columns", None)
    table = data.rename(columns=columns or {}).reset_index(drop=True)
    found, _ = find_columns(table, [], MEASURED)
    if len(found) > 1:
        raise SurveyError(
            "This section has a chargeability and a phase. Keep one."
        )
    for each, column in found.items():
        value = pd.to_numeric(table[column], errors="coerce")
        if value.isna().all():
            raise SurveyError(f"The column {column!r} has no value.")
        if value.isna().any():
            log.append(
                f"{value.isna().sum()} row(s) without a {each} left "
                "out."
            )
        table[each] = value
        table = table[value.notna()].reset_index(drop=True)
    line = read_line(table, "section", log=log, **reading)
    line.name = name
    for each in found:
        line.more[each] = np.asarray(table[each], float)[line.kept]
    return line
