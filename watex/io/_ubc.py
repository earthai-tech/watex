"""Read and write the DC files of UBC-GIF, which SimPEG reads too."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import SurveyError
from ._objects import Numbered

__all__ = ["group_sources", "read_ubc", "write_ubc"]


def read_ubc(path: Path, dim: int) -> Numbered:
    """Read a file of DCIP2D or DCIP3D.

    Parameters
    ----------
    path : Path
        For each current, a line with A, B and the number of voltages.
        Then for each one M, N, the voltage for 1 A and its error.
    dim : {2, 3}
        2 for a line, 3 for a site.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [
        one.partition("!")[0].strip() for one in text.splitlines()
    ]
    lines = [one for one in lines if one]
    if any(one.upper().startswith("IPTYPE") for one in lines[:3]):
        raise SurveyError(
            f"{path.name!r} holds the polarization only. WATex reads "
            "the files of the voltages of UBC-GIF."
        )
    if lines and lines[0].upper().startswith("COMMON"):
        lines = lines[1:]
    try:
        rows = [[float(v) for v in one.split()] for one in lines]
        # Two places and a number: with or without the elevations.
        size = (len(rows[0]) - 1) // 2
        if size == 3 and dim == 2:
            raise SurveyError(
                f"{path.name!r} is a site in 3D. Read it with "
                "read_ert3d."
            )
        if size not in (dim, dim - 1):
            raise ValueError("the first line")
        place, values = _parse(rows, size)
    except (ValueError, IndexError) as error:
        if isinstance(error, SurveyError):
            raise
        raise SurveyError(
            f"{path.name!r} is not a file of UBC-GIF: {error}."
        ) from error
    names = ["x", "z"] if dim == 2 else ["x", "y", "z"]
    log = []
    if size < dim:
        names = names[:-1]
        log.append(
            "This file has no elevation: give it with `topography`."
        )
    # The same place twice is a far electrode.
    for one, other in ((0, 1), (2, 3)):
        far = (place[:, one] == place[:, other]).all(axis=1)
        place[far, other] = np.nan
    near = np.isfinite(place).all(axis=2)
    points, which = np.unique(place[near], axis=0, return_inverse=True)
    number = np.zeros(near.shape, dtype=int)
    number[near] = which.ravel() + 1
    table = pd.DataFrame(number, columns=[*"abmn"])
    if not values.shape[1]:
        raise SurveyError(f"{path.name!r} has no voltage.")
    table["r"] = values[:, 0]
    if values.shape[1] > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.abs(values[:, 1] / values[:, 0])
        table["err"] = np.where(np.isfinite(part), part, 1.0)
    return Numbered(
        pd.DataFrame(points, columns=names),
        table,
        repr(path.name),
        log=log,
    )


def _parse(
    rows: list[list[float]], size: int
) -> tuple[NDArray, NDArray]:
    place, values, at = [], [], 0
    while at < len(rows):
        head = rows[at]
        if len(head) != 2 * size + 1:
            raise ValueError(f"the current of line {at + 1}")
        count = int(head[-1])
        part = rows[at + 1 : at + 1 + count]
        if len(part) < count:
            raise ValueError("the last current has not all its values")
        for row in part:
            place.append([*head[:-1], *row[: 2 * size]])
            values.append(row[2 * size : 2 * size + 2])
        at += 1 + count
    return (
        np.array(place, dtype=float).reshape(-1, 4, size),
        np.array(values, dtype=float),
    )


def group_sources(rows: NDArray) -> Iterator[NDArray]:
    """Give the measurements that have the same current.

    Parameters
    ----------
    rows : ndarray of shape (n, 4)
        Numbers of a, b, m and n, negative for a far electrode.

    Yields
    ------
    ndarray of int
        Measurements with the same A and B, that all have an electrode
        N, or that all have none. Currents with an electrode B come
        first: SimPEG takes all those after a lone A as lone too.
    """
    key = np.column_stack(
        [rows[:, 1] < 0, rows[:, 3] < 0, rows[:, :2]]
    )
    _, first, which = np.unique(
        key, axis=0, return_index=True, return_inverse=True
    )
    which = which.ravel()
    lone = key[first][:, :2]
    for group in np.lexsort([first, lone[:, 1], lone[:, 0]]):
        yield np.flatnonzero(which == group)


def write_ubc(
    path: Path, points: NDArray, rows: NDArray, data: pd.DataFrame
) -> None:
    """Write the voltages for 1 A.

    Parameters
    ----------
    path : Path
        The file.
    points : ndarray of shape (n_electrodes, 2 or 3)
        Places of the electrodes, with the elevation last.
    rows : ndarray of shape (n, 4)
        Numbers of a, b, m and n from 0, negative for a far one.
    data : DataFrame
        ``resistance`` and, if it is known, ``error``.
    """
    text = [" ".join(f"{v:.10g}" for v in point) for point in points]
    values = data["resistance"].to_numpy()
    error = None
    if "error" in data:
        error = np.abs(values) * data["error"].to_numpy()
    out = ["! Voltages for 1 A, written by watex"]
    for group in group_sources(rows):
        a, b = rows[group[0], :2]
        out.append(
            f"{text[a]} {text[b if b >= 0 else a]} {len(group)}"
        )
        for i in group:
            m, n = rows[i, 2:]
            line = f"{text[m]} {text[n if n >= 0 else m]}"
            line += f" {values[i]:.10g}"
            if error is not None:
                line += f" {error[i]:.6g}"
            out.append(line)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
