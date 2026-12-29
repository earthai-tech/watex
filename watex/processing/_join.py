"""Join lines that were measured one after the other."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike, NDArray, SurveyLike
from ..exceptions import SurveyError, ValidationError
from ..survey._ground import move_known
from ..survey._survey import POLES, ElectricalSurvey

# Two grounds can differ by this part of the electrode spacing where
# the lines overlap.
_AGREE = 0.5


def join_surveys(
    surveys: Sequence[SurveyLike] | Mapping[str, SurveyLike],
    *,
    starts: ArrayLike | None = None,
    reverse: Sequence[bool] | None = None,
) -> ElectricalSurvey:
    """Join parts of one line, measured one after the other.

    A long line is often made with a few cables that move along it.
    One section of all the parts is better than one for each: the
    ground under the ends is seen from both sides.

    Parameters
    ----------
    surveys : sequence or mapping of ElectricalSurvey, str or path
        The parts, as surveys or as files of :func:`~watex.read_ert`.
        All of them are on the same straight line.
    starts : array-like of float, optional
        Distance along the whole line of the first electrode of each
        part (m). By default, the distances of the parts are already
        those of the whole line.
    reverse : sequence of bool, optional
        True for each part that was measured backwards: its first
        electrode is at its place of ``starts``, and the others come
        before it.

    Returns
    -------
    ElectricalSurvey
        All the measurements. Its ``log`` tells how many are in two
        parts, and how much they differ.

    See Also
    --------
    watex.make_block : Put sections of several lines in one volume.

    Examples
    --------
    >>> import watex as wx
    >>> part = wx.make_survey("wenner", n_electrodes=24, spacing=5)
    >>> wx.join_surveys([part, part], starts=[0, 60])
    ElectricalSurvey(108 measurements, 36 electrodes from 0 to 175 m)
    """
    parts = _read_parts(surveys)
    count = len(parts)
    if reverse is None:
        reverse = [False] * count
    if starts is not None:
        starts = np.asarray(starts, dtype=float)
        if starts.shape != (count,) or not np.isfinite(starts).all():
            raise ValidationError(
                f"`starts` needs one distance for each of the {count} "
                "parts."
            )
    if len(reverse) != count:
        raise ValidationError(
            f"`reverse` needs one value for each of the {count} parts."
        )
    log: list[str] = []
    tables, grounds, known, places = [], [], [], []
    for i, part in enumerate(parts.values()):
        first = float(part.electrodes["x"].iloc[0])
        start = first if starts is None else float(starts[i])
        move = _make_move(first, start, bool(reverse[i]))
        table = part.to_frame()
        for pole in POLES:
            table[pole] = move(table[pole].to_numpy(float))
        tables.append(table)
        grounds.append(_move_ground(part.topography, move))
        known.append(move_known(part.known, move))
        if part.coordinates is not None:
            places.append(_move_ground(part.coordinates, move))
    table = _stack(tables, log)
    spacing = min(part.spacing for part in parts.values())
    ground = _join_grounds([*parts], grounds, spacing)
    out = ElectricalSurvey(table, ground)
    _compare(
        out, np.repeat(range(count), [len(t) for t in tables]), log
    )
    _find_gaps(out, log)
    out.known = _join_known(known)
    if places:
        out.coordinates = (
            pd.concat(places)
            .groupby("x", as_index=False)
            .mean()
            .dropna(axis=1)
        )
    frequency = {part.frequency for part in parts.values()}
    out.frequency = frequency.pop() if len(frequency) == 1 else None
    for name, part in parts.items():
        log += [
            f"{name}: {note}"
            for note in part.log
            if not note.startswith("The topography goes")
        ]
    out.log = [f"{count} parts of the line were joined.", *log]
    return out


def _read_parts(surveys: Any) -> dict[str, ElectricalSurvey]:
    from ..io import read_ert

    if isinstance(
        surveys, (str, Path, pd.DataFrame, ElectricalSurvey)
    ):
        raise ValidationError(
            "Give a list of surveys or files to join, not only one."
        )
    if not isinstance(surveys, Mapping):
        surveys = {
            f"Part {i}": part for i, part in enumerate(surveys, 1)
        }
    if len(surveys) < 2:
        raise ValidationError("At least two parts are needed.")
    out = {}
    for name, part in surveys.items():
        if not isinstance(part, ElectricalSurvey):
            part = read_ert(part)
        out[str(name)] = part
    return out


def _make_move(
    first: float, start: float, turned: bool
) -> Callable[[NDArray], NDArray]:
    way = -1 if turned else 1

    def move(places: NDArray) -> NDArray:
        # Without the noise of the sums, the electrodes that two parts
        # share are the same.
        return np.round(start + way * (np.asarray(places) - first), 6)

    return move


def _move_ground(ground: pd.DataFrame, move: Callable) -> pd.DataFrame:
    names = [n for n in ground if n not in ("depth", "aside")]
    x = move(ground["x"].to_numpy(float))
    return (
        ground[names].assign(x=x).sort_values("x", ignore_index=True)
    )


def _stack(tables: list[pd.DataFrame], log: list[str]) -> pd.DataFrame:
    """Put the tables in one, with the columns that they share."""
    # The resistance is measured, so the resistivity follows.
    if all("resistance" in table for table in tables):
        tables = [
            table.drop(columns="resistivity", errors="ignore")
            for table in tables
        ]
    shared = set.intersection(*(set(table) for table in tables))
    every = set.union(*(set(table) for table in tables))
    places = {n for n in every if n.endswith(("_depth", "_aside"))}
    places |= set(POLES)
    lost = sorted(every - shared - places)
    if lost:
        log.append(
            f"Not all the parts have {', '.join(lost)}: left out."
        )
    names = [n for n in tables[0] if n in shared]
    names += sorted(places - set(names))
    joined = pd.concat(
        [table.reindex(columns=names) for table in tables],
        ignore_index=True,
    )
    if not {"resistance", "resistivity"} & set(joined) and any(
        {"resistance", "resistivity"} & set(table) for table in tables
    ):
        raise SurveyError(
            "Some parts have measurements and others have none."
        )
    return joined


def _join_grounds(
    names: list[str], grounds: list[pd.DataFrame], spacing: float
) -> pd.DataFrame | None:
    """Return the ground of all the parts, if they agree."""
    if all(np.ptp(g["elevation"]) == 0 for g in grounds):
        levels = {float(g["elevation"].iloc[0]) for g in grounds}
        if levels == {0.0}:
            return None
    for i, one in enumerate(grounds):
        for j, other in enumerate(grounds[:i]):
            low = max(one["x"].min(), other["x"].min())
            high = min(one["x"].max(), other["x"].max())
            if low > high:
                continue
            x = np.linspace(low, high, 50)
            gap = np.interp(x, one["x"], one["elevation"])
            gap -= np.interp(x, other["x"], other["elevation"])
            worst = np.abs(gap).argmax()
            if abs(gap[worst]) > _AGREE * spacing:
                raise SurveyError(
                    f"At {x[worst]:g} m, the ground of {names[j]!r} "
                    f"and of {names[i]!r} differ by "
                    f"{abs(gap[worst]):.3g} m. Check `starts`, and "
                    "give the topography to all the parts, or to the "
                    "joined line with with_topography()."
                )
    return pd.concat(grounds).groupby("x", as_index=False).mean()


def _join_known(known: list[dict[str, Any]]) -> dict[str, Any]:
    """Return what the files say of the ground, for all the line."""
    water = [one["water"] for one in known if "water" in one]
    if water and (
        len(water) < len(known) or any(w != water[0] for w in water)
    ):
        raise SurveyError(
            "The parts do not have the same water over the "
            "electrodes. Join them without it, then use with_water()."
        )
    out: dict[str, Any] = {"water": water[0]} if water else {}
    for name in ("zones", "borders"):
        every = [thing for one in known for thing in one.get(name, [])]
        if every:
            out[name] = every
    return out


def _compare(
    survey: ElectricalSurvey, part: NDArray, log: list[str]
) -> None:
    """Say how much the same measurement differs in two parts."""
    if "resistivity" not in survey.data:
        return
    keys = survey.data[list(POLES)].assign(
        value=survey.data["resistivity"].abs(), part=part
    )
    groups = keys.groupby(list(POLES))
    value = groups["value"].agg(["min", "max"])[
        groups["part"].nunique() > 1
    ]
    if value.empty:
        return
    gap = 100 * (value["max"] / value["min"].clip(1e-9) - 1).median()
    log.append(
        f"{len(value)} measurement(s) are in two parts or more, and "
        f"usually differ by {gap:.2g} %. All of them were kept."
    )


def _find_gaps(survey: ElectricalSurvey, log: list[str]) -> None:
    """Say where the parts do not meet."""
    x = survey.stations
    step = np.diff(x)
    usual = float(np.median(step))
    for i in np.flatnonzero(step > 3 * usual):
        log.append(
            f"There is no electrode from {x[i]:g} to {x[i + 1]:g} m. "
            "The section is only a guess there."
        )
