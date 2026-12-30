"""Read the objects of pyGIMLi and SimPEG that are in memory.

Nothing of these packages is imported here: an object that exists has
already imported its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import NDArray
from ..exceptions import SurveyError, ValidationError

__all__ = [
    "Numbered",
    "is_gimli",
    "is_other",
    "is_simpeg",
    "read_object",
]

#: Columns of pyGIMLi that WATex reads.
_VALUES = ("r", "rhoa", "u", "i", "err", "ip", "iperr")
_POLES = ("a", "b", "m", "n")
# Two electrodes nearer than this (m) are the same one.
_DIGITS = 6


@dataclass
class Numbered:
    """A survey whose electrodes have numbers, as pyGIMLi writes it.

    Attributes
    ----------
    places : DataFrame
        ``x``, and ``y`` or ``z``, of each electrode.
    table : DataFrame
        ``a``, ``b``, ``m`` and ``n`` from 1, or 0 for a far
        electrode, and the values with the names of pyGIMLi.
    name : str
        How to call it in a message.
    hills : DataFrame or None
        Other points of the ground.
    ip : {"phase", "chargeability"}
        What the column ``ip`` is.
    plan : bool
        It can have no value, only the electrodes.
    log : list of str
        What was decided.
    """

    places: pd.DataFrame
    table: pd.DataFrame
    name: str
    hills: pd.DataFrame | None = None
    ip: str = "phase"
    plan: bool = False
    log: list[str] = field(default_factory=list)


def _root(data: Any) -> set[str]:
    return {
        kind.__module__.partition(".")[0]
        for kind in type(data).__mro__
    }


def is_gimli(data: Any) -> bool:
    """Tell if this is an object of pyGIMLi."""
    return bool({"pygimli", "pgcore"} & _root(data))


def is_simpeg(data: Any) -> bool:
    """Tell if this is an object of SimPEG."""
    return "simpeg" in _root(data)


def is_other(data: Any) -> bool:
    """Tell if this is an object of another package."""
    return is_gimli(data) or is_simpeg(data)


def read_object(
    data: Any, *, ip: Any = None, name: str = ""
) -> Numbered:
    """Read a data container of pyGIMLi, or the data of SimPEG."""
    if is_gimli(data):
        return _read_gimli(data, ip or "phase")
    return _read_simpeg(data, ip)


def _read_gimli(data: Any, ip: str) -> Numbered:
    if hasattr(data, "paraDomain") and hasattr(data, "data"):
        # The manager of an inversion holds its data.
        data = data.data
    if not hasattr(data, "sensors") or not hasattr(data, "dataMap"):
        raise ValidationError(
            f"A {type(data).__name__} of pyGIMLi is not a survey. "
            "Give its DataContainerERT."
        )
    places = _points(data.sensors())
    if not places.size:
        raise SurveyError(
            "This container of pyGIMLi has no electrode."
        )
    log = []
    table = {p: np.asarray(data[p], float) + 1 for p in _POLES}
    for name in _VALUES:
        # Empty columns are full of zeros.
        if data.haveData(name):
            table[name] = np.asarray(data[name], float)
    out = pd.DataFrame(table)
    if data.haveData("valid"):
        good = np.asarray(data["valid"], float) > 0
        if not good.all():
            log.append(
                f"{(~good).sum()} measurement(s) that are not valid "
                "in pyGIMLi were left out."
            )
            out = out[good].reset_index(drop=True)
    hills = _points(data.additionalPoints())
    return Numbered(
        pd.DataFrame(places, columns=["x", "y", "z"]),
        out,
        "This container of pyGIMLi",
        hills=pd.DataFrame(hills, columns=["x", "y", "z"])
        if hills.size
        else None,
        ip=ip,
        plan=True,
        log=log,
    )


def _points(points: Any) -> NDArray:
    return np.array(
        [[p[0], p[1], p[2]] for p in points], dtype=float
    ).reshape(-1, 3)


def _read_simpeg(data: Any, ip: Any) -> Numbered:
    place, kind, current = _read_sources(data)
    observed = getattr(data, "dobs", None)
    table = {}
    if observed is not None and not np.isnan(observed).all():
        observed = np.asarray(observed)
        if np.iscomplexobj(observed):
            raise ValidationError(
                "These data of SimPEG are complex. Give the voltages, "
                "and the polarization with `ip`."
            )
        if (kind == "apparent_chargeability").all():
            raise SurveyError(
                "These data of SimPEG hold the chargeability only. "
                "Give those of the resistivity to from_simpeg, and "
                "these ones with `ip`."
            )
        if len(set(kind)) > 1:
            raise SurveyError(
                "These data of SimPEG mix several types of data. Give "
                "one type."
            )
        if kind[0] == "volt":
            table["r"] = observed / current
        else:
            table["rhoa"] = observed
        error = np.asarray(data.standard_deviation, float)
        if error.any():
            with np.errstate(divide="ignore", invalid="ignore"):
                part = np.abs(error / observed)
            table["err"] = np.where(np.isfinite(part), part, 1.0)
    if ip is not None:
        table["ip"], error = _read_simpeg_ip(ip, place)
        if error.any():
            table["iperr"] = error
    names = ["x", "y", "z"] if place.shape[2] == 3 else ["x", "z"]
    near = np.isfinite(place).all(axis=2)
    points, first, which = np.unique(
        place[near].round(_DIGITS),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    number = np.zeros(near.shape, dtype=int)
    number[near] = which.ravel() + 1
    out = pd.DataFrame(number, columns=list(_POLES))
    return Numbered(
        pd.DataFrame(place[near][first], columns=names),
        out.assign(**table),
        "This survey of SimPEG",
        ip="chargeability",
        plan=True,
    )


def _read_sources(data: Any) -> tuple[NDArray, NDArray, NDArray]:
    """Return the places of a, b, m and n, the types, the currents."""
    survey = getattr(data, "survey", data)
    if not hasattr(survey, "source_list"):
        raise ValidationError(
            f"A {type(data).__name__} of SimPEG is not a survey. Give "
            "its Data, or its Survey."
        )
    place, kind, current = [], [], []
    for source in survey.source_list:
        where = np.atleast_2d(getattr(source, "location", np.empty(0)))
        amount = np.atleast_1d(getattr(source, "current", np.empty(0)))
        # A dipole has its current and the opposite one.
        fair = len(where) == 1 or (
            len(where) == 2
            and len(amount) == 2
            and np.isclose(amount.sum(), 0)
        )
        if not where.size or not fair:
            raise SurveyError(
                f"A source {type(source).__name__} of this survey is "
                "not one electrode A, or two electrodes A and B."
            )
        a = where[0]
        b = where[1] if len(where) == 2 else np.full_like(a, np.nan)
        for probe in source.receiver_list:
            m = probe.locations
            if isinstance(m, np.ndarray):
                m = np.atleast_2d(m)
                n = np.full_like(m, np.nan)
            else:
                m, n = (np.atleast_2d(one) for one in m)
            size = len(m)
            place.append(
                np.stack(
                    [
                        np.tile(a, (size, 1)),
                        np.tile(b, (size, 1)),
                        m,
                        n,
                    ],
                    axis=1,
                )
            )
            kind += [getattr(probe, "data_type", "volt")] * size
            current += [amount[0]] * size
    if not place:
        raise SurveyError("This survey of SimPEG has no source.")
    return np.concatenate(place), np.array(kind), np.array(current)


def _read_simpeg_ip(
    data: Any, place: NDArray
) -> tuple[NDArray, NDArray]:
    """Return a chargeability and its error in mV/V."""
    if not is_simpeg(data) or not hasattr(data, "dobs"):
        raise ValidationError(
            "`ip` must be the Data of SimPEG with the chargeability."
        )
    other, kind, _ = _read_sources(data)
    if (kind != "apparent_chargeability").any():
        raise SurveyError(
            "The receivers of `ip` must have the type "
            "'apparent_chargeability'."
        )
    if other.shape != place.shape or not np.allclose(
        other, place, equal_nan=True
    ):
        raise SurveyError(
            "The electrodes of `ip` are not those of the resistivity, "
            "in the same order."
        )
    # A part of the voltage in SimPEG.
    error = np.asarray(data.standard_deviation, float)
    return 1000 * np.asarray(data.dobs), 1000 * error
