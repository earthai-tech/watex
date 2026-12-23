"""Read the files of a Syscal resistivity meter, and of Prosys."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.typing import PathLike
from ..compat.sklearn import POSITIVE, validate_params
from ..exceptions import SurveyError, WatexWarning

# One measurement of a Syscal Pro. The electrodes are A, B, M and N.
_RECORD = np.dtype(
    [
        ("array", "<i2"),
        ("_0", "<i2"),
        ("time", "<f4"),
        ("delay", "<f4"),
        ("_1", "<i2", 2),
        ("x", "<f4", 4),
        ("y", "<f4", 4),
        ("z", "<f4", 4),
        ("sp", "<f4"),
        ("voltage", "<f4"),
        ("current", "<f4"),
        ("resistivity", "<f4"),
        ("chargeability", "<f4"),
        ("deviation", "<f4"),
        ("_2", "<f4", 40),
        ("_3", "V4"),
        ("name", "S12"),
        ("_4", "V8"),
        ("stack", "<f4"),
        ("contact", "<f4"),
        ("_5", "<f4", 4),
        ("date", "<f8"),
    ]
)
_HEADER = 1029
_MARKS = (b"SYSCAL", b"Prosys")
# Days are counted from here, as in Excel.
_FIRST_DAY = "1899-12-30"
_TEXT = {
    "a": "xa(m)",
    "b": "xb(m)",
    "m": "xm(m)",
    "n": "xn(m)",
    "ya": "ya(m)",
    "yb": "yb(m)",
    "ym": "ym(m)",
    "yn": "yn(m)",
    "sp": "sp(mv)",
    "voltage": "vmn(mv)",
    "current": "iab(ma)",
    "resistivity": "rho(ohm.m)",
    "chargeability": "m(mv/v)",
    "deviation": "dev.",
}
# The order of the first numbers in the text files of Prosys II.
_SPACES = [
    *("a", "b", "m", "n", "resistivity", "deviation"),
    *("chargeability", "sp", "voltage", "current", "time"),
    *("ya", "yb", "ym", "yn"),
]
_COLUMNS = [
    *("a", "b", "m", "n", "ya", "yb", "ym", "yn"),
    *("resistivity", "voltage", "current", "sp"),
    *("chargeability", "deviation", "stack", "contact", "date"),
]
_NEAR = 1e-3
_READERS = {
    "sounding": "read_ves",
    "profile": "read_erp",
    "map": "read_gradient",
    "line": "read_ert",
}


@validate_params({"max_deviation": [*POSITIVE, None]})
def read_syscal(
    path: PathLike, *, max_deviation: float | None = None
) -> pd.DataFrame:
    """Read a file of a Syscal resistivity meter.

    It can be the ``.bin`` file of the instrument, or the text that
    the Prosys software exports.

    Parameters
    ----------
    path : str or path-like
        The ``.bin`` or ``.txt`` file.
    max_deviation : float, optional
        Remove the readings whose repeats differ by more than this
        value (%). By default all are kept.

    Returns
    -------
    DataFrame
        One row for each reading: the electrodes ``a``, ``b``, ``m``,
        ``n`` (m) and their distances from the line ``ya``, ``yb``,
        ``ym``, ``yn`` (m), then ``resistivity`` (ohm.m), ``voltage``
        and ``sp`` (mV), ``current`` (mA), ``chargeability`` (mV/V)
        and ``deviation`` (%). A ``.bin`` file also has ``stack``,
        ``contact`` (kohm) and ``date``. ``frame.attrs["kind"]`` is
        ``"sounding"``, ``"profile"``, ``"map"`` or ``"line"``, and
        ``frame.attrs["log"]`` lists what WATex decided.

    Warns
    -----
    WatexWarning
        If a voltage has the wrong sign, or if repeats differ by more
        than 5 %.

    See Also
    --------
    read_ves : Read a sounding, also from these files.
    read_erp : Read a profile, also from these files.
    read_gradient : Read parallel lines, also from these files.
    read_ert : Read a section, also from these files.

    Examples
    --------
    >>> import watex as wx
    >>> field = wx.read_syscal("SE1.bin")  # doctest: +SKIP
    >>> field.attrs["kind"]  # doctest: +SKIP
    'sounding'
    """
    path = Path(path)
    frame = load(path)
    if frame is None:
        raise SurveyError(
            f"{path.name!r} is not a file of a Syscal, nor a text "
            "that Prosys exported."
        )
    if max_deviation is not None:
        poor = frame["deviation"] > max_deviation
        if poor.all():
            raise SurveyError(
                "No reading has a deviation below "
                f"{max_deviation:g} %."
            )
        attrs = frame.attrs
        frame = frame[~poor].reset_index(drop=True)
        frame.attrs = attrs
        if poor.any():
            attrs["log"].append(
                f"{poor.sum()} reading(s) with a deviation above "
                f"{max_deviation:g} % were removed."
            )
        attrs["kind"] = _find_kind(frame)
    for text in find_doubts(frame):
        frame.attrs["log"].append(text)
        warnings.warn(text, WatexWarning, stacklevel=2)
    return frame


def load(path: Path) -> pd.DataFrame | None:
    """Return the readings, or None if the file is something else."""
    raw = path.read_bytes()
    if any(mark in raw[:64] for mark in _MARKS) and b"\0" in raw:
        frame = _read_binary(raw, path.name)
    else:
        frame = _read_export(raw)
        if frame is None:
            return None
    log = []
    empty = ~(frame["resistivity"] > 0)
    if empty.any():
        log.append(
            f"{empty.sum()} reading(s) without a positive resistivity "
            "were removed."
        )
        frame = frame[~empty].reset_index(drop=True)
    if frame.empty:
        raise SurveyError(f"{path.name!r} has no reading.")
    frame.attrs = {"kind": _find_kind(frame), "log": log}
    return frame


def _read_binary(raw: bytes, name: str) -> pd.DataFrame:
    count, rest = divmod(len(raw) - _HEADER, _RECORD.itemsize)
    if count < 1:
        raise SurveyError(f"{name!r} has no reading.")
    data = np.frombuffer(raw, _RECORD, count, _HEADER)
    finite = np.isfinite(data["x"][:, 2]) & np.isfinite(
        data["resistivity"]
    )
    if rest or not finite.all() or np.abs(data["x"]).max() > 1e6:
        raise SurveyError(
            f"{name!r} comes from a Syscal, but not in the format of "
            "the Syscal Pro that WATex knows. Export it as text with "
            "Prosys, and read that file."
        )
    # Decimal numbers: 0.6 and not 0.6000000238.
    out = {}
    for i, pole in enumerate("abmn"):
        out[pole] = data["x"][:, i]
        out[f"y{pole}"] = data["y"][:, i]
    for column in _COLUMNS[8:-1]:
        out[column] = data[column]
    frame = pd.DataFrame(
        {
            c: [float(str(v)) for v in values]
            for c, values in out.items()
        }
    )
    frame["date"] = pd.to_datetime(
        data["date"].astype(float), unit="D", origin=_FIRST_DAY
    ).round("s")
    return frame[_COLUMNS]


def _read_export(raw: bytes) -> pd.DataFrame | None:
    """Read both texts of Prosys: with tabs, and with spaces."""
    if b"El-array" not in raw[:200]:
        return None
    text = raw.decode("cp1252", errors="replace")
    rows = [r for r in text.splitlines() if r.strip()]
    if "Spa.1" in rows[0]:
        found = [_find_numbers(row) for row in rows[1:]]
        frame = pd.DataFrame(found, columns=_SPACES)
        return frame[[c for c in _COLUMNS if c in frame]]
    names = [re.sub(r"\s", "", c).lower() for c in rows[0].split("\t")]
    if any(_TEXT[c] not in names for c in [*"abmn", "resistivity"]):
        raise SurveyError(
            "This text of Prosys has no xA, xB, xM, xN and Rho. "
            "Choose these columns when you export it."
        )
    cells = [row.split("\t") for row in rows[1:]]
    out = {}
    for column, name in _TEXT.items():
        if name in names:
            i = names.index(name)
            out[column] = [
                _to_number(r[i]) if i < len(r) else np.nan
                for r in cells
            ]
    frame = pd.DataFrame(out)
    for pole in "abmn":
        if f"y{pole}" not in frame:
            frame[f"y{pole}"] = 0.0
    if "deviation" not in frame:
        frame["deviation"] = np.nan
    return frame[[c for c in _COLUMNS if c in frame]]


def _to_number(cell: str) -> float:
    try:
        return float(cell.strip().replace(",", "."))
    except ValueError:
        return np.nan


def _find_numbers(row: str) -> list[float]:
    """Return the numbers after the name of the array."""
    values = [_to_number(c) for c in row.split()]
    first = next(
        (i for i, v in enumerate(values) if np.isfinite(v)),
        len(values),
    )
    values = values[first : first + len(_SPACES)]
    if len(values) < len(_SPACES):
        raise SurveyError(
            f"This row of Prosys is not complete: {row.strip()[:60]}"
        )
    return values


def _points(frame: pd.DataFrame) -> np.ndarray:
    """Return the places, with the shape (reading, pole, x or y)."""
    return np.stack(
        [
            frame[[*"abmn"]].to_numpy(float),
            frame[["ya", "yb", "ym", "yn"]].to_numpy(float),
        ],
        axis=-1,
    )


def _same(values: np.ndarray) -> bool:
    return bool(np.all(np.abs(values - values[0]) < _NEAR))


def _find_kind(frame: pd.DataFrame) -> str:
    """Find out the survey from the way the electrodes move."""
    places = _points(frame)
    sources, receivers = places[:, :2], places[:, 2:]
    middle = sources.mean(axis=1), receivers.mean(axis=1)
    if len(frame) > 1 and _same(sources) and not _same(receivers):
        inside = np.abs(middle[1][:, 0] - middle[0][:, 0])
        half = np.abs(np.diff(sources[0, :, 0]))[0] / 2
        if (inside < half).all():
            return "map"
    if np.abs(places[..., 1]).max() > _NEAR:
        return "line"
    if _same(middle[0]) and _same(middle[1] - middle[0][0]):
        apart = np.abs(middle[1] - middle[0]).max()
        if apart < _NEAR:
            return "sounding"
    if _same(places - places[:, :1]):
        return "profile"
    return "line"


def find_doubts(frame: pd.DataFrame) -> list[str]:
    """Describe the readings that should be checked."""
    out = []
    if "voltage" in frame:
        a, b, m, n = np.moveaxis(_points(frame), 1, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            sign = sum(
                s / np.linalg.norm(p - q, axis=1)
                for s, p, q in (
                    (1, a, m),
                    (-1, b, m),
                    (-1, a, n),
                    (1, b, n),
                )
            )
        # The operator can exchange M and N for a whole file.
        turned = sign * frame["voltage"].to_numpy() < 0
        if turned.mean() > 0.5:
            turned = ~turned
        if turned.any():
            out.append(
                f"{turned.sum()} reading(s) have a voltage of the "
                "wrong sign, so their resistivity is not reliable: "
                f"{_list_rows(turned)}."
            )
    poor = (frame["deviation"] > 5).to_numpy()
    if poor.any():
        out.append(
            f"{poor.sum()} reading(s) have repeats that differ by "
            f"more than 5 %: {_list_rows(poor)}. Remove them with "
            "`max_deviation` of read_syscal."
        )
    return out


def _list_rows(chosen: np.ndarray) -> str:
    rows = np.flatnonzero(chosen)
    text = ", ".join(map(str, rows[:5]))
    return f"row(s) {text}{' and others' if len(rows) > 5 else ''}"


def is_syscal(frame: pd.DataFrame) -> bool:
    """Say if a table comes from :func:`read_syscal`."""
    return "kind" in frame.attrs and "ya" in frame


def arrange(frame: pd.DataFrame, wanted: str) -> pd.DataFrame:
    """Give the columns that the reader of ``wanted`` needs."""
    kind = frame.attrs["kind"]
    fits = kind == wanted or (
        # One line of a map is a profile, and a profile is a section
        # with one depth.
        (wanted, kind) in (("profile", "map"), ("line", "profile"))
    )
    if not fits:
        raise SurveyError(
            f"The electrodes of this file make a {kind}, not a "
            f"{wanted}. Read it with {_READERS[kind]}."
        )
    a, b, m, n = (frame[c].to_numpy(float) for c in "abmn")
    if wanted == "line":
        if frame[["ya", "yb", "ym", "yn"]].abs().max().max() > _NEAR:
            raise SurveyError(
                "The electrodes of this file are not on one line."
            )
        return frame[
            [*"abmn", "resistivity"]
            + ["chargeability"] * _has_ip(frame)
        ]
    out = pd.DataFrame(index=frame.index)
    if wanted == "sounding":
        halves = np.abs(a - b) / 2, np.abs(m - n) / 2
        out["ab2"] = np.maximum(*halves)
        out["mn2"] = np.minimum(*halves)
        out["resistivity"] = frame["resistivity"]
        return out
    if wanted == "map":
        out["line"] = (
            frame["ym"] + frame["yn"] - frame["ya"] - frame["yb"]
        ) / 2
        out["station"] = (m + n - a - b) / 2
        out["voltage"] = frame["voltage"].abs()
        out["current"] = frame["current"] / 1000
    else:
        out["station"] = (m + n) / 2
    out["resistivity"] = frame["resistivity"]
    if wanted == "map" and _has_ip(frame):
        out["chargeability"] = frame["chargeability"]
    return out


def _has_ip(frame: pd.DataFrame) -> bool:
    """Say if the chargeability was measured. Without it, all is 0."""
    return bool(
        "chargeability" in frame and frame["chargeability"].any()
    )
