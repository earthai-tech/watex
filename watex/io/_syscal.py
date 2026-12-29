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
from ..survey._names import find_far, leave_far
from ..survey._operation import OPERATION, find_windows, name_window
from ..utils.validation import check_option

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
        ("width", "<f4", 20),
        ("window", "<f4", 20),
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


def _pole(name: str, start: int) -> tuple[tuple[str, str, int], ...]:
    """Return where a ``.binx`` file has the x and y of a pole."""
    return (name, "<f8", start), (f"y{name}", "<f8", start + 8)


# One measurement in a .binx file of Prosys III: name, type, place.
_FIELDS = (
    ("date", "<f8", 4),
    ("stack", "<i4", 24),
    ("sp", "<f8", 28),
    ("voltage", "<f8", 36),
    ("current", "<f8", 44),
    ("chargeability", "<f8", 52),
    ("window", ("<f8", 20), 60),
    ("resistivity", "<f8", 228),
    ("deviation", "<f8", 244),
    ("contact", "<f8", 252),
    ("delay", "<i4", 3540),
    ("width", ("<i4", 20), 3544),
    *_pole("a", 3726),
    *_pole("b", 3777),
    *_pole("m", 3828),
    *_pole("n", 3879),
)
_RECORD_X = np.dtype(
    {
        "names": [name for name, _, _ in _FIELDS],
        "formats": [kind for _, kind, _ in _FIELDS],
        "offsets": [place for _, _, place in _FIELDS],
        "itemsize": 4434,
    }
)
# In a .binx file, the name of the software starts here, after its
# length. Its number of measurements comes this many bytes later.
_NAME_X, _AFTER_NAME = 16, 12
# "Created" is for the files that Prosys made from a text.
_MARKS = (b"SYSCAL", b"Prosys", b"Created at")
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
# Some exports stop after the current: the line is then straight.
_ALWAYS = 10
_COLUMNS = [
    *("a", "b", "m", "n", "ya", "yb", "ym", "yn"),
    *("resistivity", "voltage", "current", "sp"),
    *("chargeability", "deviation", "stack", "contact", "date"),
]
_NEAR = 1e-3
#: Say it when more than this part of the chargeabilities are poor.
_MANY_WEAK = 0.1
#: No delay or window of the decay is longer (ms).
_LONGEST = 1e5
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

    It can be the ``.bin`` file of the instrument, the ``.binx`` file
    of Prosys III, or the text that Prosys exports.

    Parameters
    ----------
    path : str or path-like
        The ``.bin``, ``.binx`` or ``.txt`` file.
    max_deviation : float, optional
        Remove the readings whose repeats differ by more than this
        value (%). By default all are kept. A file with IP does not
        give the deviation of the resistivity: use the step
        ``ip_errors`` of :class:`~watex.DataProcessor` instead.

    Returns
    -------
    DataFrame
        One row for each reading: the electrodes ``a``, ``b``, ``m``,
        ``n`` (m) and their distances from the line ``ya``, ``yb``,
        ``ym``, ``yn`` (m), then ``resistivity`` (ohm.m), ``voltage``
        and ``sp`` (mV), ``current`` (mA), ``chargeability`` (mV/V)
        and ``deviation`` (%). With IP, a ``.bin`` or ``.binx`` file
        gives the deviation of the chargeability instead:
        ``ip_deviation`` (mV/V). A ``.bin`` or ``.binx`` file also has
        ``stack``, ``contact`` (kohm) and ``date``. With IP, it has
        the whole decay: ``decay_60_100`` is the chargeability (mV/V)
        from 60 to 100 ms after the current stops.
        ``frame.attrs["kind"]`` is
        ``"sounding"``, ``"profile"``, ``"map"`` or ``"line"``, and
        ``frame.attrs["log"]`` lists what WATex decided.

    Warns
    -----
    WatexWarning
        If a voltage has the wrong sign, or if repeats differ by more
        than 5 %, or if many chargeabilities are poor.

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
        if "deviation" not in frame:
            raise SurveyError(
                "This file has the deviation of the chargeability "
                "(mV/V), not of the resistivity. Leave out "
                "`max_deviation`, and use the step 'ip_errors' of "
                "DataProcessor: a poor chargeability then counts "
                "less, and its resistivity stays."
            )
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
        if empty.mean() > 0.5:
            warnings.warn(
                f"{path.name!r} has {(~empty).sum()} reading(s) with "
                f"a resistivity, out of {len(empty)}. It looks like "
                "a sequence, not the measurements.",
                WatexWarning,
                stacklevel=3,
            )
        frame = frame[~empty].reset_index(drop=True)
    if frame.empty:
        raise SurveyError(f"{path.name!r} has no reading.")
    frame.attrs = {"kind": _find_kind(frame), "log": log}
    return frame


def _read_binary(raw: bytes, name: str) -> pd.DataFrame:
    new = _open_binx(raw)
    if new is not None:
        return _tabulate(new, {c: new[c] for c in _COLUMNS[:-1]})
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
    out = {}
    for i, pole in enumerate("abmn"):
        out[pole] = data["x"][:, i]
        out[f"y{pole}"] = data["y"][:, i]
    for column in _COLUMNS[8:-1]:
        out[column] = data[column]
    return _tabulate(data, out)


def _open_binx(raw: bytes) -> np.ndarray | None:
    """Return the measurements of a ``.binx`` file, or None."""
    size = int.from_bytes(raw[_NAME_X - 4 : _NAME_X], "little")
    place = _NAME_X + size + _AFTER_NAME
    count = int.from_bytes(raw[place : place + 4], "little")
    # A file of another version has another size.
    if not count or len(raw) != place + 4 + count * _RECORD_X.itemsize:
        return None
    data = np.frombuffer(raw, _RECORD_X, count, place + 4)
    values = np.stack([data[c] for c in (*"abmn", "resistivity")])
    fair = np.isfinite(values).all() and np.abs(values[:4]).max() < 1e6
    return data if fair else None


def _tabulate(
    data: np.ndarray, out: dict[str, np.ndarray]
) -> pd.DataFrame:
    # Decimal numbers: 0.6 and not 0.6000000238.
    frame = pd.DataFrame(
        {
            c: [float(str(v)) for v in values]
            for c, values in out.items()
        }
    )
    frame["date"] = pd.to_datetime(
        data["date"].astype(float), unit="D", origin=_FIRST_DAY
    ).round("s")
    frame = frame[_COLUMNS]
    decays = _read_decays(data)
    if len(decays.columns):
        # With IP, this is the deviation of the chargeability, and the
        # file does not have that of the resistivity.
        frame = frame.rename(columns={"deviation": "ip_deviation"})
    return pd.concat([frame, decays], axis=1)


def _read_decays(data: np.ndarray) -> pd.DataFrame:
    """Return the chargeability of each window, if it was measured."""
    width = data["width"].astype(float)
    value = data["window"].astype(float)
    good = np.isfinite(width) & (width > 0) & (width < _LONGEST)
    good &= np.isfinite(value)
    # Without IP, the instrument writes widths and only zeros.
    measured = (good & (value != 0)).any(axis=1)
    start = data["delay"].astype(float)
    measured &= np.isfinite(start) & (start >= 0) & (start < _LONGEST)
    plans = np.column_stack([start, np.where(good, width, 0)])
    out = {}
    for plan in np.unique(plans[measured], axis=0):
        rows = measured & (plans == plan).all(axis=1)
        ends = plan[0] + np.cumsum(plan[1:])
        for i in np.flatnonzero(plan[1:]):
            name = name_window(ends[i] - plan[i + 1], ends[i])
            column = out.setdefault(name, np.full(len(data), np.nan))
            column[rows] = [
                float(str(v)) for v in data["window"][rows, i]
            ]
    return pd.DataFrame(out, index=range(len(data)))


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
        if len(values) < _ALWAYS:
            raise SurveyError(
                "This row of Prosys is not complete: "
                f"{row.strip()[:60]}"
            )
        values = [*values[:_ALWAYS], np.nan, 0.0, 0.0, 0.0, 0.0]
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
    far = find_far(places)
    if far.any():
        places = places[:, ~far]
        if _is_half(frame, far):
            return "sounding"
        if np.ptp(places[..., 1]) > _NEAR:
            return "line"
        moved = _same(places - places[:, :1])
        return "profile" if moved else "line"
    sources, receivers = places[:, :2], places[:, 2:]
    middle = sources.mean(axis=1), receivers.mean(axis=1)
    if len(frame) > 1 and _same(sources) and not _same(receivers):
        inside = np.abs(middle[1][:, 0] - middle[0][:, 0])
        half = np.abs(np.diff(sources[0, :, 0]))[0] / 2
        if (inside < half).all():
            return "map"
    # A whole line can be beside the zero of the site.
    if np.ptp(places[..., 1]) > _NEAR:
        return "line"
    if _same(middle[0]) and _same(middle[1] - middle[0][0]):
        apart = np.abs(middle[1] - middle[0]).max()
        if apart < _NEAR:
            return "sounding"
    if _same(places - places[:, :1]):
        return "profile"
    return "line"


def _is_half(frame: pd.DataFrame, far: np.ndarray) -> bool:
    """Say if A moves away from a fixed MN, with B far away."""
    if far.sum() != 1:
        return False
    places = _points(frame)
    pair = [0, 1] if far[:2].any() else [2, 3]
    other = [i for i in range(4) if i not in pair]
    middle = places[:, other].mean(axis=1)
    return _same(middle) and not _same(places[:, pair][:, ~far[pair]])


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
    if "ip_deviation" in frame:
        weak = frame["ip_deviation"] > frame["chargeability"].abs()
        if weak.mean() > _MANY_WEAK:
            out.append(
                f"{weak.sum()} of {len(frame)} chargeabilities "
                "differ between the stacks by more than their own "
                "value. Their resistivity can still be good: use the "
                "step 'ip_errors' of DataProcessor, so that they "
                "count less."
            )
        return out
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


def choose_line(
    frame: pd.DataFrame, line: str | float | None, log: list[str]
) -> pd.DataFrame:
    """Return one line of a file that can hold several ones."""
    if frame.attrs["kind"] not in ("line", "profile"):
        return frame
    far = find_far(_points(frame))
    offsets = frame[["ya", "yb", "ym", "yn"]].loc[:, ~far]
    if np.ptp(offsets.to_numpy(), axis=1).max() > _NEAR:
        raise SurveyError(
            "The electrodes of this file are not on one line."
        )
    names = offsets.iloc[:, 0].map("{:g}".format)
    lines = list(names.unique())
    if line is None:
        if len(lines) > 1:
            some = ", ".join(lines[:9])
            raise SurveyError(
                f"This file has {len(lines)} lines, at y = {some}"
                f"{' and others' if len(lines) > 9 else ''} m. "
                f"Choose one with line={lines[0]}."
            )
        return frame
    wanted = line if isinstance(line, str) else f"{line:g}"
    chosen = names == check_option(wanted, lines, "line")
    if len(lines) > 1:
        log.append(f"Line {wanted}: {chosen.sum()} reading(s).")
    out = frame[chosen].reset_index(drop=True)
    out.attrs = dict(frame.attrs)
    return out


def arrange(
    frame: pd.DataFrame,
    wanted: str,
    log: list[str],
    line: str | float | None = None,
) -> pd.DataFrame:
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
    far = find_far(_points(frame))
    if wanted == "line":
        frame = choose_line(frame, line, log)
        out = frame[
            [*"abmn", "resistivity"]
            + ["chargeability"] * _has_ip(frame)
            + [name for name in OPERATION if name in frame]
            + list(find_windows(frame).index)
        ]
        return leave_far(out, log, far) if far.any() else out
    out = pd.DataFrame(index=frame.index)
    if wanted == "sounding":
        halves = np.abs(a - b) / 2, np.abs(m - n) / 2
        if far.any():
            # Half a Schlumberger array: over layers, one current
            # electrode gives the same resistivity as two.
            pairs = (a, b), (m, n)
            i = 0 if far[:2].any() else 1
            near = pairs[i][int(far[2 * i])]
            away = np.abs(near - np.mean(pairs[1 - i], axis=0))
            halves = away, halves[1 - i]
            log.append(
                f"{'ABMN'[int(np.flatnonzero(far)[0])]} is very far, "
                "so this is half a Schlumberger array. AB/2 is the "
                "distance from the center to the other electrode."
            )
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
        out["station"] = _find_stations(a, b, m, n, far)
        for name in OPERATION:
            if name in frame:
                out[name] = frame[name]
    out["resistivity"] = frame["resistivity"]
    if wanted == "map" and _has_ip(frame):
        out["chargeability"] = frame["chargeability"]
    return out


def _find_stations(
    a: np.ndarray,
    b: np.ndarray,
    m: np.ndarray,
    n: np.ndarray,
    far: np.ndarray,
) -> np.ndarray:
    """Return the middle of MN, or of the whole array."""
    current = np.mean(
        [p for p, f in ((a, far[0]), (b, far[1])) if not f], axis=0
    )
    voltage = np.mean(
        [p for p, f in ((m, far[2]), (n, far[3])) if not f], axis=0
    )
    inside = (np.minimum(a, b) < voltage) & (
        voltage < np.maximum(a, b)
    )
    if not far.any() and inside.all():
        return voltage
    # A dipole-dipole or a pole-dipole sees between both dipoles.
    return (current + voltage) / 2


def _has_ip(frame: pd.DataFrame) -> bool:
    """Say if the chargeability was measured. Without it, all is 0."""
    return bool(
        "chargeability" in frame and frame["chargeability"].any()
    )
