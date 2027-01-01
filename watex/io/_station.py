from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import SurveyLike
from ..compat.sklearn import DURATION, YES_NO, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..utils.validation import check_option
from ._plant import _find, _plain, _to_values
from ._river import to_dates
from ._table import read_table

#: What the probes of a station measure in the water.
PROBES = (
    "turbidity",
    "ph",
    "conductivity",
    "temperature",
    "dissolved_oxygen",
    "chlorine",
)
#: What helps to understand them.
AROUND = ("level", "flow", "rain", "battery")
_JSON = {".json", ".jsonl", ".ndjson"}
# Columns with a parameter on each row, as many platforms export.
_NAMES = ("parameter", "parametre", "quantity", "key", "variable")
_VALUES = ("value", "valeur", "val")
_SITES = (
    "site",
    "station",
    "stationid",
    "stationname",
    "device",
    "deviceid",
    "devicename",
    "nodeid",
)
_SPELLINGS = {
    "date": (
        "ts",
        "timestamputc",
        "receivedat",
        "createdat",
        "epoch",
        "heure",
        "datetimelocal",
    ),
    "turbidity": ("turbidityntu", "turbntu", "ntu"),
    "ph": ("phvalue", "phwater"),
    "conductivity": (
        "conductance",
        "specificconductance",
        "ecuscm",
        "conductivityuscm",
    ),
    "temperature": (
        "temp",
        "tempc",
        "watertemp",
        "watertemperature",
        "temperatureeau",
        "temperaturedeleau",
        "temperaturec",
        "t°",
    ),
    "dissolved_oxygen": ("do", "odo", "oxygenedissous", "oxygen"),
    "chlorine": ("freechlorine", "chlorelibre", "chlore"),
    "level": (
        "waterlevel",
        "stage",
        "niveau",
        "niveaudeau",
        "hauteurdeau",
        "waterdepth",
    ),
    "battery": (
        "vbat",
        "batt",
        "batteryvoltage",
        "batteryv",
        "batterie",
        "tensionbatterie",
    ),
}
# A board writes these when a probe does not answer.
_NO_ANSWER = (-127.0, -99.0, -999.0, -9999.0, -99.99, -999.99)
# A clock that lost its battery starts again in 1970 or in 2000.
_OLDEST = pd.Timestamp("2001-01-01")


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "site": [str, None],
        "every": [*DURATION, None],
        "day_first": [*YES_NO, None],
    }
)
def read_station(
    data: SurveyLike | Sequence[Mapping[str, Any]],
    *,
    site: str | None = None,
    every: str | None = None,
    day_first: bool | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Read the messages of a station that measures the water.

    A station sends its messages again when the network comes back,
    its clock can start again from 1970, and a probe that does not
    answer gives -127. WATex cleans this, and counts what arrived.

    Parameters
    ----------
    data : path, DataFrame or list of dict
        A CSV or Excel file, a JSON file, or the messages themselves.
        A JSON file holds a list, or one message on each line. A
        table with one row for each parameter is accepted too.
    site : str, optional
        Keep only this station. By default, all of them.
    every : str, optional
        Time between two measurements, such as ``"15min"``. By
        default, the most usual one of the file.
    day_first : bool, optional
        True if 06/04/2026 is 6 April, False if it is 4 June. By
        default, WATex finds it from the order of the dates.
    %(columns)s
    %(sheet)s

    Returns
    -------
    DataFrame
        ``site`` if the file has it, ``date``, then the columns
        found: ``turbidity`` (NTU), ``ph``, ``conductivity``
        (µS/cm), ``temperature`` (°C), ``dissolved_oxygen`` and
        ``chlorine`` (mg/L), ``level``, ``flow``, ``rain`` and
        ``battery`` in your units. Other columns with numbers keep
        their name. What WATex decided is in ``frame.attrs["log"]``.
        ``frame.attrs["received"]`` gives, for each station, the part
        of the expected messages that arrived, and
        ``frame.attrs["every"]`` the time between two of them.

    See Also
    --------
    watex.WaterWatch : Follow the water, and give the alerts.
    watex.SensorCheck : Find the values that a probe got wrong.

    Notes
    -----
    A date written as a number is read as the seconds, or the
    milliseconds, since 1970. Two messages with the same date become
    one: the last value that is not missing is kept.

    A date before 2001 comes from a clock that started again. Nothing
    says the true date, so these rows are removed.

    Examples
    --------
    >>> import watex as wx
    >>> messages = [
    ...     {"ts": "2026-08-01 10:00", "pH": 7.1, "turb": 12},
    ...     {"ts": "2026-08-01 10:15", "pH": 7.1, "turb": 13},
    ...     {"ts": "2026-08-01 10:15", "pH": 7.1, "turb": 13},
    ...     {"ts": "2026-08-01 10:45", "pH": 7.0, "turb": -127},
    ... ]
    >>> water = wx.read_station(messages, every="15min")
    >>> len(water), water.attrs["received"]["station"]
    (3, 0.75)
    """
    log: list[str] = []
    table = _open(data, sheet, log)
    known_steps = {}
    if isinstance(data, pd.DataFrame) and every is None:
        # A table that was read before keeps its time step.
        known_steps = dict(data.attrs.get("every", {}))
    place = _find_place(table, columns)
    table = _widen(table, place)
    given = {k: v for k, v in (columns or {}).items() if v != "site"}
    found = _find(
        table, ["date"], (*PROBES, *AROUND), given, log, _SPELLINGS
    )
    out = pd.DataFrame(
        {"date": _read_dates(table[found["date"]], day_first, log)}
    )
    if place is not None:
        out.insert(0, "site", table[place].map(_as_name))
    for name in (*PROBES, *AROUND):
        if name in found:
            out[name] = _to_values(table[found[name]], name, log)
    used = {*found.values(), place}
    for name in table:
        if name not in used and pd.api.types.is_numeric_dtype(
            table[name]
        ):
            out[str(name)] = table[name].to_numpy(dtype=float)
    first = 1 if place is None else 2
    if out.shape[1] == first:
        raise SurveyError(
            "The table has dates but no measurement. Columns are: "
            f"{', '.join(map(str, table.columns))}. Name them with "
            "columns={'your column': 'turbidity'}."
        )
    if site is not None:
        known = [] if place is None else out["site"].unique().tolist()
        check_option(site, known, "site")
        out = out[out["site"] == site]
    return _clean(
        out, list(out.columns[first:]), every, known_steps, log
    )


def one_site(frame: pd.DataFrame, option: str = "site") -> Any:
    """Check that a table has one station, and return its name."""
    if "site" not in frame:
        return None
    names = frame["site"].unique().tolist()
    if len(names) > 1:
        raise SurveyError(
            f"The table has {len(names)} stations. Choose one with "
            f"`{option}`: {', '.join(map(repr, names[:8]))}."
        )
    return names[0]


def _open(
    data: Any, sheet: str | int | None, log: list[str]
) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        kept = data.attrs
        table, more = read_table(data, sheet=sheet)
        table.attrs = {}
        log += [*kept.get("log", []), *more]
        return table
    if isinstance(data, (str, Path)):
        path = Path(data)
        if path.suffix.lower() not in _JSON:
            table, more = read_table(path, sheet=sheet)
            log += more
            return table
        data = _load_json(path, log)
    if isinstance(data, Mapping):
        data = [data]
    try:
        rows = [dict(row) for row in data]
    except (TypeError, ValueError):
        raise SurveyError(
            "Give a file, a DataFrame, or a list of messages such as "
            '[{"date": "2026-08-01 10:00", "ph": 7.1}].'
        ) from None
    if not rows:
        raise SurveyError("There is no message.")
    table = pd.json_normalize(rows, sep=".")
    # {"ts": ..., "values": {"ph": 7.1}} has its names one step down.
    short = [str(c).rsplit(".", 1)[-1] for c in table]
    if len(set(short)) == len(short):
        table.columns = short
    return table


def _load_json(path: Path, log: list[str]) -> Any:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    rows, lost = [], 0
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = None
        if isinstance(row, Mapping):
            rows.append(row)
        else:
            lost += 1
    if not rows:
        raise SurveyError(f"{path.name!r} has no JSON message.")
    if lost:
        log.append(
            f"{lost} line(s) are not complete messages, and were "
            "left out."
        )
    return rows


def _find_place(
    table: pd.DataFrame, columns: Mapping[str, str] | None
) -> Any:
    """Return the column with the name of the station, or None."""
    for given, name in (columns or {}).items():
        if name == "site":
            if given not in table:
                raise SurveyError(f"Column {given!r} not found.")
            return given
    taken = set(columns or {})
    for name in table:
        if _plain(name) in _SITES and name not in taken:
            return name
    return None


def _widen(table: pd.DataFrame, place: Any) -> pd.DataFrame:
    """Give one column to each parameter of a long table."""
    plain = {_plain(c): c for c in table}
    name = next((plain[n] for n in _NAMES if n in plain), None)
    value = next((plain[n] for n in _VALUES if n in plain), None)
    if name is None or value is None:
        return table
    left = [
        c
        for c in table
        if _plain(c) in ("date", "datetime", "timestamp", "time")
        or _plain(c) in _SPELLINGS["date"]
    ]
    if not left:
        return table
    keys = [left[0], *([place] if place is not None else [])]
    wide = (
        table.groupby([*keys, name], sort=False)[value]
        .last()
        .unstack(name)
        .reset_index()
    )
    wide.columns.name = None
    return wide


def _as_name(value: Any) -> str:
    """Write the station 3.0 of a spreadsheet as 3."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def _read_dates(
    column: pd.Series, day_first: bool | None, log: list[str]
) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(column):
        return to_dates(column, day_first, log)
    size = column.abs().median()
    if not size > 1e6:
        raise SurveyError(
            f"The date {column.iloc[0]!r} cannot be read. Write it "
            "such as 2026-08-01 10:00, or as seconds since 1970."
        )
    unit = "ms" if size > 1e11 else "s"
    word = "milliseconds" if unit == "ms" else "seconds"
    log.append(f"The dates were read as {word} since 1970 (UTC).")
    out = pd.to_datetime(column, unit=unit, errors="coerce")
    return out.astype("datetime64[ns]")


def _clean(
    out: pd.DataFrame,
    names: list[str],
    every: str | None,
    known: Mapping[str, pd.Timedelta],
    log: list[str],
) -> pd.DataFrame:
    """Remove repeated messages, wrong clocks and silent probes."""
    lost = out["date"].isna()
    old = out["date"] < _OLDEST
    if lost.any():
        log.append(f"{lost.sum()} message(s) have no date.")
    if old.any():
        log.append(
            f"{old.sum()} message(s) come from a clock that started "
            "again, and were removed. Their true date is not known."
        )
    out = out[~lost & ~old].copy()
    if out.empty:
        raise SurveyError("No message has a date that can be used.")
    silent = out[names].isin(_NO_ANSWER)
    if silent.to_numpy().any():
        some = [n for n in names if silent[n].any()]
        log.append(
            f"{int(silent.to_numpy().sum())} value(s) such as -127 "
            f"mean that a probe did not answer ({', '.join(some)}), "
            "and are missing."
        )
        out[names] = out[names].mask(silent)
    keys = ["site", "date"] if "site" in out else ["date"]
    again = out.duplicated(keys).sum()
    if again:
        log.append(
            f"{again} message(s) came more than once, and were joined."
        )
        out = out.groupby(keys, sort=False, as_index=False).last()
    out = out.sort_values(keys, kind="stable").reset_index(drop=True)
    parts = (
        dict(list(out.groupby("site", sort=False)["date"]))
        if "site" in out
        else {"station": out["date"]}
    )
    received, steps = {}, {}
    for place, dates in parts.items():
        gaps = dates.diff().dropna()
        if every is not None:
            step = pd.Timedelta(every)
        elif pd.notna(known.get(place, pd.NaT)):
            step = known[place]
        elif len(gaps):
            # Clocks are some seconds late or early.
            step = gaps.dt.round("1min").mode().iloc[0]
            step = step if step > pd.Timedelta(0) else gaps.median()
        else:
            step = pd.NaT
        steps[place] = step
        if pd.isna(step):
            received[place] = 1.0
            continue
        slots = ((dates - dates.iloc[0]) / step).round()
        expected = int(slots.iloc[-1]) + 1
        received[place] = float(slots.nunique() / expected)
        if received[place] < 0.95:
            word = f"`{place}`: " if "site" in out else ""
            log.append(
                f"{word}{100 * received[place]:.0f} % of the expected "
                f"messages arrived, one every {_say(step)}."
            )
    out.attrs = {
        "log": log,
        "received": received,
        "every": steps,
    }
    return out


def _say(step: pd.Timedelta) -> str:
    """Write a time as a person does."""
    minutes = step / pd.Timedelta("1min")
    if minutes < 120:
        return f"{minutes:g} min"
    return (
        f"{minutes / 60:g} h"
        if minutes < 2880
        else (f"{minutes / 1440:g} days")
    )


def fill_slots(
    frame: pd.DataFrame, step: pd.Timedelta
) -> pd.DataFrame:
    """Put the messages on regular dates, with holes as NaN."""
    start = frame["date"].iloc[0].round(step)
    slot = ((frame["date"] - start) / step).round().astype(int)
    slot -= min(int(slot.iloc[0]), 0)
    names = [n for n in frame if n not in ("date", "site")]
    table = frame[names].groupby(slot.to_numpy()).last()
    table = table.reindex(np.arange(int(slot.iloc[-1]) + 1))
    table.insert(0, "date", start + table.index * step)
    return table.reset_index(drop=True)
