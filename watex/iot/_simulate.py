from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import NDArray
from ..compat.sklearn import SEED, YES_NO, validate_params, whole_from
from ..decorators import with_docs

_PROBES = ("turbidity", "ph", "conductivity", "temperature")
# Measurements in an hour, and hours from one station to the next.
_HOUR, _TRAVEL = 4, 3
# What a pollution does: turbidity and conductivity are multiplied,
# the pH moves.
_KINDS = {
    "mud": (6.0, 1.05, 0.0),
    "acid": (1.3, 1.6, -1.6),
    "salt": (1.1, 1.9, 0.1),
}
# True values of the solutions.
_STANDARDS = {"turbidity": 100.0, "ph": 7.0, "conductivity": 1413.0}
_DIGITS = {
    "turbidity": 1,
    "ph": 2,
    "conductivity": 0,
    "temperature": 1,
    "level": 2,
    "rain": 1,
    "battery": 2,
}


class Station(NamedTuple):
    """What :func:`simulate_station` returns."""

    #: The messages that arrived, one for each measurement.
    records: pd.DataFrame
    #: Readings around each cleaning, as ProbeCorrection needs them.
    visits: pd.DataFrame
    #: The pollutions: start, end, kind, and the site that is first.
    events: pd.DataFrame
    #: Samples of a laboratory, and if they found a pollution.
    samples: pd.DataFrame
    #: The true water, for each date.
    truth: pd.DataFrame


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "days": [whole_from(30)],
        "sites": [whole_from(1, 9)],
        "faults": YES_NO,
        "random_state": SEED,
    }
)
def simulate_station(
    days: int = 90,
    *,
    sites: int = 1,
    faults: bool = True,
    random_state: int | None = 0,
) -> Station:
    """Invent a station on a river, to learn or to test.

    It measures every 15 minutes: turbidity, pH, conductivity,
    temperature, level, rain and battery. Storms bring mud, and about
    two pollutions a month reach the river. A person cleans the
    probes every 15 days.

    Parameters
    ----------
    days : int, default=90
        Length of the record, from the first of June. At least 30.
    sites : int, default=1
        Number of stations, from upstream to downstream, 3 hours
        apart. With more than one, each table has a column ``site``:
        ``"S1"``, ``"S2"``...
    faults : bool, default=True
        Add what happens in the field: dirty and drifting probes, lost
        and repeated messages, a clock that starts again, and a probe
        that is stuck for a day.
    %(random_state)s

    Returns
    -------
    Station
        ``records``, ``visits``, ``events``, ``samples`` and
        ``truth``, five DataFrames that WATex reads.

    Notes
    -----
    Everything is invented, and the pollutions are sudden. Good
    results here promise nothing for a real river.

    Examples
    --------
    >>> import watex as wx
    >>> station = wx.simulate_station(30)
    >>> list(station.events)
    ['start', 'end', 'kind', 'site']
    """
    random = np.random.default_rng(random_state)
    n = 24 * _HOUR * days
    lead = sites * _TRAVEL * _HOUR
    date = pd.date_range("2026-06-01", periods=n, freq="15min")
    base = _river(random, n + lead)
    events = _events(random, n, sites, base["storm"][lead:])
    records, visits, samples, truth = [], [], [], []
    for k in range(sites):
        # The water of the first station passes here later.
        late = lead - k * _TRAVEL * _HOUR
        water = {q: v[late : late + n].copy() for q, v in base.items()}
        for event in events:
            if event["first"] <= k:
                _pollute(water, event, k, n)
        true = pd.DataFrame({"date": date} | water)
        true = true.drop(columns="storm")
        names = list(true.columns[1:])
        true[names] = true[names].round(3)
        seen, notes = _measure(random, true, faults)
        name = f"S{k + 1}"
        lab = _sample(random, date, events, k, n)
        for table, out in (
            (seen, records),
            (notes, visits),
            (lab, samples),
            (true, truth),
        ):
            if sites > 1:
                table.insert(0, "site", name)
            out.append(table)
    table = pd.DataFrame(
        [
            {
                "start": date[e["at"]],
                "end": date[min(e["at"] + e["size"], n) - 1],
                "kind": e["kind"],
                "site": f"S{e['first'] + 1}",
            }
            for e in events
        ],
        columns=["start", "end", "kind", "site"],
    )
    return Station(
        pd.concat(records, ignore_index=True),
        pd.concat(visits, ignore_index=True),
        table,
        pd.concat(samples, ignore_index=True),
        pd.concat(truth, ignore_index=True),
    )


def _wander(
    random: np.random.Generator, n: int, hours: float
) -> NDArray:
    """Return a series that forgets slowly, of variance 1."""
    keep = np.exp(-1 / (hours * _HOUR))
    steps = np.sqrt(1 - keep**2) * random.normal(size=n)
    return _leak(steps, keep)


def _leak(values: NDArray, keep: float) -> NDArray:
    out = np.empty(len(values))
    last = 0.0
    for i, value in enumerate(values):
        last = keep * last + value
        out[i] = last
    return out


def _river(random: np.random.Generator, n: int) -> dict[str, NDArray]:
    """Return the clean water, with its storms."""
    hour = np.arange(n) / _HOUR
    rain = np.zeros(n)
    for start in np.flatnonzero(random.random(n) < 1 / (110 * _HOUR)):
        size = int(random.integers(2, 5 * _HOUR))
        rain[start : start + size] += random.gamma(0.9, 6.0) / _HOUR
    # The river rises some hours after the rain.
    late = np.r_[np.zeros(3 * _HOUR), rain[: n - 3 * _HOUR]]
    storm = _leak(late, np.exp(-1 / (28 * _HOUR)))
    storm = _leak(storm * (1 - np.exp(-1 / 6)), np.exp(-1 / 6))
    day = np.sin(2 * np.pi * (hour - 9) / 24)
    return {
        "turbidity": 14
        * np.exp(0.2 * _wander(random, n, 24 * 15))
        * (1 + 0.5 * storm),
        "ph": 7.1 + 0.12 * day - 0.004 * storm,
        "conductivity": 180
        * np.exp(0.06 * _wander(random, n, 24 * 12))
        / (1 + 0.01 * storm),
        "temperature": 27 + 0.9 * day - np.minimum(0.03 * storm, 2),
        "level": 0.8 + 0.03 * storm,
        "rain": rain,
        "storm": storm,
    }


def _events(
    random: np.random.Generator, n: int, sites: int, storm: NDArray
) -> list[dict]:
    """Place the pollutions, outside the largest storms."""
    week = 7 * 24 * _HOUR
    free = np.flatnonzero(storm < np.quantile(storm, 0.7))
    free = free[(free > week) & (free < n - 2 * 24 * _HOUR)]
    out: list[dict] = []
    wanted = max(1, round(n / (15 * 24 * _HOUR)))
    for at in random.permutation(free):
        if all(abs(at - e["at"]) > 3 * 24 * _HOUR for e in out):
            out.append(
                {
                    "at": int(at),
                    "size": int(random.integers(4, 14) * _HOUR),
                    "kind": str(random.choice(list(_KINDS))),
                    "first": int(random.integers(0, sites)),
                }
            )
        if len(out) == wanted:
            break
    return sorted(out, key=lambda e: e["at"])


def _pollute(
    water: dict[str, NDArray], event: dict, site: int, n: int
) -> None:
    """Add a pollution, weaker at each station below the first."""
    down = site - event["first"]
    start = event["at"] + down * _TRAVEL * _HOUR
    size = event["size"]
    place = np.arange(size)
    # It comes in half an hour, and leaves as slowly.
    shape = np.minimum(1, np.minimum(place + 1, size - place) / 3)
    shape = shape * 0.75**down
    inside = slice(start, min(start + size, n))
    shape = shape[: max(inside.stop - start, 0)]
    mud, salt, acid = _KINDS[event["kind"]]
    water["turbidity"][inside] *= 1 + (mud - 1) * shape
    water["conductivity"][inside] *= 1 + (salt - 1) * shape
    water["ph"][inside] += acid * shape


def _measure(
    random: np.random.Generator, true: pd.DataFrame, faults: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return what the station sent, and the notes of the visits."""
    n = len(true)
    seen = true.copy()
    noise = {"turbidity": 0.03, "conductivity": 0.005}
    for name, size in noise.items():
        seen[name] *= np.exp(size * random.normal(size=n))
    seen["ph"] += 0.015 * random.normal(size=n)
    seen["temperature"] += 0.05 * random.normal(size=n)
    hour = np.arange(n) / _HOUR
    seen["battery"] = 3.9 + 0.15 * np.sin(2 * np.pi * (hour - 11) / 24)
    step = 15 * 24 * _HOUR
    stops = np.arange(step, n + 1, step) - 1
    rows = []
    begin = 0
    for stop in stops:
        share = np.linspace(0, 1, stop - begin + 1)
        # Dirt hides light: the turbidity rises. The pH drifts.
        dirt = random.uniform(0.05, 0.35) if faults else 0.0
        drift = random.uniform(-0.05, 0.05) if faults else 0.0
        slow = random.uniform(0.1, 0.45) if faults else 0.0
        part = slice(begin, stop + 1)
        for name, move in (
            ("turbidity", (1 + dirt * share) * (1 + drift * share)),
            ("conductivity", 1 - 0.4 * dirt * share),
        ):
            values = seen[name].to_numpy(copy=True)
            values[part] *= move
            seen[name] = values
        values = seen["ph"].to_numpy(copy=True)
        values[part] -= slow * share
        seen["ph"] = values
        now = true.iloc[stop]
        errors = {
            "turbidity": (1 + dirt, 1 + drift),
            "conductivity": (1 - 0.4 * dirt, 1.0),
        }
        for name in ("turbidity", "ph", "conductivity"):
            water, solution = now[name], _STANDARDS[name]
            if name == "ph":
                clean, reading = water - slow, solution - slow
                before = clean
            else:
                by_dirt, by_drift = errors[name]
                clean = water * by_drift
                before, reading = clean * by_dirt, solution * by_drift
            digits = _DIGITS[name]
            rows.append(
                {
                    "date": now["date"],
                    "quantity": name,
                    "before": round(before, digits),
                    "after": round(clean, digits),
                    "standard": solution,
                    "reading": round(reading, digits),
                }
            )
        begin = stop + 1
    names = list(_DIGITS)
    seen[names] = seen[names].round(_DIGITS)
    if faults:
        seen = _spoil(random, seen)
    return seen.reset_index(drop=True), pd.DataFrame(rows)


def _spoil(
    random: np.random.Generator, seen: pd.DataFrame
) -> pd.DataFrame:
    """Lose, repeat and damage some messages."""
    n = len(seen)
    day = 24 * _HOUR
    at = int(random.integers(int(0.4 * n), int(0.5 * n)))
    values = seen["conductivity"].to_numpy(copy=True)
    values[at : at + day] = values[at]
    seen["conductivity"] = values
    kept = random.random(n) > 0.01
    # No network during some hours, and nothing was stored.
    hole = int(random.integers(int(0.6 * n), int(0.7 * n)))
    kept[hole : hole + 10 * _HOUR] = False
    silent = random.choice(n, max(3, n // 1500), replace=False)
    values = seen["temperature"].to_numpy(copy=True)
    values[silent] = -127.0
    seen["temperature"] = values
    out = seen[kept]
    again = out.iloc[random.choice(len(out), 20, replace=False)]
    clock = out.iloc[[len(out) // 3]].copy()
    clock["date"] = pd.Timestamp("1970-01-01 00:00:08")
    return pd.concat([out, again, clock])


def _sample(
    random: np.random.Generator,
    date: pd.DatetimeIndex,
    events: list[dict],
    site: int,
    n: int,
) -> pd.DataFrame:
    """Take a sample each week, and one in most pollutions."""
    bad = np.zeros(n, dtype=bool)
    at = list(range(9 * _HOUR, n, 7 * 24 * _HOUR))
    for event in events:
        if event["first"] > site:
            continue
        down = site - event["first"]
        start = event["at"] + down * _TRAVEL * _HOUR
        bad[start : start + event["size"]] = True
        if random.random() < 0.8:
            at.append(min(start + 2 * _HOUR, n - 1))
    at = np.unique(at)
    return pd.DataFrame({"date": date[at], "confirmed": bad[at]})
