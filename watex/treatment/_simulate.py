from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import NDArray
from ..compat.sklearn import SEED, YES_NO, validate_params, whole_from
from ..decorators import with_docs

# Settled turbidity of the best jars, and the goal of the plant (NTU).
_CLEAR, _GOAL = 1.0, 5.0
# Hours that the rain needs to reach the plant, and that a flood lasts.
_DELAY, _FLOOD = 5, 30


class Plant(NamedTuple):
    """What :func:`simulate_plant` returns."""

    #: One row for each hour, as the sensors and the pump wrote them.
    records: pd.DataFrame
    #: One row for each jar.
    jars: pd.DataFrame
    #: The raw water that a person measured by hand.
    samples: pd.DataFrame
    #: The true values: raw water and best dose, for each hour.
    truth: pd.DataFrame


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "days": [whole_from(30)],
        "faults": YES_NO,
        "random_state": SEED,
    }
)
def simulate_plant(
    days: int = 180,
    *,
    faults: bool = True,
    random_state: int | None = 0,
) -> Plant:
    """Invent a plant on a tropical river, to learn or to test.

    The rain upstream reaches the plant some hours later, with mud
    and with less alkalinity. The operators do a jar test every three
    days, and one more in a flood. Between two tests, they keep their
    dose.

    Parameters
    ----------
    days : int, default=180
        Length of the record, from the first of May. At least 30.
    faults : bool, default=True
        Add the usual faults of the sensors: a turbidity stuck for
        two days, one that cannot go above 1000 NTU, some jumps, and
        a pH that drifts.
    %(random_state)s

    Returns
    -------
    Plant
        ``records``, ``jars``, ``samples`` and ``truth``, four
        DataFrames that the readers of WATex accept.

    Notes
    -----
    Everything is invented. The doses have the size of those of the
    literature for aluminium sulfate, but no real plant follows these
    rules. Use it to learn the tools, never to choose a dose.

    Examples
    --------
    >>> import watex as wx
    >>> plant = wx.simulate_plant(days=60)
    >>> len(plant.records), plant.jars["test"].nunique()
    (1440, 33)
    >>> jars = wx.JarTest().fit(plant.jars)
    """
    random = np.random.default_rng(random_state)
    n = 24 * days
    date = pd.date_range("2026-05-01", periods=n, freq="h")
    hour = np.arange(n)
    rain = _rain(random, n)
    # A storm on wet ground brings mud, then the river gets clear.
    flood = np.zeros(n)
    for i in range(1, n):
        late = rain[i - _DELAY] if i >= _DELAY else 0.0
        flood[i] = np.exp(-1 / _FLOOD) * flood[i - 1] + late
    slow = _wander(random, n, 24 * 20)
    turbidity = 25 * np.exp(0.15 * slow) * (1 + 0.6 * flood)
    turbidity *= np.exp(0.04 * _wander(random, n, 6))
    alkalinity = 55 * np.exp(0.12 * _wander(random, n, 24 * 15))
    alkalinity /= 1 + 0.006 * flood
    ph = 6.9 + 0.5 * np.log10(alkalinity / 55)
    ph += 0.06 * np.sin(2 * np.pi * (hour - 9) / 24)
    temperature = 27 + 0.7 * np.sin(2 * np.pi * (hour - 9) / 24)
    temperature -= np.minimum(0.02 * flood, 2)
    conductivity = 1.6 * alkalinity + 25
    best = _best_dose(turbidity, alkalinity)
    best *= np.exp(0.08 * _wander(random, n, 24 * 10))
    truth = pd.DataFrame(
        {
            "date": date,
            "turbidity": turbidity,
            "ph": ph,
            "conductivity": conductivity,
            "temperature": temperature,
            "alkalinity": alkalinity,
            "dose": best,
        }
    )
    jars, dose = _operate(random, truth)
    settled = _mix(_settle(turbidity, dose, best))
    settled *= np.exp(0.08 * random.normal(size=n))
    records = pd.DataFrame(
        {
            "date": date,
            "rain": rain.round(1),
            "turbidity": turbidity
            * np.exp(0.02 * random.normal(size=n)),
            "ph": ph + 0.02 * random.normal(size=n),
            "conductivity": conductivity
            * np.exp(0.01 * random.normal(size=n)),
            "temperature": temperature + 0.05 * random.normal(size=n),
            "dose": dose,
            "settled_turbidity": settled,
            # More water in the morning and in the evening.
            "flow": 400 + 60 * np.sin(4 * np.pi * (hour - 4) / 24),
        }
    )
    records["turbidity"] = _three_digits(records["turbidity"])
    if faults:
        _spoil(random, records)
    at = np.arange(9, n, 24 * 3)
    samples = pd.DataFrame(
        {
            "date": date[at],
            "turbidity": _three_digits(
                turbidity[at]
                * np.exp(0.04 * random.normal(size=len(at)))
            ),
            "ph": (ph[at] + 0.04 * random.normal(size=len(at))).round(
                2
            ),
            "alkalinity": alkalinity[at].round(),
        }
    )
    digits = {
        "ph": 2,
        "conductivity": 0,
        "temperature": 1,
        "dose": 0,
        "settled_turbidity": 1,
        "flow": 0,
    }
    numbers = list(truth.columns[1:])
    truth[numbers] = truth[numbers].round(3)
    return Plant(records.round(digits), jars, samples, truth)


def _rain(random: np.random.Generator, n: int) -> NDArray:
    """Return showers of some hours (mm/h)."""
    rain = np.zeros(n)
    for start in np.flatnonzero(random.random(n) < 1 / 90):
        size = int(random.integers(1, 6))
        rain[start : start + size] += random.gamma(0.8, 8.0)
    return rain


def _wander(
    random: np.random.Generator, n: int, memory: float
) -> NDArray:
    """Return a series that forgets slowly, of variance 1."""
    keep = np.exp(-1 / memory)
    steps = np.sqrt(1 - keep**2) * random.normal(size=n)
    out = np.empty(n)
    out[0] = random.normal()
    for i in range(1, n):
        out[i] = keep * out[i - 1] + steps[i]
    return out


def _best_dose(turbidity: NDArray, alkalinity: NDArray) -> NDArray:
    return 2.4 * turbidity**0.48 * (alkalinity / 55) ** 0.3


def _settle(
    turbidity: NDArray, dose: NDArray, best: NDArray
) -> NDArray:
    """Return the settled turbidity: the goal at the best dose.

    With far too much product, the particles repel each other again.
    """
    share = dose / best
    left = np.maximum(turbidity / _CLEAR - 1, 0)
    fall = np.log(np.maximum(left, 4.01) / (_GOAL / _CLEAR - 1))
    out = _CLEAR * (1 + left * np.exp(-fall * share**1.5))
    return out * (1 + 1.5 * np.maximum(share - 2.3, 0))


def _mix(water: NDArray, hours: float = 3) -> NDArray:
    """Mix the water in the settling tank, which holds some hours."""
    keep, out = np.exp(-1 / hours), water.copy()
    for i in range(1, len(out)):
        out[i] = keep * out[i - 1] + (1 - keep) * water[i]
    return out


def _operate(
    random: np.random.Generator, truth: pd.DataFrame
) -> tuple[pd.DataFrame, NDArray]:
    """Do the jar tests, and dose from the last one."""
    n = len(truth)
    turbidity = truth["turbidity"].to_numpy()
    best = truth["dose"].to_numpy()
    dose, rows = np.zeros(n), []
    now, last, seen, number = 1.15 * best[0], -72, turbidity[0], 0
    for i in range(n):
        # One test every three days at 8 h, one more in a flood.
        usual = i % 24 == 8 and i - last >= 48
        jump = turbidity[i] > 2.5 * seen and i - last >= 6
        if usual or jump:
            number, last, seen = number + 1, i, turbidity[i]
            guess = max(5.0, 5 * round(now * (1.8 if jump else 1) / 5))
            tried = np.unique(
                np.round(
                    guess * np.array([0.4, 0.7, 1, 1.3, 1.7, 2.2])
                )
            )
            found = _settle(turbidity[i], tried, best[i])
            found *= np.exp(0.06 * random.normal(size=len(tried)))
            for product, water in zip(tried, found, strict=True):
                rows.append(
                    {
                        "test": number,
                        "date": truth["date"][i],
                        "turbidity": _three_digits(turbidity[i]),
                        "ph": round(truth["ph"][i], 1),
                        "temperature": round(
                            truth["temperature"][i], 1
                        ),
                        "conductivity": round(
                            truth["conductivity"][i]
                        ),
                        "alkalinity": round(truth["alkalinity"][i]),
                        "dose": product,
                        "settled_turbidity": round(water, 1),
                    }
                )
            reached = tried[found <= _GOAL]
            # The operators add a margin.
            now = 1.1 * (reached[0] if len(reached) else tried[-1])
        dose[i] = now
    return pd.DataFrame(rows), dose


def _three_digits(values):
    """Round as the display of a turbidity meter."""
    values = np.asarray(values, dtype=float)
    power = np.floor(np.log10(values)) - 2
    out = np.round(values / 10.0**power) * 10.0**power
    out = np.round(out, 2)
    return out.item() if out.ndim == 0 else out


def _spoil(random: np.random.Generator, records: pd.DataFrame) -> None:
    """Add the faults of the sensors, in place."""
    n = len(records)
    turbidity = records["turbidity"].to_numpy(copy=True)
    start = int(0.35 * n)
    turbidity[start : start + 48] = turbidity[start]
    at = random.choice(np.arange(10, start - 10), 6, replace=False)
    turbidity[at] *= random.uniform(6, 15, 6)
    records["turbidity"] = np.minimum(turbidity.round(2), 1000.0)
    late = np.maximum(np.arange(n) - n // 2, 0) / (n / 2)
    records["ph"] += 0.6 * late
