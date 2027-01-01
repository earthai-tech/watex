from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..compat.sklearn import SEED, validate_params, whole_from
from ..decorators import with_docs

#: Months with rain on the coast of West Africa.
_WET = (5, 6, 7, 10, 11)
# Substance: (usual value in the dry season, wet over dry, spread of
# the logarithm, detection limit, digits). In mg/L, µS/cm, NTU.
_LAWS = {
    "arsenic": (0.012, 2.5, 0.35, 0.001, 4),
    "manganese": (0.09, 1.8, 0.35, 0.005, 3),
    "iron": (0.5, 1.6, 0.45, 0.02, 2),
    "cadmium": (0.0004, 1.3, 0.4, 0.0005, 5),
    "lead": (0.002, 1.3, 0.35, 0.001, 4),
    "cyanide": (0.004, 1.0, 0.5, 0.005, 3),
    "nitrate": (22.0, 1.3, 0.25, 0.5, 1),
    "sulfate": (120.0, 0.8, 0.15, 1.0, 0),
    "fluoride": (0.4, 0.9, 0.15, 0.1, 2),
    "calcium": (52.0, 0.85, 0.1, 0.5, 1),
    "magnesium": (18.0, 0.85, 0.1, 0.5, 1),
    "sodium": (30.0, 0.8, 0.12, 0.5, 1),
    "bicarbonate": (135.0, 0.85, 0.1, 5.0, 0),
    "chloride": (16.0, 0.9, 0.15, 0.5, 1),
    "conductivity": (560.0, 0.85, 0.08, 1.0, 0),
    "turbidity": (12.0, 4.0, 0.6, 0.1, 1),
}


class MineWater(NamedTuple):
    """What :func:`simulate_mine_water` returns."""

    #: One row for each sample sent to the laboratory.
    samples: pd.DataFrame
    #: Water pumped out of the mine, one row for each day (m3/day).
    flow: pd.DataFrame
    #: Treated water, one row for each daily batch.
    batches: pd.DataFrame
    #: The true quality, one row for each day.
    truth: pd.DataFrame


@with_docs(SHARED_DOCS)
@validate_params(
    {
        "days": [whole_from(60)],
        "every": [whole_from(1)],
        "random_state": SEED,
    }
)
def simulate_mine_water(
    days: int = 365,
    *,
    every: int = 30,
    random_state: int | None = 0,
) -> MineWater:
    """Invent the water pumped out of a mine, to learn or to test.

    An open pit under a tropical climate. In the wet season, more
    water comes in, with more mud, arsenic and manganese.

    Parameters
    ----------
    days : int, default=365
        Length of the record, from the first of January. At least 60.
    every : int, default=30
        Days between two samples sent to the laboratory.
    %(random_state)s

    Returns
    -------
    MineWater
        ``samples``, ``flow``, ``batches`` and ``truth``, four
        DataFrames that the methods of WATex accept.

    Notes
    -----
    Everything is invented. No real mine has this water. Use it to
    learn the tools, never to design a plant.

    Examples
    --------
    >>> import watex as wx
    >>> mine = wx.simulate_mine_water()
    >>> len(mine.samples), len(mine.flow)
    (13, 365)
    """
    random = np.random.default_rng(random_state)
    date = pd.date_range("2026-01-01", periods=days, freq="D")
    wet = date.month.isin(_WET)
    truth = pd.DataFrame({"date": date})
    for name, (usual, ratio, spread, _, _) in _LAWS.items():
        middle = usual * np.where(wet, ratio, 1.0)
        truth[name] = middle * random.lognormal(0, spread, days)
    truth["ph"] = np.where(wet, 6.5, 6.9) + random.normal(
        0, 0.15, days
    )
    truth["e_coli"] = random.poisson(np.where(wet, 40, 8))
    flow = 620 * np.where(wet, 1.35, 1.0)
    flow = flow * random.lognormal(0, 0.08, days)
    samples = truth.iloc[::every].reset_index(drop=True)
    samples.insert(0, "site", "Pit")
    for name, (_, _, _, least, digits) in _LAWS.items():
        values = samples[name].round(digits)
        text = [
            f"<{least:g}" if v < least else float(v) for v in values
        ]
        samples[name] = text
    samples["ph"] = samples["ph"].round(1)
    return MineWater(
        samples=samples,
        flow=pd.DataFrame({"date": date, "flow": flow.round(0)}),
        batches=_batches(random, date),
        truth=truth,
    )


def _batches(
    random: np.random.Generator, date: pd.DatetimeIndex
) -> pd.DataFrame:
    """Return the treated water, with some bad days."""
    n = len(date)
    table = pd.DataFrame(
        {
            "site": date.strftime("%Y-%m-%d"),
            "arsenic": 0.003 * random.lognormal(0, 0.3, n),
            "turbidity": 0.4 * random.lognormal(0, 0.25, n),
            "ph": 7.2 + random.normal(0, 0.1, n),
            "chlorine": 0.6 * random.lognormal(0, 0.15, n),
            "e_coli": np.zeros(n),
        }
    ).round({"arsenic": 4, "turbidity": 2, "ph": 1, "chlorine": 2})
    days = random.permutation(n)
    # The adsorption is tired, the chlorine is empty, no analysis.
    worn, empty, lost = days[:3], days[3:6], days[6:12]
    table.loc[worn, "arsenic"] = [0.014, 0.021, 0.012]
    table.loc[empty, "chlorine"] = 0.05
    table.loc[empty[:1], "e_coli"] = 6
    table.loc[lost, "arsenic"] = np.nan
    return table
