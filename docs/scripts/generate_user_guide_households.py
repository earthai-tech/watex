"""Draw the figures of the pages on households and on trends."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
IMAGES = SOURCE / "images"
DATA = SOURCE / "user_guide" / "hydrogeology" / "data"
SOURCES = ["forage", "puits protégé", "puits non protégé", "marigot"]
# Part of the households with each source, in each village.
VILLAGES = {
    "A": (0.8, 0.15, 0.05, 0.0),
    "B": (0.5, 0.2, 0.2, 0.1),
    "C": (0.3, 0.1, 0.2, 0.4),
}


def make_interviews(n=40):
    """Invent the answers of some households of three villages."""
    random = np.random.default_rng(5)
    parts = []
    for i, (name, chances) in enumerate(VILLAGES.items()):
        people = random.integers(2, 12, n)
        litres = random.lognormal(3.1 - 0.25 * i, 0.4, n)
        parts.append(
            pd.DataFrame(
                {
                    "village": name,
                    "people": people,
                    "source": random.choice(SOURCES, n, p=chances),
                    "collection_time": random.gamma(
                        2, 6 + 6 * i, n
                    ).round(),
                    "volume": (litres * people).round(),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def make_visits():
    """Invent the flow of two boreholes for seven years."""
    random = np.random.default_rng(2)
    dates = pd.date_range("2019-02-15", periods=14, freq="182D")
    years = np.arange(14) / 2
    parts = []
    for name, first, change in (("F1", 6.2, -0.05), ("F2", 4.0, 0.0)):
        season = 1 + 0.08 * np.cos(2 * np.pi * years)
        noise = np.exp(0.05 * random.normal(size=14))
        flow = first * np.exp(change * years) * season * noise
        parts.append(
            pd.DataFrame(
                {
                    "site": name,
                    "date": dates.strftime("%Y-%m-%d"),
                    "flow": flow.round(2),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def save(ax, name):
    """Write a figure of the page."""
    file = IMAGES / "user_guide" / f"{name}.png"
    dress(ax.figure)
    ax.figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def write_files():
    """Write the invented files that a reader can download."""
    DATA.mkdir(exist_ok=True)
    make_interviews().to_csv(DATA / "interviews.csv", index=False)
    make_visits().to_csv(DATA / "visits.csv", index=False)


def make_figures():
    """The ladder, the litres and the change of a flow."""
    people = pd.DataFrame(
        {"site": ["A", "B", "C"], "population": [800, 1900, 2600]}
    )
    survey = wx.HouseholdSurvey().fit(make_interviews(), people)
    save(survey.plot(), "household_ladder")
    save(survey.plot("litres"), "household_litres")
    save(wx.WaterTrend().fit(make_visits()).plot("F1"), "water_trend")


if __name__ == "__main__":
    write_files()
    make_figures()
