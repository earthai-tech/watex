"""Figures of the page "Dose of coagulant for a flood tonight"."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
NOW = pd.Timestamp("2026-12-29 14:00")
BLUE, ORANGE, GREEN = "#15458f", "#d9730d", "#1a9e77"


def save(figure, name):
    """Save a figure where the page looks for it."""
    dress(figure)
    file = IMAGES / "examples" / name
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def show_hours(ax):
    """Write the hours under an axis."""
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(axis="y", alpha=0.3)


def make_forecast(plant, storm):
    """The river before and after the forecast."""
    figure, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    river = plant.records.set_index("date")["turbidity"]
    hour = pd.Timedelta("1h")
    before = river[NOW - 10 * hour : NOW]
    after = river[NOW : NOW + 10 * hour]
    ax.plot(before, color=BLUE, lw=2, label="Known at 14:00")
    ax.plot(after, color=BLUE, ls=":", lw=2, label="After")
    found = storm.predict().iloc[0]
    size = [
        [found["forecast"] - found["low"]],
        [found["high"] - found["forecast"]],
    ]
    ax.errorbar(
        [found["date"]],
        [found["forecast"]],
        yerr=size,
        fmt="o",
        color=ORANGE,
        ms=9,
        capsize=6,
        lw=2,
        label="Forecast for 18:00",
    )
    ax.set(ylabel="Raw turbidity (NTU)", ylim=(0, None))
    show_hours(ax)
    ax.legend(loc="upper left")
    save(figure, "flood_forecast.png")


def make_doses(plant, advisor):
    """The doses of the night, and the water after settling."""
    figure, (top, low) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, layout="constrained"
    )
    end = NOW + pd.Timedelta("10h")
    night = plant.records.set_index("date")[NOW:end]
    advice = advisor.advise(night[["turbidity"]])
    best = plant.truth.set_index("date")["dose"][NOW:end]
    top.step(
        night.index,
        night["dose"],
        where="post",
        color=ORANGE,
        lw=2,
        label="Applied by the operator",
    )
    top.fill_between(
        night.index,
        advice["low"],
        advice["high"],
        color=BLUE,
        alpha=0.15,
        lw=0,
    )
    top.plot(advice["dose"], color=BLUE, lw=2, label="Advised")
    top.plot(best, "--", color=GREEN, lw=2, label="Best (known here)")
    top.set(ylabel="Dose (mg/L)", ylim=(0, None))
    top.legend(loc="lower right")
    low.plot(night["settled_turbidity"], color=ORANGE, lw=2)
    low.axhline(5, color="0.4", ls="--")
    low.text(night.index[0], 5.6, "goal")
    low.set(ylabel="Settled turbidity (NTU)", ylim=(0, None))
    show_hours(top)
    show_hours(low)
    save(figure, "flood_doses.png")


def main():
    """Learn from the book before 14:00, and draw the night."""
    plant = wx.simulate_plant(365)
    book, jars, hand = (t[t["date"] <= NOW] for t in plant[:3])
    check = wx.SensorCheck(limits={"turbidity": (0, 1000)})
    check.fit(book, samples=hand)
    make_forecast(plant, wx.TurbidityForecast("4h").fit(check.clean_))
    tests = wx.JarTest(goal=5).fit(jars)
    advisor = wx.DoseAdvisor(correction="none").fit(tests)
    make_doses(plant, advisor)


if __name__ == "__main__":
    main()
