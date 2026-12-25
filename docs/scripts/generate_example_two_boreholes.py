"""Figures of the page "Two boreholes that lose their flow"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


FLOWS = np.array([2, 4, 6, 8])
DRAWDOWNS = {
    ("F1", 2018): [1.19, 2.88, 5.06, 7.73],
    ("F1", 2026): [1.77, 5.15, 10.14, 16.73],
    ("F2", 2018): [1.10, 2.64, 4.61, 7.01],
    ("F2", 2026): [2.14, 4.77, 7.89, 11.51],
}
LEVELS = {
    "F1": [10.1, 9.8, 10.2, 10.0, 10.3, 9.9, 10.1, 10.2, 10.0],
    "F2": [10.0, 10.7, 11.2, 12.0, 12.4, 13.2, 13.7, 14.5, 15.0],
}
COLORS = {"F1": "#0b6e99", "F2": "#d9730d"}


def fit_tests():
    """The step tests of both years."""
    return {
        name: wx.StepDrawdownTest().fit(
            pd.DataFrame({"flow": FLOWS, "drawdown": drawdown})
        )
        for name, drawdown in DRAWDOWNS.items()
    }


def make_tests():
    """The specific drawdown, whose line gives the two losses."""
    tests = fit_tests()
    q = np.array([0.01, 9])
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.6), sharey=True, layout="constrained"
    )
    causes = ("the screen is closed", "the aquifer gives less")
    for ax, site, cause in zip(axes, COLORS, causes, strict=True):
        for year, color in ((2018, "0.6"), (2026, COLORS[site])):
            test = tests[site, year]
            ax.plot(
                FLOWS,
                np.array(DRAWDOWNS[site, year]) / FLOWS,
                "o",
                color=color,
                ms=8,
            )
            ax.plot(q, test.predict(q) / q, color=color, label=year)
        ax.set_title(f"{site}: {cause}", loc="left")
        ax.set(xlabel="Flow (m3/h)", xlim=(0, 9), ylim=(0, 2.3))
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("Drawdown / flow (m per m3/h)")
    save(figure, "examples/two_boreholes_tests.png")


def make_levels():
    """The water at rest, each March."""
    years = np.arange(2018, 2027)
    figure, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for site, color in COLORS.items():
        ax.plot(years, LEVELS[site], "o-", color=color, label=site)
    ax.set(ylabel="Depth of the water (m)", ylim=(17, 8))
    ax.set_xticks(years)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(figure, "examples/two_boreholes_levels.png")


def largest_flow(aquifer, well, available):
    """The flow for one hour that leaves water above the pump."""
    q = np.linspace(0, 20, 2001)
    drop = aquifer * q / 3600 + well * (q / 3600) ** 2
    return q[drop <= available].max()


def make_gain():
    """The flow in 2018, now, and after a cleaning."""
    tests = fit_tests()
    names = ("2018", "Now", "After a cleaning")
    colors = ("#c3ced4", "#d9730d", "#1a9e77")
    figure, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for i, site in enumerate(COLORS):
        new, now = tests[site, 2018], tests[site, 2026]
        room = 27 - 3 - LEVELS[site][-1]
        flows = (
            largest_flow(new.aquifer_loss_, new.well_loss_, 14),
            largest_flow(now.aquifer_loss_, now.well_loss_, room),
            largest_flow(now.aquifer_loss_, new.well_loss_, room),
        )
        for j, flow in enumerate(flows):
            x = i + (j - 1) * 0.27
            ax.bar(
                x,
                flow,
                0.25,
                color=colors[j],
                label=names[j] if i == 0 else None,
            )
            ax.text(x, flow + 0.2, f"{flow:.1f}", ha="center")
    ax.set_xticks([0, 1], COLORS)
    ax.set(ylabel="Largest flow for one hour (m3/h)", ylim=(0, 15.5))
    ax.legend(frameon=False, ncols=3, loc="upper center")
    save(figure, "examples/two_boreholes_gain.png")


if __name__ == "__main__":
    make_tests()
    make_levels()
    make_gain()
