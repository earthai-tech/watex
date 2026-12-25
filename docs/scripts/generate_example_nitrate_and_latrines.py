"""Figures of the page "Nitrate before and after new latrines"."""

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


NITRATE = {
    "New latrines": {
        2024: [127, 72, 53, 31, 46, 67, 56, 43, 73, 87, 63, 75],
        2026: [54, 39, 30, 17, 39, 37, 30, 24, 41, 49, 43, 41],
    },
    "No change": {
        2024: [58, 122, 57, 45, 84, 64, 23, 44, 68, 53, 63, 101],
        2026: [45, 85, 46, 32, 65, 50, 19, 26, 53, 34, 45, 80],
    },
}
COLORS = {"New latrines": "#1a9e77", "No change": "#7a8a94"}


def make_wells():
    """Each well before and after."""
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.8), sharey=True, layout="constrained"
    )
    for ax, (name, years) in zip(axes, NITRATE.items(), strict=True):
        pairs = np.array([years[2024], years[2026]])
        ax.plot([0, 1], pairs, "o-", color=COLORS[name], alpha=0.65)
        ax.axhline(50, color="#d9730d", ls="--")
        ax.set_xticks([0, 1], ["2024", "2026"])
        ax.set(xlim=(-0.25, 1.25), ylim=(0, 135))
        ax.set_title(name, loc="left")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Nitrate (mg/L)")
    axes[1].text(1.23, 52, "limit", ha="right", color="#a85508")
    save(figure, "examples/nitrate_wells.png")


def make_effect():
    """The part that stays in each well."""
    random = np.random.default_rng(0)
    figure, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    for i, (name, years) in enumerate(NITRATE.items()):
        stays = 100 * np.divide(years[2026], years[2024])
        shift = random.uniform(-0.12, 0.12, stays.size)
        ax.plot(i + shift, stays, "o", color=COLORS[name], ms=8)
        middle = np.median(stays)
        ax.hlines(middle, i - 0.28, i + 0.28, color="black", lw=2)
        ax.text(i + 0.31, middle, f"{middle:.0f}%", va="center")
    ax.axhline(100, color="0.5", ls="--")
    ax.text(1.45, 101.5, "no fall", ha="right")
    ax.set_xticks([0, 1], NITRATE)
    ax.set(
        ylabel="Nitrate that stays (%)",
        xlim=(-0.5, 1.5),
        ylim=(30, 108),
    )
    ax.grid(axis="y", alpha=0.3)
    save(figure, "examples/nitrate_effect.png")


def make_limit():
    """The wells above the limit for health."""
    samples = {
        (name, year): wx.WaterQuality().fit(
            pd.DataFrame(
                {
                    "site": [f"W{i}" for i in range(len(values))],
                    "NO3": values,
                }
            )
        )
        for name, years in NITRATE.items()
        for year, values in years.items()
    }
    figure, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for i, name in enumerate(NITRATE):
        for j, year in enumerate((2024, 2026)):
            status = np.asarray(samples[name, year].status_)
            above = int((status == "above a health limit").sum())
            x = i + (j - 0.5) * 0.36
            ax.bar(
                x,
                above,
                0.34,
                color=("#c3ced4", COLORS[name])[j],
            )
            ax.text(x, above + 0.15, f"{above} in {year}", ha="center")
    ax.set_xticks([0, 1], NITRATE)
    ax.set(ylabel="Wells above 50 mg/L", ylim=(0, 12))
    save(figure, "examples/nitrate_limit.png")


if __name__ == "__main__":
    make_wells()
    make_effect()
    make_limit()
