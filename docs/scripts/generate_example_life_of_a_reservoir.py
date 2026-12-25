"""Figures of the page "Life of a reservoir on a muddy river"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


VOLUME = 5_000_000
COLORS = {"slow": "#9ecbe0", "middle": "#3d94ba", "fast": "#0b4f6c"}


def yearly_soil(tonnes, kept, density):
    """The volume that the soil takes in one year, in m3."""
    return tonnes * kept / density


def make_cases(flux):
    """The three cases of the page."""
    yearly = flux.daily_ * 365.25
    return {
        "slow": {"tonnes": 0.7 * yearly, "kept": 0.7, "density": 1.4},
        "middle": {"tonnes": yearly, "kept": 0.85, "density": 1.2},
        "fast": {"tonnes": 1.3 * yearly, "kept": 0.95, "density": 1},
    }


def make_life(cases):
    """The volume that stays for the water."""
    years = np.arange(0, 41)
    figure, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for name, case in cases.items():
        soil = yearly_soil(**case)
        left = np.clip(VOLUME - soil * years, 0, None) / 1e6
        ax.plot(years, left, color=COLORS[name], lw=2.4, label=name)
        half = VOLUME / 2 / soil
        ax.plot(half, 2.5, "o", color=COLORS[name], ms=9)
        ax.annotate(
            f"{half:.0f} years",
            (half, 2.5),
            xytext=(8, 6),
            textcoords="offset points",
        )
    ax.axhline(2.5, color="#d9730d", ls="--")
    ax.set(
        xlabel="Years after the dam",
        ylabel="Volume for the water (million m³)",
        xlim=(0, 40),
        ylim=(0, 5.2),
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(figure, "examples/reservoir_life.png")


def make_hours(flux):
    """The soil and the water of the muddiest hours."""
    hours = flux.series_.dropna(subset=["flux"])
    hours = hours.sort_values("flux", ascending=False)
    part = 100 * np.arange(1, len(hours) + 1) / len(hours)
    figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for name, column, color in (
        ("Soil", "flux", "#a5672b"),
        ("Water", "flow", "#257de0"),
    ):
        total = 100 * hours[column].cumsum() / hours[column].sum()
        ax.plot(part, total, color=color, lw=2.4, label=name)
        value = total.iloc[round(0.05 * len(hours)) - 1]
        ax.plot(5, value, "o", color=color, ms=8)
        ax.annotate(
            f"{value:.0f}%",
            (5, value),
            xytext=(9, -10),
            textcoords="offset points",
        )
    ax.axvline(5, color="0.4", ls="--")
    ax.set(
        xlabel="Part of the time, from the muddiest hour (%)",
        ylabel="Part that has passed (%)",
        xlim=(0, 100),
        ylim=(0, 102),
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    save(figure, "examples/reservoir_hours.png")


def make_gates(flux, cases):
    """The years that the open gates give."""
    hours = flux.series_["flux"].dropna().sort_values(ascending=False)
    soil = hours[: round(0.05 * len(hours))].sum() / hours.sum()
    figure, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, case in enumerate(cases.values()):
        closed = VOLUME / 2 / yearly_soil(**case)
        opened = closed / (1 - soil)
        ax.barh(
            i,
            opened,
            color="#1a9e77",
            label="Gates open in 5% of the time" if i == 0 else None,
        )
        ax.barh(
            i,
            closed,
            color="#c3ced4",
            label="Gates closed" if i == 0 else None,
        )
        ax.text(
            closed - 0.5, i, f"{closed:.0f}", ha="right", va="center"
        )
        ax.text(opened + 0.5, i, f"{opened:.0f}", va="center")
    ax.set_yticks(range(3), cases)
    ax.invert_yaxis()
    ax.set(xlabel="Years before half of the reservoir is lost")
    ax.legend(frameon=False, loc="lower right")
    save(figure, "examples/reservoir_gates.png")


if __name__ == "__main__":
    curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
    river = curve.transform(wx.datasets.load_mara())
    fitted = wx.SedimentFlux().fit(river)
    chosen = make_cases(fitted)
    make_life(chosen)
    make_hours(fitted)
    make_gates(fitted, chosen)
