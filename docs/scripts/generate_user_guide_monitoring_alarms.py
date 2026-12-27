"""Draw the figures of the page about alarms on a dam."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
ZONES = {
    "left": (15, 30, 0, 6),
    "middle": (30, 45, 0, 6),
    "right": (45, 60, 0, 6),
}


def simulate():
    """A dam measured each month, with a leak from month 14."""
    plan = wx.make_survey("wenner", n_electrodes=28, spacing=3)
    mesh = wx.Mesh2D.from_survey(plan)
    lines = {}
    dates = pd.date_range("2025-09-01", periods=16, freq="MS")
    for i, day in enumerate(dates):
        rain = 1 + 0.2 * np.cos(2 * np.pi * (i - 3) / 12)
        ground = mesh.fill(120)
        ground[mesh.box(depth=(0, 2))] = 260 * rain
        if i >= 13:
            ground[mesh.box(x=(48, 57), depth=(2, 7))] *= 0.5
        lines[f"{day:%Y-%m-%d}"] = wx.Ground2D(mesh, ground).simulate(
            plan, noise=0.007, random_state=i
        )
    return lines


def main():
    lapse = wx.TimeLapse().fit(simulate())
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 9.6), layout="constrained"
    )
    watch = wx.ZoneWatch(ZONES, n_normal=12).fit(lapse)
    alone = wx.ZoneWatch(ZONES, n_normal=12, compare="alone")
    alone.fit(lapse).plot("right", ax=axes[0])
    axes[0].set_title('right, compare="alone"', loc="left")
    for ax, zone in zip(axes[1:], ("right", "middle"), strict=True):
        watch.plot(zone, ax=ax)
        ax.set_title(f'{zone}, compare="line"', loc="left")
    for ax in axes:
        ax.set_ylim(-32, 32)
    dress(figure)
    file = IMAGES / "user_guide" / "watch_history.png"
    figure.savefig(file, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
