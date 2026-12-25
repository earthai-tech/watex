"""Draw the figures of the page on step tests."""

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


def make_steps():
    """The two losses, and the efficiency."""
    steps = pd.DataFrame(
        {"flow": [2, 4, 6, 8], "level": [13.0, 14.6, 16.9, 19.5]}
    )
    borehole = wx.StepDrawdownTest()
    borehole = borehole.fit(steps, static_level=11.8)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.2), layout="constrained"
    )
    borehole.plot(ax=left)
    flow = np.linspace(0.5, 10, 100)
    right.plot(flow, borehole.efficiency(flow), color="#15458f")
    right.plot(
        steps["flow"],
        borehole.efficiency(steps["flow"]),
        "o",
        color="#15458f",
    )
    right.axhline(50, color="#d9730d", ls="--")
    right.text(0.4, 47, "half is lost in the borehole", va="top")
    right.set(
        xlabel="Flow (m³/h)", ylabel="Efficiency (%)", ylim=(0, 100)
    )
    right.grid(alpha=0.3)
    save(figure, "user_guide/pumping_steps.png")


def make_ageing():
    """The same borehole new, old and cleaned."""
    cases = {
        "new": (8e5, "#15458f", "-"),
        "ten years later": (2.4e6, "#d9730d", "-"),
        "cleaned": (1e6, "#6b8e23", "--"),
    }
    q = np.linspace(0, 9, 100)
    figure, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
    for name, (well, color, style) in cases.items():
        flow = np.array([2, 4, 6, 8])
        si = flow / 3600
        table = pd.DataFrame(
            {"flow": flow, "drawdown": 1700 * si + well * si**2}
        )
        test = wx.StepDrawdownTest().fit(table)
        ax.plot(q, test.predict(q), style, color=color, label=name)
        ax.plot(flow, table["drawdown"], "o", color=color)
    ax.invert_yaxis()
    ax.set(xlabel="Flow (m³/h)", ylabel="Drawdown (m)", xlim=(0, 9))
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    save(figure, "user_guide/pumping_ageing.png")


if __name__ == "__main__":
    make_steps()
    make_ageing()
