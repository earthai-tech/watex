"""Draw the figure of the page "Figures and tables for a report"."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_report():
    """A profile and a sounding side by side."""
    data = wx.datasets.load_gbalo(line=3)
    erp = wx.ResistivityProfiling().fit(data)
    ves = wx.VerticalSounding().fit(wx.datasets.load_boundiali())
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        layout="constrained",
        width_ratios=[1.2, 1],
    )
    erp.plot(ax=left)
    ves.plot(ax=right)
    for ax, letter in zip((left, right), "ab", strict=True):
        ax.set_title(f"({letter})", loc="left")
    save(figure, "getting_started/report_figure.png")


if __name__ == "__main__":
    make_report()
