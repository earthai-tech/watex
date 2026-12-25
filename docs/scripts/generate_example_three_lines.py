"""Draw the figure of the example "Best station of three lines"."""

from pathlib import Path

import matplotlib.pyplot as plt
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


def make_lines():
    """The three lines of Gbalo side by side."""
    figure, axes = plt.subplots(
        1, 3, figsize=(14, 4.4), sharey=True, layout="constrained"
    )
    for i, ax in enumerate(axes, 1):
        line = wx.datasets.load_gbalo(line=i)
        erp = wx.ResistivityProfiling().fit(line)
        erp.plot(ax)
        for legend in (*figure.legends, ax.get_legend()):
            if legend is not None:
                legend.remove()
        ax.set_title(
            f"Line {i}: {erp.resistivity_:.0f} ohm.m "
            f"at {erp.station_:.0f} m",
            loc="left",
        )
        if i > 1:
            ax.set_ylabel("")
    axes[0].set_yscale("log")
    axes[0].set_yticks([50, 100, 200, 500, 1000, 2000])
    axes[0].yaxis.set_major_formatter("{x:g}")
    axes[0].yaxis.set_minor_formatter("")
    save(figure, "examples/gbalo_three_lines.png")


if __name__ == "__main__":
    make_lines()
