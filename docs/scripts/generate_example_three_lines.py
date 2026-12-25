"""Draw the figures of the example "Best station of three lines"."""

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


def make_ranking():
    """The three lines among the boreholes of the region."""
    known = wx.datasets.load_bagoue()
    known = known[known["flow"] > 0]
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type"],
        minimum_flow=1.0,
        random_state=0,
    ).fit(known)
    lines = {
        f"line {i}": wx.ResistivityProfiling().fit(
            wx.datasets.load_gbalo(line=i)
        )
        for i in (1, 2, 3)
    }
    sites = wx.collect_features(lines).rename_axis("site")
    ranking = study.predict(sites.reset_index())
    colors = ("#d9730d", "#0b6e99", "#0b6e99")

    figure, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    ax.barh(ranking.index, ranking["chance"] * 100, color=colors)
    for i, chance in enumerate(ranking["chance"]):
        ax.text(chance * 100 + 1.5, i, f"{chance:.0%}", va="center")
    ax.invert_yaxis()
    ax.set(xlim=(0, 105), xlabel="Chance of more than 1 m3/h (%)")
    ax.set_title("What the model says", loc="left")
    save(figure, "examples/gbalo_ranking.png")

    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.scatter(
        known["power"],
        known["magnitude"],
        s=14,
        color="0.75",
        label="Boreholes of Bagoue",
    )
    ax.scatter(
        *(sites.loc["line 1", ["power", "magnitude"]]),
        s=110,
        marker="X",
        color="#d9730d",
        label="Line 1, cut by its end",
    )
    ax.scatter(
        *(sites.loc["line 2", ["power", "magnitude"]]),
        s=90,
        color="#0b6e99",
        label="Lines 2 and 3",
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Width of the anomaly (m)",
        ylabel="Magnitude (ohm.m)",
    )
    ax.set_xticks([10, 20, 50, 100, 200, 500])
    ax.set_yticks([5, 20, 100, 500, 2000])
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_formatter("{x:g}")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(figure, "examples/gbalo_among_boreholes.png")


if __name__ == "__main__":
    make_lines()
    make_ranking()
