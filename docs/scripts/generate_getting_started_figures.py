"""Draw the figures of the page "Figures and tables for a report"."""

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


def draw_grids():
    """One sounding with each grid."""
    data = wx.datasets.load_boundiali(sounding="SE4")
    ves = wx.VerticalSounding().fit(data)
    figure, axes = plt.subplots(
        2, 3, figsize=(15, 8.6), layout="constrained"
    )
    looks = [
        {"grid": name}
        for name in ("dotted", "paper", "gray", "light", "none")
    ]
    looks.append({"axis_color": "navy"})
    for ax, look in zip(axes.flat, looks, strict=True):
        ves.plot(ax, **look)
        ax.get_legend().remove()
        (option,) = look.items()
        ax.set_title(f'{option[0]}="{option[1]}"', loc="left")
    save(figure, "getting_started/grids.png")


def draw_shapes():
    """One sounding with each shape of its axes."""
    data = wx.datasets.load_boundiali(sounding="SE4")
    ves = wx.VerticalSounding().fit(data)
    figure, axes = plt.subplots(
        2, 2, figsize=(12, 10), layout="constrained"
    )
    for ax, shape in zip(
        axes.flat, ("tall", "equal", "paper", "fill"), strict=True
    ):
        ves.plot(ax, shape=shape)
        ax.get_legend().remove()
        ax.set_title(f'shape="{shape}"', loc="left")
    save(figure, "getting_started/sounding_shapes.png")


def draw_looks():
    """Four methods with the two looks of WATex."""
    study = wx.GroundwaterExploration(
        features=["power", "magnitude", "shape", "type", "geology"],
        minimum_flow=1.0,
        random_state=0,
    ).fit(wx.datasets.load_bagoue())
    erp = wx.ResistivityProfiling().fit(wx.datasets.load_gbalo(line=3))
    ves = wx.VerticalSounding().fit(
        wx.datasets.load_boundiali(sounding="SE4")
    )
    lines = wx.datasets.load_gbalo().query("line > 1")
    for look, name in (("watex", "look"), ("x1d", "look_x1d")):
        with wx.option_context(look=look):
            figure, axes = plt.subplots(
                2, 2, figsize=(13, 10.5), layout="constrained"
            )
            study.plot(ax=axes[0, 0])
            erp.plot(ax=axes[0, 1])
            ves.plot(axes[1, 0])
            wx.plot_map(
                lines, color="resistivity", log=True, ax=axes[1, 1]
            )
        save(figure, f"getting_started/{name}.png")


if __name__ == "__main__":
    draw_looks()
    draw_grids()
    draw_shapes()
    make_report()
