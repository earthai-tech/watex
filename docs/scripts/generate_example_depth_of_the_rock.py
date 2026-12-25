"""Draw the figures of the example on the depth of the rock."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress

import watex as wx
from watex.io import read_soundings

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_rock_depth():
    """The four curves beside their layers."""
    table = wx.datasets.load_boundiali(sounding=None)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.4), layout="constrained"
    )
    colors = ("#15458f", "#f7931e", "#1a9e77", "#8a5cd1")
    for i, (name, data) in enumerate(read_soundings(table).items()):
        ves = wx.VerticalSounding(n_layers=3).fit(data)
        curve = ves.data_
        left.plot(
            curve["ab2"],
            curve["resistivity"],
            "o",
            color=colors[i],
            markersize=5,
        )
        left.plot(
            curve["ab2"],
            ves.predict(curve["ab2"]),
            color=colors[i],
            label=name,
        )
        soil, rock = ves.depth_
        parts = ((0, soil), (soil, rock), (rock, 65))
        names = ("Soil", "Weathered ground", "Rock")
        fills = ("#f0d9a8", "#c79a68", "#77747b")
        for (top, end), layer, fill in zip(
            parts, names, fills, strict=True
        ):
            right.bar(
                name,
                end - top,
                bottom=top,
                width=0.62,
                color=fill,
                label=layer if i == 0 else None,
            )
        low = ves.layers_["thickness_low"].iloc[:2].sum()
        high = ves.layers_["thickness_high"].iloc[:2].sum()
        right.errorbar(
            name,
            rock,
            [[rock - low], [high - rock]],
            color="black",
            capsize=7,
            linewidth=1.6,
        )
        right.text(
            i + 0.35, rock, f"{rock:.0f} m", va="center", fontsize=9
        )
    left.set_yscale("log")
    left.set_yticks([35, 50, 70, 100, 130], [35, 50, 70, 100, 130])
    left.minorticks_off()
    left.grid(color="0.9")
    left.set(xlabel="AB/2 (m)", ylabel="Apparent resistivity (ohm.m)")
    left.set_title("Four soundings of Boundiali", loc="left")
    left.legend(frameon=False)
    right.set_ylim(65, 0)
    right.set_ylabel("Depth (m)")
    right.set_title("Layers under each sounding", loc="left")
    right.spines[["top", "right"]].set_visible(False)
    figure.legend(
        *right.get_legend_handles_labels(),
        loc="outside lower right",
        ncols=3,
        frameon=False,
    )
    save(figure, "examples/boundiali_rock_depth.png")


def make_models():
    """The resistivity of each layer, with its interval."""
    table = wx.datasets.load_boundiali(sounding=None)
    figure, axes = plt.subplots(
        1, 4, figsize=(12, 4.6), sharey=True, layout="constrained"
    )
    for ax, (name, data) in zip(
        axes, read_soundings(table).items(), strict=True
    ):
        ves = wx.VerticalSounding(n_layers=3).fit(data)
        layers = ves.layers_
        limits = [0, *ves.depth_, 65]
        for i, layer in enumerate(layers.itertuples()):
            ends = limits[i : i + 2]
            ax.fill_betweenx(
                ends,
                layer.resistivity_low,
                layer.resistivity_high,
                color="#a9c9ef",
                lw=0,
            )
        ax.stairs(
            layers["resistivity"],
            limits,
            orientation="horizontal",
            baseline=None,
            color="#0b6f94",
            lw=2.2,
        )
        ax.axhline(ves.depth_[-1], color="#d9730d", ls="--")
        ax.set(xscale="log", xlim=(10, 1e5), xlabel="ohm.m")
        ax.set_title(name, loc="left")
        ax.grid(alpha=0.3)
    axes[0].set(ylim=(65, 0), ylabel="Depth (m)")
    save(figure, "examples/boundiali_models.png")


def make_budget():
    """The metres of each borehole, expected and careful."""
    table = wx.datasets.load_boundiali(sounding=None)
    figure, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, data in enumerate(read_soundings(table).values()):
        ves = wx.VerticalSounding(n_layers=3).fit(data)
        rock = ves.depth_[-1]
        high = ves.layers_["thickness_high"].iloc[:2].sum()
        parts = (
            (0, rock, "#c79a68", "To the rock"),
            (rock, 30, "#77747b", "In the rock"),
            (rock + 30, high - rock, "#f7931e", "Margin"),
        )
        for left, width, color, label in parts:
            ax.barh(
                i,
                width,
                left=left,
                color=color,
                label=label if i == 0 else None,
            )
        ax.text(high + 31, i, f"{high + 30:.0f} m", va="center")
    ax.set_yticks(range(4), ["SE1", "SE2", "SE3", "SE4"])
    ax.invert_yaxis()
    ax.set(xlabel="Metres to drill", xlim=(0, 97))
    figure.legend(loc="outside lower right", ncols=3, frameon=False)
    save(figure, "examples/boundiali_budget.png")


if __name__ == "__main__":
    make_rock_depth()
    make_models()
    make_budget()
