"""Draw the figures of the theory pages about quarry and ore."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from generate_user_guide_ore import estimate as estimate_ore
from generate_user_guide_ore import find_copper
from generate_user_guide_quarry import estimate as estimate_quarry
from generate_user_guide_quarry import find_top

IMAGES = Path(__file__).parents[1] / "source" / "images" / "theory"
BLUE, ORANGE, GREEN, RED = "#15458f", "#d9670a", "#3f8f5b", "#b3262e"


def save(figure, name):
    """Give the look of WATex to a figure, and write it."""
    dress(figure)
    figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_surfaces(quarry):
    """Possible surfaces of the rock, and their volumes."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.2), layout="constrained"
    )
    block, known = quarry.block_, quarry._site.known
    # The row of the borehole in the middle of the site.
    row = int(np.argmin(np.abs(block.northing - 55)))
    some = np.flatnonzero(np.nonzero(known)[0] == row)
    x = block.easting[known[row]]
    tops = quarry._tops[:, some]
    low, high = np.percentile(tops, [5, 95], axis=0)
    left.fill_between(
        x, low, high, color=BLUE, alpha=0.15, lw=0, label="90 percent"
    )
    for i, top in enumerate(tops[:5]):
        name = "Possible surfaces" if i == 0 else None
        left.plot(x, top, color=BLUE, lw=0.8, alpha=0.7, label=name)
    left.plot(
        x,
        find_top(x, block.northing[row]),
        color="black",
        lw=2,
        label="True surface",
    )
    hole = quarry.boreholes_.iloc[-1]
    left.plot(hole["easting"], hole["top"], "o", color=RED, ms=8)
    left.annotate(
        "Borehole",
        (hole["easting"], hole["top"]),
        (hole["easting"], hole["top"] - 2.4),
        color=RED,
        ha="center",
    )
    left.set(
        xlabel="Easting (m)",
        ylabel="Depth of the rock (m)",
        ylim=(20, 0),
    )
    left.legend(loc="lower left", ncols=2, frameon=False, fontsize=8)
    volumes = quarry._volumes / 1000
    alone, true = find_volumes(quarry)
    bins = np.linspace(volumes.min(), volumes.max(), 45)
    right.hist(
        [volumes, alone / 1000],
        bins,
        histtype="stepfilled",
        density=True,
        color=[BLUE, ORANGE],
        alpha=0.6,
        label=["Errors linked in space", "Errors without link"],
    )
    right.axvline(
        true / 1000, color="black", lw=2, label="True volume"
    )
    right.set(xlabel="Volume (thousand m³)", yticks=[])
    right.set_ylabel("Number of surfaces")
    right.legend(loc="upper left", frameon=False, fontsize=8)
    save(figure, "surfaces_of_a_quarry.png")


def find_volumes(quarry):
    """Return the volumes without link, and the true one."""
    site, tops = quarry._site, quarry._tops
    pit = quarry.pit_[site.known]
    random = np.random.default_rng(0)
    # The same depths in each place, but from any surface.
    mixed = np.column_stack([random.permutation(t) for t in tops.T])
    area = site.block.cell[0] ** 2
    true = find_top(*site.place.T)
    return (
        np.maximum(pit - mixed, 0).sum(axis=1) * area,
        np.maximum(pit - true, 0).sum() * area,
    )


def draw_deposits(ore):
    """Two possible deposits, their mean, and the tonnes of each."""
    figure = plt.figure(figsize=(11, 5), layout="constrained")
    left, right = figure.subfigures(1, 2, width_ratios=(1.15, 1))
    axes = left.subplots(3, 1, sharex=True, sharey=True)
    block, known = ore.block_, ore._site.known
    row = int(np.argmin(np.abs(block.northing - 100)))
    side, height = block.cell
    ends = (
        block.easting[0] - side / 2,
        block.easting[-1] + side / 2,
        block.depth[-1] + height / 2,
        0,
    )
    tonnes = ore._deposits["tonnage"].to_numpy()
    order = np.argsort(tonnes)
    chosen = [order[len(order) // 4], order[3 * len(order) // 4]]
    drawn = [ore._draws[i] for i in chosen]
    names = ["Possible deposit 1", "Possible deposit 2"]
    drawn.append(ore._draws.mean(axis=0))
    names.append("Mean of the 200 deposits")
    for ax, values, name in zip(axes, drawn, names, strict=True):
        grade = np.full(block.shape, np.nan)
        grade[known] = values
        image = ax.imshow(
            grade[:, row],
            extent=ends,
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=1.2,
        )
        ax.set_ylabel("Depth (m)")
        ax.set_title(name, fontsize=9, loc="left")
    axes[-1].set_xlabel("Easting (m)")
    left.colorbar(image, ax=axes, label="Copper (%)", shrink=0.7)
    ax = right.subplots()
    table = ore.curve(np.linspace(0.1, 1.2, 23))
    cutoffs = table["cutoff"]
    ax.fill_between(
        cutoffs,
        table["tonnage_low"] / 1e6,
        table["tonnage_high"] / 1e6,
        color=BLUE,
        alpha=0.15,
        lw=0,
        label="90 percent of the deposits",
    )
    ax.plot(cutoffs, table["tonnage"] / 1e6, color=BLUE, label="P50")
    mass = block.cell_volume * 2.8 / 1e6
    mean = ore._draws.mean(axis=0)
    true = find_copper(*ore._site.place.T)
    for values, color, style, name in (
        (mean, ORANGE, "--", "Counted on the mean"),
        (true, "black", "-", "Truth"),
    ):
        count = [(values >= c).sum() * mass for c in cutoffs]
        ax.plot(cutoffs, count, style, color=color, label=name)
    ax.set(
        xlabel="Cut-off grade (% Cu)",
        ylabel="Ore (Mt)",
        yscale="log",
        ylim=(0.03, 10),
    )
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    save(figure, "deposits_of_an_ore.png")


def main():
    """Draw both figures, and print the numbers of the pages."""
    quarry = estimate_quarry()
    draw_surfaces(quarry)
    alone, true = find_volumes(quarry)
    print(
        "volume, linked",
        quarry.ranges_.loc["volume"].round(-2).tolist(),
    )
    print(
        "volume, no link", np.percentile(alone, [5, 50, 95]).round(-2)
    )
    print("volume, true", round(true, -2))
    ore = estimate_ore()
    draw_deposits(ore)
    mass = ore.block_.cell_volume * 2.8 / 1e6
    rich = 0.9
    print("Mt over 0.9 %: P50", ore.cut(rich).tonnage_ / 1e6)
    mean = ore._draws.mean(axis=0)
    print("on the mean", (mean >= rich).sum() * mass)
    true = find_copper(*ore._site.place.T)
    print("truth", (true >= rich).sum() * mass)


if __name__ == "__main__":
    main()
