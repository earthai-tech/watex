"""Draw the figures of the page "Buried waste to dig out"."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress
from matplotlib.patches import Rectangle

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def fit():
    """A grid of electrodes over a pit filled with waste."""
    plan = wx.make_site_survey(
        rows=6, columns=12, spacing=4, row_spacing=6
    )
    waste = wx.KnownVolume(
        15, easting=(14, 30), northing=(9, 21), depth=(0.5, 5)
    )
    site = wx.Ground3D(150, zones=[waste]).simulate(
        plan, random_state=0
    )
    return site, wx.ERT3D().fit(site).block_


def make_maps(site, block):
    """The ground at three depths, with the true limits."""
    figure, axes = plt.subplots(
        1, 3, figsize=(13, 4), layout="constrained", sharey=True
    )
    block.plot_depths([1, 4, 7], electrodes=site.points, axes=axes)
    for ax in axes:
        ax.add_patch(
            Rectangle((14, 9), 16, 12, fill=False, lw=2, ls="--")
        )
    save(figure, "examples/waste_maps.png")


def make_view(block):
    """The body in 3D."""
    pit = wx.TargetBodies(resistivity=(None, 49)).fit(block)
    ax = pit.plot()
    save(ax.figure, "examples/waste_body.png")


def make_limits(block):
    """The volume for several limits of the resistivity."""
    limits = (30, 38, 49, 60, 75)
    figure, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    for i, limit in enumerate(limits):
        pit = wx.TargetBodies(resistivity=(None, limit)).fit(block)
        color = "#0b6e99" if limit == 49 else "#9db3bf"
        ax.plot(
            [i, i],
            [pit.volume_low_, pit.volume_high_],
            color=color,
            lw=9,
            alpha=0.5,
            solid_capstyle="round",
        )
        ax.plot(i, pit.volume_, "o", color=color, ms=10)
    ax.axhline(864, color="black", ls="--")
    ax.text(-0.4, 910, "simulated, 864 m3")
    ax.set_xticks(range(5), limits)
    ax.set(
        xlim=(-0.5, 4.5),
        ylim=(0, 3300),
        xlabel="Highest resistivity of the waste (ohm.m)",
        ylabel="Volume (m3)",
    )
    ax.grid(alpha=0.3, axis="y")
    save(figure, "examples/waste_limits.png")


if __name__ == "__main__":
    measured, ground = fit()
    make_maps(measured, ground)
    make_view(ground)
    make_limits(ground)
