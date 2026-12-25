"""Draw the figures of the theory pages about decays and bodies."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from generate_user_guide_ip_ore import ORE, measure

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images" / "theory"
BLUE, ORANGE, GREEN, RED = "#15458f", "#d9670a", "#3f8f5b", "#b3262e"


def save(figure, name):
    dress(figure)
    figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_decay_and_kinds():
    """A decay with its windows, and the plane of the kinds."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained"
    )
    time = np.linspace(5, 1000, 500)
    ground = 60 * np.exp(-((time / 350) ** 0.5))
    coupling = 45 * np.exp(-time / 18)
    ends = np.array([20, 40, 80, 140, 220, 340, 500, 700, 950])
    for i, (a, b) in enumerate(zip(ends, ends[1:], strict=False)):
        left.axvspan(a, b, color="0.95" if i % 2 else "0.88", lw=0)
    left.plot(time, ground, color=BLUE, label="Ground")
    left.plot(
        time, ground + coupling, "--", color=ORANGE, label="Measured"
    )
    left.set(
        xlabel="Time after the current stops (ms)",
        ylabel="Voltage left (mV/V)",
        xlim=(0, 1000),
        ylim=(0, 80),
    )
    left.legend(frameon=False)
    rho = np.logspace(0.7, 4.3, 50)
    right.set(xscale="log", yscale="log", xlim=(5, 2e4), ylim=(1, 400))
    for factor in (1, 10, 100, 1000):
        right.plot(rho, factor * rho / 1000, ":", color="0.6", lw=1)
        y = 250 if factor > 10 else factor * 14
        right.text(
            1000 * y / factor,
            y,
            f"{factor} ",
            color="0.4",
            ha="right",
            va="center",
        )
    right.axvline(200, color="0.3", lw=1)
    right.axhline(16, color="0.3", lw=1)
    for x, y, text, color in (
        (1900, 60, "Polarized\ndisseminated ore", ORANGE),
        (32, 60, "Both: massive ore,\ngraphite", RED),
        (32, 3, "Conductive\nwater, clay", BLUE),
        (1900, 3, "Background", "0.3"),
    ):
        right.text(
            x,
            y,
            text,
            color=color,
            ha="center",
            va="center",
            bbox={"color": "white", "pad": 1},
        )
    right.set(
        xlabel="Resistivity (ohm.m)", ylabel="Chargeability (mV/V)"
    )
    save(figure, "decay_and_kinds.png")


def draw_limit():
    """A true body, its image, and the width for each limit."""
    ip = wx.IP().fit(measure(700, 60))
    table = ip.section_
    depths = np.sort(table["depth"].unique())
    depth = depths[np.argmin(np.abs(depths - 60))]
    row = table[table["depth"] == depth].sort_values("x")
    x, found = row["x"].to_numpy(), row["chargeability"].to_numpy()
    figure, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    low, high = ORE["x"]
    ax.fill_between(
        [low, high], 60, color="#f2d3b5", label="True body"
    )
    ax.plot(x, found, color=BLUE, label="Found by the inversion")
    fine = np.linspace(x[0], x[-1], 5000)
    curve = np.interp(fine, x, found)
    print("depth", depth, "maximum", curve.max())
    for limit, color in ((15, GREEN), (25, ORANGE), (40, RED)):
        inside = fine[(curve > limit) & (abs(fine - 480) < 200)]
        a, b = inside[0], inside[-1]
        print(limit, round(b - a), "m")
        ax.annotate(
            "",
            (a, limit),
            (b, limit),
            arrowprops={"arrowstyle": "<->", "color": color},
        )
        ax.text(
            b + 6,
            limit,
            f"over {limit} mV/V: {b - a:.0f} m",
            color=color,
            va="center",
        )
    ax.set(
        xlim=(300, 700),
        ylim=(0, 70),
        xlabel="Distance (m)",
        ylabel="Chargeability (mV/V)",
    )
    ax.legend(frameon=False, loc="upper right")
    save(figure, "limit_of_a_body.png")


if __name__ == "__main__":
    draw_decay_and_kinds()
    draw_limit()
