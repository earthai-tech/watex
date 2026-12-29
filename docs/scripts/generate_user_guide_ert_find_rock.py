"""Draw the top of the rock that is found on one section."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def true_top(x):
    """Depth of the rock (m)."""
    return 8 + 2.5 * np.sin(2 * np.pi * np.asarray(x) / 141)


def measure():
    """A soil of 80 ohm.m, with a boulder, over a rock of 1000."""
    plan = wx.make_survey("schlumberger", n_electrodes=48, spacing=3)
    mesh = wx.Mesh2D.from_survey(plan)
    x = (mesh.x[1:] + mesh.x[:-1]) / 2
    depth = (mesh.depth[1:] + mesh.depth[:-1]) / 2
    x, depth = np.meshgrid(x, depth)
    rho = np.where(depth < true_top(x), 80.0, 1000.0)
    rho[(np.abs(x - 60) < 5) & (depth < 1.8)] = 1000
    return wx.Ground2D(mesh, rho.ravel()).simulate(
        plan, noise=0.02, random_state=0
    )


def draw():
    """The section, the true rock and the one that was found."""
    ert = wx.ERT(style="sharp", error="auto").fit(measure())
    rock = ert.find_rock()
    known = rock.dropna()
    apart = known["depth"] / true_top(known["x"]) - 1
    print(f"limit {rock.attrs['resistivity']:.0f} ohm.m")
    print(f"usual error {100 * apart.abs().median():.0f} %, ", end="")
    print(f"90 of 100 under {100 * apart.abs().quantile(0.9):.0f} %")
    print(f"from {known['x'].min():.0f} to {known['x'].max():.0f} m")
    figure, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    ert.plot(ax=ax, title="Simulated line")
    ax.plot(
        rock["x"],
        rock["elevation"],
        color="white",
        linewidth=4,
        zorder=6,
    )
    ax.plot(
        rock["x"],
        rock["elevation"],
        color="black",
        linewidth=2,
        zorder=7,
        label="Found",
    )
    x = np.linspace(known["x"].min(), known["x"].max(), 200)
    ax.plot(
        x,
        -true_top(x),
        color="black",
        linewidth=1.5,
        linestyle="--",
        zorder=7,
        label="True",
    )
    ax.legend(loc="lower left", framealpha=1)
    dress(figure)
    file = IMAGES / "user_guide" / "ert_find_rock.png"
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    draw()
