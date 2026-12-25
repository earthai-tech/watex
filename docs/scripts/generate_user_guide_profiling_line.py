"""Draw a fracture and a pocket of clay on one line."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress
from matplotlib.patches import Rectangle

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def measure(plan):
    """Simulate a pocket of clay and a fractured zone."""
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(1000)
    rho[mesh.box(depth=(0, 3))] = 300
    rho[mesh.box(x=(60, 75), depth=(0, 4))] = 60
    rho[mesh.box(x=(155, 170), depth=(3, 60))] = 60
    return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)


def draw_line():
    """Three profiles, then the section."""
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True, layout="constrained"
    )
    colors = ("#15458f", "#f7931e", "#333333")
    for size, color in zip((1, 3, 6), colors, strict=True):
        plan = wx.make_survey(
            "wenner", n_electrodes=48, dipoles=[size]
        )
        field = measure(plan).to_frame()
        top.plot(
            (field["a"] + field["b"]) / 2,
            field["resistivity"],
            color=color,
            linewidth=2,
            label=f"AB = {15 * size} m",
        )
    for start, name in ((60, "Clay"), (155, "Fracture")):
        top.axvspan(start, start + 15, color="0.9", zorder=0)
        top.text(
            start + 7.5,
            1.02,
            name,
            transform=top.get_xaxis_transform(),
            ha="center",
        )
    top.set(yscale="log", ylabel="Resistivity (ohm.m)")
    top.grid(color="0.9")
    top.legend(loc="lower right")
    plan = wx.make_survey("dipole_dipole", n_electrodes=48)
    ert = wx.ERT().fit(measure(plan))
    ert.plot("section", bottom, title="ERT section")
    for start, first, height in ((60, 0, 4), (155, 3, 60)):
        bottom.add_patch(
            Rectangle(
                (start, -first - height),
                15,
                height,
                fill=False,
                linestyle="--",
                linewidth=2,
            )
        )
    save(figure, "profiling_line.png")


if __name__ == "__main__":
    draw_line()
