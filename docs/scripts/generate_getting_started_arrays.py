"""Draw the figure of the page "Electrode arrays"."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
CURRENT, VOLTAGE = "#c0392b", "#1f5fa8"
ARRAYS = {
    "wenner": "Wenner (alpha)",
    "wenner_beta": "Wenner beta",
    "wenner_gamma": "Wenner gamma",
    "schlumberger": "Schlumberger",
    "gradient": "Gradient",
    "dipole_dipole": "Dipole-dipole",
    "pole_dipole": "Pole-dipole",
    "pole_pole": "Pole-pole",
}
SEPARATION = {"schlumberger": 3, "gradient": 6, "dipole_dipole": 3}
FAR = {"b": 9.2, "n": 9.8}


def draw_array(ax, name):
    """Draw the electrodes of one measurement on the ground."""
    n = SEPARATION.get(name, 2)
    plan = wx.make_survey(
        name, n_electrodes=9, spacing=1, dipoles=[1], separations=[n]
    )
    row = plan.to_frame().iloc[1 if name == "gradient" else 0]
    ax.axhspan(-1, 0, color="#efe6d6", zorder=0)
    ax.axhline(0, color="#6b5b45", linewidth=1.5)
    for pole in "abmn":
        x, color = row[pole], CURRENT if pole in "ab" else VOLTAGE
        far = x != x
        if far:
            x = FAR[pole]
            ax.annotate(
                "",
                (x + 0.45, 0.32),
                (x - 0.1, 0.32),
                arrowprops={
                    "arrowstyle": "simple",
                    "facecolor": "white",
                    "edgecolor": color,
                },
            )
        else:
            ax.plot([x, x], [-0.45, 0.35], color=color, linewidth=3)
        ax.text(
            x + 0.15 * far,
            0.55,
            pole.upper(),
            color=color,
            ha="center",
            fontweight="bold",
        )
    ax.set_title(ARRAYS[name], loc="left", fontsize="medium")
    ax.set(xlim=(-0.6, 10.6), ylim=(-1, 1.25))
    ax.axis("off")


if __name__ == "__main__":
    figure, axes = plt.subplots(
        4, 2, figsize=(10, 6.4), layout="constrained"
    )
    for axis, array in zip(axes.T.flat, ARRAYS, strict=True):
        draw_array(axis, array)
    file = IMAGES / "getting_started" / "arrays.png"
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
