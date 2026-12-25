"""Draw the figures of the page about the processing of lines."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
POLES = ["a", "b", "m", "n"]
STEPS = [
    "negative",
    "bad_electrodes",
    "line_spikes",
    "reciprocals",
    "reciprocal_errors",
    "average_repeats",
]


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_line():
    """A line with reciprocals, a bad electrode and wrong values."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    clay = mesh.box(x=(60, 95), depth=(3, 14))
    rho, m = mesh.fill(200), mesh.fill(5)
    rho[clay], m[clay] = 20, 50
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    exact = ground.simulate(plan, noise=0, random_state=0).to_frame()
    one = exact[[*POLES, "resistance", "chargeability"]]
    two = one.rename(columns={"a": "m", "b": "n", "m": "a", "n": "b"})
    field = pd.concat([one, two], ignore_index=True)
    random = np.random.default_rng(0)
    factor = 0.02 + 0.001 / field["resistance"].abs()
    factor = 1 + factor * random.normal(size=len(field))
    bad = (field[POLES] == 45).any(axis=1)
    factor[bad] *= np.exp(0.6 * random.normal(size=bad.sum()))
    wrong = random.choice(len(field), 25, replace=False)
    factor[wrong] *= np.exp(random.choice([-1, 1], 25))
    factor[wrong[:4]] *= -1
    return field.assign(resistance=field["resistance"] * factor)


def draw_steps(field):
    """The pseudosection before and after."""
    work = wx.DataProcessor(STEPS).fit(field)
    work.plot()
    save(plt.gcf(), "processing_line_steps.png")
    return work


def draw_sections(field, work):
    """The two inversions, with the true clay."""
    levels = [20, 30, 50, 80, 120, 160, 250, 350, 500]
    figure, axes = plt.subplots(
        2, 1, figsize=(10, 6.4), layout="constrained"
    )
    data = {"All the values": field, "After the steps": work.data_}
    for ax, (title, values) in zip(axes, data.items(), strict=True):
        ert = wx.ERT(robust=False).fit(values)
        ert.plot("section", ax, levels=levels, title=title)
        ax.add_patch(
            plt.Rectangle(
                (60, -14), 35, 11, fill=False, ec="k", lw=1.8, ls="--"
            )
        )
    save(figure, "processing_line_sections.png")


if __name__ == "__main__":
    line = simulate_line()
    draw_sections(line, draw_steps(line))
