"""Draw the figures of the page about points on a section."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [80, 110, 160, 220, 320, 450, 630, 900, 1250, 1800, 2500]
ROCK = 245


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_line():
    """Hills over a rock whose top is at one elevation."""
    plan = wx.make_survey(
        "schlumberger",
        n_electrodes=48,
        spacing=10,
        separations=range(1, 13),
    )
    x = plan.electrodes["x"]
    hills = 268 + 0.02 * x + 5 * np.sin(x / 50)
    plan = plan.with_topography(
        pd.DataFrame({"x": x, "elevation": hills})
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(150)
    rho[mesh.centers["depth"] < 6] = 1500
    rho[mesh.centers["elevation"] < ROCK] = 3000
    ground = wx.Ground2D(mesh, rho)
    return ground.simulate(plan, noise=0.01, random_state=0)


def draw(ert, name, choices):
    """One section under the other, with other points on each."""
    count = len(choices)
    figure = plt.figure(figsize=(11, 3.7 * count))
    for i, (title, look) in enumerate(choices):
        place = (0.07, 1 - (i + 0.78) / count, 0.9, 0.62 / count)
        with wx.option_context(**look):
            ert.plot(
                ax=figure.add_axes(place), levels=LEVELS, title=title
            )
    save(figure, name)


def main():
    line = make_line()
    settings = {"style": "sharp", "error": "auto", "flatness": 2}
    ert = wx.ERT(**settings).fit(line)
    draw(
        ert,
        "ert_dots.png",
        [
            (
                '"elevation", every 10 m',
                {"section_dots": {"style": "elevation", "step": 10}},
            ),
            ('"depth"', {"section_dots": "depth"}),
            ('"measured"', {"section_dots": "measured"}),
        ],
    )
    black = {"style": "elevation", "step": 5, "color": "black"}
    black |= {"edge": "white", "size": 2.5}
    drill = {"style": "depth", "step": 20, "marker": "D"}
    drill |= {"color": "yellow", "size": 4.5}
    old = {"section_dots": "res2dinv"}
    cells = {"section_dots": "blocks", "section_fill": "blocks"}
    draw(
        ert,
        "ert_dots_own.png",
        [
            ("Every 5 m, black", {"section_dots": black}),
            ("Every 20 m of depth", {"section_dots": drill}),
            ('"res2dinv"', old),
            ('"blocks", with section_fill="blocks"', cells),
        ],
    )


if __name__ == "__main__":
    main()
