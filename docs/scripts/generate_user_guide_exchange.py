"""Draw the figure of the page about the exchange with other programs.

It needs ``pip install "watex[pygimli,simpeg]"``, and one minute.
"""

import warnings
from pathlib import Path

from _look import dress
from study_exchange import PROGRAMS, compare, draw, simulate_line

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def main():
    """Invert the line three times, and draw the sections."""
    line = simulate_line()
    ert = wx.ERT().fit(line)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = {
            name: invert(line) for name, invert in PROGRAMS.values()
        }
    print(compare(line, ert, found))
    mesh = ert.mesh_
    zone = mesh.box(x=(47, 58), depth=(5, 12))
    side = mesh.box(x=(15, 35), depth=(5, 12))
    for name, ground in found.items():
        rho = wx.Ground2D(ground.mesh, ground.resistivity).resistivity
        print(name, sorted(rho[zone])[len(rho[zone]) // 2])
        print(name, sorted(rho[side])[len(rho[side]) // 2])
    figure = draw(line, ert, found)
    dress(figure)
    figure.savefig(
        IMAGES / "user_guide" / "exchange_three_programs.png",
        dpi=150,
        bbox_inches="tight",
    )


if __name__ == "__main__":
    main()
