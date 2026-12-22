"""Draw the figure of the page about other solvers.

It needs ``pip install "watex[pygimli,simpeg]"``.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
NAMES = {
    "watex": "WATex",
    "pygimli": "pyGIMLi",
    "simpeg": "SimPEG",
}


def make_line():
    """A fracture zone under a weathered layer, on a hill."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    x = plan.electrodes["x"]
    plan = wx.ElectricalSurvey(
        plan.to_frame(),
        topography=pd.DataFrame(
            {"x": x, "elevation": 10 * np.sin(x / 50)}
        ),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(800.0)
    rho[mesh.box(x=(70, 85))] = 100
    rho[mesh.box(depth=(0, 6))] = 60
    ground = wx.Ground2D(mesh, rho)
    usual = ground.response(plan)
    for name in ("pygimli", "simpeg"):
        apart = np.log(ground.response(plan, solver=name) / usual)
        print(
            f"{name}: usual difference "
            f"{100 * np.sqrt(np.mean(apart**2)):.2f}%, "
            f"largest {100 * np.abs(apart).max():.2f}%"
        )
    return ground.simulate(plan, random_state=0)


def make_figure():
    """The same line, inverted with the three solvers."""
    line = make_line()
    figure, axes = plt.subplots(
        3, 1, figsize=(8, 8.4), layout="constrained"
    )
    levels = [40, 60, 90, 135, 200, 300, 450, 700, 1000]
    found = {}
    for ax, (name, title) in zip(axes, NAMES.items(), strict=True):
        start = perf_counter()
        ert = wx.ERT(solver=name).fit(line)
        spent = perf_counter() - start
        found[name] = ert.section_
        seen = found["watex"]["coverage"] > 0.05
        ratio = np.log(
            ert.section_["resistivity"] / found["watex"]["resistivity"]
        )
        print(
            f"{name}: {spent:.0f} s, misfit {ert.misfit_:.2f}%, usual "
            f"difference {100 * ratio[seen].abs().median():.1f}%"
        )
        ert.plot(ax=ax, levels=levels, title=title)
    file = IMAGES / "user_guide" / "solvers_same_line.png"
    figure.savefig(file, dpi=130, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    make_figure()
