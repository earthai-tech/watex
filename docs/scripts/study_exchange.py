"""Invert a line in WATex, in pyGIMLi and in SimPEG, side by side.

Usage:
    python study_exchange.py [file] [--topography file]
        [--programs pygimli simpeg]

Each program makes its own inversion. WATex sends the line, reads the
sections again and draws them with the same colors. The results go to
a new folder, "exchange_results". Without a file, a simulated line
over a hill is used. Install the programs with:
pip install "watex[pygimli,simpeg]"
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import watex as wx


def simulate_line():
    """A soil, a rock, and a conductive zone, over a hill."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=20, spacing=5)
    x = np.linspace(0, 95, 20)
    hill = pd.DataFrame({"x": x, "elevation": 60 + 5 * np.sin(x / 25)})
    plan = plan.with_topography(hill)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(500)
    rho[mesh.box(x=(45, 60))] = 60
    rho[mesh.box(depth=(0, 3))] = 150
    ground = wx.Ground2D(mesh, rho)
    return ground.simulate(plan, noise=0.03, random_state=0)


def invert_with_pygimli(line):
    """Return the section that pyGIMLi finds, on its own mesh."""
    from pygimli.physics import ert

    manager = ert.ERTManager(wx.to_pygimli(line))
    manager.invert(verbose=False)
    return wx.from_pygimli(manager, like=line)


def invert_with_simpeg(line):
    """Return the section that SimPEG finds."""
    from simpeg import (
        data_misfit,
        directives,
        inverse_problem,
        inversion,
        maps,
        optimization,
        regularization,
        utils,
    )
    from simpeg.electromagnetics.static import resistivity as dc

    data = wx.to_simpeg(line)
    # One cell for half of the distance between two electrodes.
    cells = wx.Mesh2D.from_survey(line, cells=2)
    middle = np.median(line.data["resistivity"])
    start = wx.Ground2D(cells, cells.fill(middle))
    mesh, rho = wx.to_simpeg(start)
    simulation = dc.Simulation2DNodal(
        mesh,
        survey=data.survey,
        rhoMap=maps.ExpMap(mesh),
        solver=utils.get_default_solver(),
        storeJ=True,
    )
    problem = inverse_problem.BaseInvProblem(
        data_misfit.L2DataMisfit(data=data, simulation=simulation),
        regularization.WeightedLeastSquares(mesh, alpha_s=1e-4),
        optimization.InexactGaussNewton(maxIter=8),
    )
    steps = [
        directives.BetaEstimate_ByEig(beta0_ratio=1),
        directives.BetaSchedule(coolingFactor=3, coolingRate=1),
        directives.TargetMisfit(),
    ]
    model = inversion.BaseInversion(problem, steps).run(np.log(rho))
    return wx.from_simpeg(mesh, np.exp(model), like=line)


PROGRAMS = {
    "pygimli": ("pyGIMLi", invert_with_pygimli),
    "simpeg": ("SimPEG", invert_with_simpeg),
}


def draw(line, ert, found):
    """Draw the sections with the same colors, where the data see."""
    values = line.data["resistivity"]
    low, high = np.log10(values.quantile([0.02, 0.98]))
    levels = np.logspace(low, high, 10).round()
    figure, axes = plt.subplots(
        1 + len(found),
        1,
        figsize=(8, 2.8 * (1 + len(found))),
        layout="constrained",
        squeeze=False,
    )
    axes = axes.ravel()
    ert.plot(ax=axes[0], levels=levels, title="WATex")
    left, right = axes[0].get_xlim()
    low, high = axes[0].get_ylim()
    for ax, (name, ground) in zip(
        axes[1:], found.items(), strict=True
    ):
        ground.mesh.plot(ground.resistivity, ax, levels=levels)
        ax.set(xlim=(left, right), ylim=(low, high))
        ax.set_title(f"Inverted by {name}, read by WATex", loc="left")
    return figure


def compare(line, ert, found):
    """Return how well each section explains the measurements."""
    rows = {"WATex": ert.misfit_}
    for name, ground in found.items():
        apart = np.log(
            ground.response(line) / line.data["resistivity"]
        )
        rows[name] = 100 * np.sqrt(np.mean(apart**2))
    return pd.Series(rows, name="misfit (%)").round(1)


def main():
    """Invert, compare, draw and save."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("--topography")
    parser.add_argument(
        "--programs",
        nargs="+",
        choices=[*PROGRAMS],
        default=["pygimli"],
    )
    given = parser.parse_args()
    if given.file:
        line = wx.read_ert(given.file, topography=given.topography)
    else:
        line = simulate_line()
    results = Path("exchange_results")
    results.mkdir(exist_ok=True)

    ert = wx.ERT().fit(line)
    found = {}
    for key in given.programs:
        name, invert = PROGRAMS[key]
        with warnings.catch_warnings():
            # Those of the other program are not about the data.
            warnings.simplefilter("ignore")
            found[name] = invert(line)
    table = compare(line, ert, found)
    print(table.to_string())
    table.to_csv(results / "misfit.csv")
    draw(line, ert, found).savefig(results / "sections.png", dpi=150)
    for ending in (".dat", ".ohm", ".obs"):
        wx.write_ert(line, results / f"line{ending}")
    print(f"Written in {results}")


if __name__ == "__main__":
    main()
