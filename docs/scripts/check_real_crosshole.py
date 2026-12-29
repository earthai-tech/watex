"""Test electrodes in boreholes on real measurements.

Nine boreholes of 16 electrodes, one every 0.5 m, and an electrode
every 0.1 m. The data are open, CC BY 4.0. Get crosshole2d.dat from
https://github.com/gimli-org/example-data, folder ert, and give its
path. With pyGIMLi, the same line is inverted with it too, in some
minutes:

    python check_real_crosshole.py crosshole2d.dat
"""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from scipy.spatial import cKDTree

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [25, 35, 45, 60, 75, 95, 120, 160, 210, 280]


def draw(ert):
    """The section between the nine boreholes."""
    figure, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    ert.plot(ax=ax, levels=LEVELS)
    dress(figure)
    file = IMAGES / "user_guide" / "ert_real_boreholes.png"
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_mesh(line):
    """Triangles between the boreholes (2) and around them (1)."""
    import pygimli.meshtools as mt

    x, deep = line.stations, line.depth.max()
    size = max(np.ptp(x), deep)
    far = 6 * size
    shape = mt.createWorld(
        start=[x[0] - far, 0], end=[x[-1] + far, -far], marker=1
    ) + mt.createRectangle(
        start=[x[0] - 0.2 * size, 0],
        end=[x[-1] + 0.2 * size, -1.3 * deep],
        marker=2,
        area=(3 * line.spacing) ** 2,
        boundaryMarker=8,
    )
    for point in line.electrodes[["x", "elevation"]].to_numpy(float):
        shape.createNode(point, marker=-99)
        shape.createNode(point - [0, line.spacing / 8])
    return mt.createMesh(shape, quality=33)


def compare(line, ert):
    """Give the same line to pyGIMLi."""
    import pygimli as pg
    from pygimli.physics import ert as other

    cells = ert.section_["resistivity"].to_numpy()[ert.blocks_.cell]
    ground = wx.Ground2D(ert.mesh_, cells)
    theirs = ground.response(line, solver="pygimli")
    apart = 100 * np.abs(theirs / ert.predicted_ - 1)
    print("The section of WATex, calculated by both:")
    print(f"  usual difference {np.median(apart):.2f} %, ", end="")
    print(f"95 of 100 under {np.quantile(apart, 0.95):.1f} %")

    data = pg.DataContainerERT()
    places = line.electrodes[["x", "elevation"]].to_numpy(float)
    for point in places:
        data.createSensor(list(point))
    data.resize(len(line))
    for name in "abmn":
        data.set(name, line.data[name].to_numpy(dtype=float))
    data.markValid(np.arange(len(line)))
    data.set("k", line.geometric_factor)
    data.set("rhoa", line.data["resistivity"].to_numpy())
    data.set("err", np.full(len(line), 0.03))
    manager = other.ERTManager(data)
    manager.invert(mesh=make_mesh(line), lam=20, verbose=False)
    print(f"Misfit of pyGIMLi {manager.inv.relrms():.1f} %")
    domain = manager.paraDomain
    place = np.array(domain.cellCenters())[:, :2]
    model = np.log(np.array(manager.model))
    table = ert.section_
    x = line.stations
    inside = table["x"].between(x[0], x[-1])
    table = table[inside & (table["depth"] < line.depth.max())]
    near = cKDTree(place).query(
        table[["x", "elevation"]].to_numpy(), k=4
    )[1]
    theirs = model[near].mean(axis=1)
    ours = np.log(table["resistivity"].to_numpy())
    factor = np.exp(np.median(np.abs(theirs - ours)))
    print("The two inversions:")
    print(f"  correlation {np.corrcoef(theirs, ours)[0, 1]:.2f}, ")
    print(f"  usual difference {100 * (factor - 1):.0f} %")


def main(path):
    """Print the numbers of the page, and draw its figure."""
    line = wx.read_ert(path)
    print(line, line.arrays)
    ert = wx.ERT(max_iter=20).fit(line)
    print(f"Misfit {ert.misfit_:.1f} %, {ert.n_iter_} iterations")
    print(ert.section_["resistivity"].quantile([0.05, 0.5, 0.95]))
    draw(ert)
    compare(line, ert)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main(sys.argv[1])
