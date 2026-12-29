"""Test electrodes under water on a real lake.

A line on the bottom of the Feldungel lake, near Osnabrück in Germany,
measured by the Leibniz Institute for Applied Geophysics (W. Südekum
and T. Günther). The data are open, CC BY 4.0. Get lake.ohm from
https://github.com/gimli-org/example-data, folder ert, and give its
path. With pyGIMLi, the same line is inverted with it too:

    python check_real_lake.py lake.ohm
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from scipy.spatial import cKDTree

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [10, 14, 20, 28, 40, 56, 80, 110, 160, 220]
# Measured in the lake (ohm.m), and the elevation of its surface (m).
WATER, SURFACE = 22.5, 0


def layers(ert):
    """Resistivity at some depths, in the middle of the lake."""
    table = ert.section_
    table = table[table["x"].between(20, 72)]
    out = {}
    for top, bottom in ((0, 1), (1, 2), (2, 4), (4, 8)):
        part = table[table["depth"].between(top, bottom)]
        out[f"{top} to {bottom} m"] = part["resistivity"].median()
    return out


def draw(sections):
    """The section with the water, and without it."""
    figure, axes = plt.subplots(
        2, 1, figsize=(11, 8), layout="constrained"
    )
    for ax, (title, ert) in zip(axes, sections.items(), strict=True):
        ert.plot(ax=ax, levels=LEVELS, title=title)
    dress(figure)
    file = IMAGES / "user_guide" / "ert_real_lake.png"
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_mesh(line):
    """Triangles of the lake (3), the ground (2) and around (1)."""
    import pygimli as pg
    import pygimli.meshtools as mt

    place = line.electrodes.to_numpy(dtype=float)
    wet = np.flatnonzero(place[:, 1] < SURFACE)
    first, last = wet[0] - 1, wet[-1] + 1
    shape = pg.Mesh(2, isGeometry=True)

    def add(point, marker=0):
        return shape.createNode(pg.Pos(*point), marker=marker)

    nodes = [add(point, -99) for point in place]
    for k in range(len(place) - 1):
        # Small triangles near the electrodes.
        step = place[k + 1] - place[k]
        chain = [add(place[k] + step * f) for f in (0.1, 0.5, 0.9)]
        chain = [nodes[k], *chain, nodes[k + 1]]
        marker = 0 if first <= k < last else -1
        for left, right in zip(chain[:-1], chain[1:], strict=True):
            shape.createEdge(left, right, marker=marker)
    shape.createEdge(nodes[first], nodes[last], marker=-1)
    x0, x1 = place[0, 0], place[-1, 0]
    boxes = [
        [add(p) for p in ((x0 - d, 0), (x0 - d, -h))]
        + [add(p) for p in ((x1 + d, -h), (x1 + d, 0))]
        for d, h in ((500, 500), (2, 17))
    ]
    for box, marker in zip(boxes, (-2, 0), strict=True):
        for left, right in zip(box[:-1], box[1:], strict=True):
            shape.createEdge(left, right, marker=marker)
    ends = ((boxes[0][0], boxes[1][0]), (boxes[1][0], nodes[0]))
    ends += ((nodes[-1], boxes[1][3]), (boxes[1][3], boxes[0][3]))
    for left, right in ends:
        shape.createEdge(left, right, marker=-1)
    for point, marker, area in (
        ((-100, -100), 1, 0),
        ((40, -10), 2, 1.0),
        ((50, -1), 3, 0.5),
    ):
        shape.addRegionMarker(pg.Pos(*point), marker=marker, area=area)
    return mt.createMesh(shape, quality=33.5)


def compare(line, ert):
    """Give the same line to pyGIMLi, with the same water."""
    import pygimli as pg
    from pygimli.physics import ert as other

    mesh = make_mesh(line)
    data = pg.DataContainerERT()
    for point in line.electrodes.to_numpy(dtype=float):
        data.createSensor(list(point))
    data.resize(len(line))
    for name in "abmn":
        data.set(name, line.data[name].to_numpy(dtype=float))
    data.set("k", np.ones(len(line)))
    data.markValid(np.arange(len(line)))

    def respond(find):
        """Voltages of pyGIMLi for a resistivity at each place."""
        fine = mesh.createH2()
        place = np.array(fine.cellCenters())[:, :2]
        values = find(place, np.array(fine.cellMarkers()))
        fine.setCellMarkers(np.arange(fine.cellCount()))
        core = pg.core.DCMultiElectrodeModelling(False)
        core.setData(data)
        core.setMesh(fine, True)
        return np.array(core.response(pg.Vector(values)))

    grid = ert.mesh_
    cells = ert.section_["resistivity"].to_numpy()[ert.blocks_.cell]

    def same_section(place, marker):
        x = np.clip(place[:, 0], *(grid.x[[0, -1]] + [1e-6, -1e-6]))
        depth = np.interp(x, grid.x, grid.elevation) - place[:, 1]
        column = np.searchsorted(grid.x, x) - 1
        row = np.searchsorted(grid.depth, depth) - 1
        row = np.clip(row, 0, grid.shape[0] - 1)
        value = cells[row * grid.shape[1] + column]
        return np.where(marker == 3, WATER, value)

    voltage = ert.predicted_ / ert._solver.geometric_factor
    apart = 100 * np.abs(voltage / respond(same_section) - 1)
    print("\nThe section of WATex, calculated by both:")
    print(f"  usual difference {np.median(apart):.1f} %, ", end="")
    print(f"largest {apart.max():.1f} %")

    factor = 1 / respond(lambda place, _: np.ones(len(place)))
    data.set("k", factor)
    data.set("rhoa", line.data["resistance"].to_numpy() * factor)
    error = line.data["error"].to_numpy()
    data.set("err", np.maximum(error, 0.02))
    manager = other.ERTManager(data)
    manager.setMesh(mesh)
    manager.inv.setRegularization(1, background=True)
    manager.inv.setRegularization(2, zWeight=0.3)
    manager.inv.setRegularization(3, fix=WATER)
    manager.invert(lam=20, verbose=False, startModel=50.0)
    domain = manager.paraDomain
    place = np.array(domain.cellCenters())[:, :2]
    # Only the ground: the water is fixed.
    model = np.log(np.array(manager.model))
    table = ert.section_
    seen = (table["coverage"] > 0.02) & (table["depth"] > 0.3)
    table = table[seen & table["x"].between(4, 90)]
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
    dry = wx.read_ert(path)
    line = dry.with_water(WATER, level=SURFACE)
    model = wx.ERT(error="auto", flatness=2)
    sections = {}
    for name, survey in (
        ("With the water", line),
        ("Taken as dry ground", dry),
    ):
        ert = wx.ERT(**model.get_params()).fit(survey)
        sections[name] = ert
        print(name, f"misfit {ert.misfit_:.1f} %", layers(ert))
    draw(sections)
    for water in (15, 19, 27, 35):
        ert = wx.ERT(**model.get_params())
        ert.fit(dry.with_water(water, level=SURFACE))
        print(water, f"misfit {ert.misfit_:.1f} %", layers(ert))
    compare(line, sections["With the water"])


if __name__ == "__main__":
    main(sys.argv[1])
