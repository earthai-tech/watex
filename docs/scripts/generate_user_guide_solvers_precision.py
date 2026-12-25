"""Draw the figures of the page about the precision of the solvers.

It needs ``pip install "watex[pygimli,simpeg]"``.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx
from watex.forward import LayeredEarth, make_solver

IMAGES = Path(__file__).parents[1] / "source" / "images"
NAMES = {"watex": "WATex", "pygimli": "pyGIMLi", "simpeg": "SimPEG"}
COLORS = {
    "watex": "#15458f",
    "pygimli": "#f7931e",
    "simpeg": "#b0308a",
}
MARKERS = {"watex": "o", "pygimli": "s", "simpeg": "^"}
SOIL = [100, 20, 1000], [5, 10]


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def compare(cells):
    """Return the exact curve, and that of each solver.

    A Wenner line over three layers, whose exact answer is known.
    """
    plan = wx.make_survey(
        "wenner", n_electrodes=31, spacing=5, dipoles=range(1, 11)
    )
    mesh = wx.Mesh2D.from_survey(plan, cells=cells, depth=75)
    # The limits of the layers must be limits of cells.
    depth = np.unique(np.append(mesh.depth, [5, 15]))
    keep = np.append(True, np.diff(depth) > 1e-9)
    mesh = wx.Mesh2D(mesh.x, depth[keep])
    rho = np.select(
        [mesh.centers["depth"] < 5, mesh.centers["depth"] < 15],
        SOIL[0][:2],
        SOIL[0][2],
    )
    table = plan.to_frame()
    space = (table["n"] - table["m"]).abs().to_numpy()
    size = np.unique(space)
    exact = LayeredEarth(*SOIL).response(1.5 * size, size / 2)
    ground = wx.Ground2D(mesh, rho)
    found = {}
    for name in NAMES:
        response = ground.response(plan, solver=name)
        found[name] = np.array(
            [response[np.isclose(space, a)].mean() for a in size]
        )
    return size, exact, found


def draw_exact():
    """The three solvers against the exact curve."""
    size, exact, found = compare(4)
    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4), layout="constrained"
    )
    fine = np.linspace(5, 50, 100)
    axes[0].plot(
        fine,
        LayeredEarth(*SOIL).response(1.5 * fine, fine / 2),
        color="black",
        label="Exact",
    )
    for name, curve in found.items():
        look = {
            "marker": MARKERS[name],
            "color": COLORS[name],
            "label": NAMES[name],
            "fillstyle": "none",
        }
        axes[0].plot(size, curve, linestyle="none", ms=8, **look)
        apart = 100 * (curve / exact - 1)
        print(name, np.round(apart, 2))
        axes[1].plot(size, apart, **look)
    axes[0].set_yscale("log")
    axes[0].set_yticks([50, 70, 100], [50, 70, 100])
    axes[0].yaxis.set_minor_formatter("")
    axes[0].set_ylabel("Apparent resistivity (ohm.m)")
    axes[0].set_title("Curve over three layers", loc="left")
    axes[0].grid(which="both", alpha=0.3)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Error (%)")
    axes[1].set_title("Error of each program", loc="left")
    axes[1].grid(alpha=0.3)
    for ax in axes:
        ax.set_xlabel("Distance between electrodes (m)")
    axes[0].legend(frameon=False)
    save(figure, "solvers_exact_layers.png")


def draw_cells_and_time():
    """The error with finer cells, and the time of longer lines."""
    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4), layout="constrained"
    )
    counts = [2, 4, 8]
    errors = {name: [] for name in NAMES}
    for cells in counts:
        _, exact, found = compare(cells)
        for name, curve in found.items():
            left = curve / exact - 1
            errors[name].append(100 * np.sqrt(np.mean(left**2)))
    lines = [16, 32, 48]
    times = {name: [] for name in NAMES}
    for count in lines:
        plan = wx.make_survey(n_electrodes=count)
        mesh = wx.Mesh2D.from_survey(plan)
        rho = mesh.fill(100.0)
        place = mesh.centers
        # Blocks as large as those of an inversion.
        blocks = np.unique(
            np.column_stack(
                [
                    np.floor(np.clip(place["x"], 0, 5 * count) / 2.5),
                    np.digitize(place["depth"], np.arange(1, 20, 2)),
                ]
            ),
            axis=0,
            return_inverse=True,
        )[1].ravel()
        for name in NAMES:
            solver = make_solver(name, mesh, plan)
            solver.sensitivity(rho, blocks)
            # Another ground, because SimPEG keeps the last result.
            start = perf_counter()
            solver.sensitivity(2 * rho, blocks)
            times[name].append(perf_counter() - start)
    for name in NAMES:
        look = {
            "marker": MARKERS[name],
            "color": COLORS[name],
            "label": NAMES[name],
        }
        print(
            name, np.round(errors[name], 2), np.round(times[name], 2)
        )
        axes[0].plot(counts, errors[name], **look)
        axes[1].plot(lines, times[name], **look)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(counts, counts)
    axes[0].set_ylim(0)
    axes[0].set_xlabel("Cells between two electrodes")
    axes[0].set_ylabel("Usual error (%)")
    axes[0].set_title("Precision", loc="left")
    axes[1].set_yscale("log")
    axes[1].set_xticks(lines)
    axes[1].set_xlabel("Electrodes on the line")
    axes[1].set_ylabel("Time of one iteration (s)")
    axes[1].set_title("Time", loc="left")
    for ax in axes:
        ax.grid(which="both", alpha=0.3)
        ax.legend(frameon=False)
    save(figure, "solvers_cells_and_time.png")


if __name__ == "__main__":
    draw_exact()
    draw_cells_and_time()
