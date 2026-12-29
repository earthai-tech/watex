"""Compare WATex with RES3DINV on a real file of this program.

A site at the Waste Isolation Pilot Plant (New Mexico), six lines of 26
electrodes, by Yuan et al. (2026). The authors published the file that
RES3DINV read, and the one that it wrote. Get Numerical.zip from
https://doi.org/10.5281/zenodo.20349858 (CC BY 4.0), and give the
path of the folder WIPP/3D that is in it:

    python check_res3dinv.py Numerical/WIPP/3D
"""

import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from matplotlib.colors import BoundaryNorm

import watex as wx
from watex.forward import SiteGrid
from watex.plotting._depths import section_colors

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [20, 30, 45, 65, 90, 130, 190, 280, 400, 600]
COLUMNS, ROWS = 25, 15
CHOSEN = "blocky"
OPTIONS = {
    "default": {},
    "blocky": dict(style="blocky", error=0.02),
    "smooth, error 2 %": dict(error=0.02),
}


def read_result(path):
    """Read the last model of RES3DINV, and what it calculates."""
    text = path.read_text()
    limits = text[: text.index("MODEL")].splitlines()[-2]
    limits = np.array(limits.split(), dtype=float)
    last = text[text.rindex("\nMODEL") :]
    last = last[: last.index("CALCULATED")]
    layers = re.split(r"LEVEL \d+", last)[1:]
    model = np.array([layer.split() for layer in layers], float)
    model = model.reshape(len(layers), ROWS, COLUMNS)
    table = text[text.index("Error distribution") :].splitlines()
    rows = [line.split() for line in table[3:]]
    rows = [row for row in rows if len(row) == 12]
    return limits, model, np.array(rows, dtype=float)


def match(site, rows):
    """Put the rows of RES3DINV in the order of the site."""
    place = site.points[:, :2]
    ours = place[site.data[list("abmn")].to_numpy()].reshape(-1, 8)
    known = {}
    for k, row in enumerate(ours):
        a, b, m, n = map(tuple, row.reshape(4, 2))
        known[(frozenset((a, b)), frozenset((m, n)))] = k
    order = []
    for row in rows[:, 1:9]:
        a, b, m, n = map(tuple, row.reshape(4, 2))
        pair = frozenset((a, b)), frozenset((m, n))
        order.append(known.get(pair, known.get(pair[::-1], -1)))
    return np.array(order)


def respond(site, limits, model, cells=3):
    """Apparent resistivity of the model of RES3DINV, by WATex."""
    grid = SiteGrid(site, cells=cells)
    x, y, depth = grid.mesh.centers.T
    # The solver can turn the site: go back to the map.
    x, y = grid.back(np.column_stack([x, y])).T
    column = np.clip(x // 3, 0, COLUMNS - 1).astype(int)
    row = np.clip(y // 3, 0, ROWS - 1).astype(int)
    level = np.searchsorted(limits, depth, side="right") - 1
    level = np.clip(level, 0, len(model) - 1)
    rho = model[level, row, column]
    return grid.solver.measure(rho) * grid.factor


def sample(model, limits, block):
    """Read both volumes at the middle of the blocks of RES3DINV."""
    x = 3 * np.arange(COLUMNS) + 1.5
    y = 3 * np.arange(ROWS) + 1.5
    depth = (limits[1:] + limits[:-1]) / 2
    ours = np.full(model.shape, np.nan)
    for j, north in enumerate(y):
        for i, east in enumerate(x):
            try:
                under = block.at(east, north)
            except wx.exceptions.SurveyError:
                continue  # Far from the electrodes.
            ours[:, j, i] = np.exp(
                np.interp(
                    depth, under["depth"], np.log(under["resistivity"])
                )
            )
    return ours


def draw(theirs, ours, limits):
    """Maps of both volumes, with the same colors."""
    figure, axes = plt.subplots(
        2, 4, figsize=(13, 4.9), layout="constrained", sharex=True
    )
    edges = np.arange(COLUMNS + 1) * 3, np.arange(ROWS + 1) * 3
    colors, _ = section_colors(LEVELS)
    norm = BoundaryNorm(LEVELS, len(LEVELS) + 1, extend="both")
    both = {"RES3DINV": theirs, "WATex": ours}
    for row, (name, volume) in zip(axes, both.items(), strict=True):
        for k, ax in enumerate(row):
            shown = ax.pcolormesh(
                *edges, volume[k], cmap=colors, norm=norm
            )
            top, bottom = limits[k], limits[k + 1]
            ax.set_title(f"{name}, {top:.1f} to {bottom:.1f} m")
            ax.set_aspect("equal")
        row[0].set_ylabel("y (m)")
    for ax in axes[1]:
        ax.set_xlabel("x (m)")
    bar = figure.colorbar(
        shown, ax=axes, label="Resistivity (ohm.m)", spacing="uniform"
    )
    bar.ax.set_yticks(LEVELS, [str(v) for v in LEVELS])
    dress(figure)
    file = IMAGES / "user_guide" / "volume_res3dinv.png"
    figure.savefig(file, dpi=130, bbox_inches="tight")
    plt.close(figure)


def main(folder):
    """Print the numbers of the page, and draw its figure."""
    site = wx.read_ert3d(folder / "WIPP-3D.dat")
    print(site, site.log)
    limits, model, rows = read_result(folder / "WIPP-3D_inv.dat")
    order = match(site, rows)
    print(
        "measurements of RES3DINV",
        len(rows),
        "found",
        (order >= 0).sum(),
    )
    rows, order = rows[order >= 0], order[order >= 0]
    measured = site.data["resistivity"].to_numpy()[order]
    apart = np.abs(rows[:, 9] / measured - 1).max()
    print(f"measured values, largest difference {100 * apart:.2f} %")
    answer = respond(site, limits, model)[order]
    apart = 100 * np.abs(answer / rows[:, 10] - 1)
    print("Same model, calculated by both: usual difference", end=" ")
    print(np.percentile(apart, [50, 95, 100]).round(1), "%")
    apart = 100 * np.abs(rows[:, 10] / measured - 1)
    print(f"RES3DINV: mean difference {apart.mean():.1f} %", end=", ")
    print(f"middle {np.median(apart):.1f} %")
    for name, options in OPTIONS.items():
        start = time.time()
        ert = wx.ERT3D(**options).fit(site)
        found = ert.data_
        apart = 100 * np.abs(
            found["calculated"] / found["measured"] - 1
        )
        print(
            f"{name}: mean {apart.mean():.1f} %, middle "
            f"{apart.median():.1f} %, {time.time() - start:.0f} s"
        )
        ours = sample(model, limits, ert.block_)
        for k, (theirs, mine) in enumerate(
            zip(model, ours, strict=True)
        ):
            one, two = np.log(theirs.ravel()), np.log(mine.ravel())
            fine = np.isfinite(two)
            one, two = one[fine], two[fine]
            print(
                f"  {limits[k]:.1f} to {limits[k + 1]:.1f} m: "
                f"RES3DINV {np.exp(np.median(one)):.0f}, WATex "
                f"{np.exp(np.median(two)):.0f} ohm.m, correlation "
                f"{np.corrcoef(one, two)[0, 1]:.2f}, usual factor "
                f"{np.exp(np.median(np.abs(one - two))):.2f}"
            )
        if name == CHOSEN:
            draw(model, ours, limits)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
