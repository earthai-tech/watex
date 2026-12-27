"""Test the range of ERT.explore on grounds that are known.

Each ground is simulated with 32 electrodes and 3 percent of noise:
one to three blocks, gradual changes, or three layers. The range of 90
percent should hold the true value in about 90 blocks of 100. The
calculation takes about 5 minutes with 4 processors.

    python docs/scripts/check_section_ranges.py
"""

import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

import watex as wx

KINDS = ("1 to 3 blocks", "Gradual changes", "3 layers")
#: The seeds of the grounds, the same for each kind.
SEEDS = range(8)
LENGTH, SPACING = 155, 5


def make_ground(kind, mesh, random):
    """Return the resistivity of each cell."""
    usual = 10 ** random.uniform(1.5, 3)
    rho = mesh.fill(usual)

    def another():
        return usual * 10 ** random.uniform(-1, 1)

    if kind == "1 to 3 blocks":
        for _ in range(random.integers(1, 4)):
            x, top = random.uniform(10, 120), random.uniform(1, 15)
            place = mesh.box(
                x=(x, x + random.uniform(10, 40)),
                depth=(top, top + random.uniform(4, 15)),
            )
            rho[place] = another()
    elif kind == "3 layers":
        for top in np.cumsum(random.uniform(2, 10, 2)):
            rho[mesh.box(depth=(top, 1e4))] = another()
    else:
        hills = [
            (
                random.uniform(0, LENGTH),
                random.uniform(0, 25),
                random.uniform(15, 40),
                random.uniform(5, 12),
                random.uniform(-1.8, 1.8),
            )
            for _ in range(5)
        ]
        for x, z in product(range(0, LENGTH, 5), range(0, 40, 2)):
            size = sum(
                height
                * np.exp(
                    -(((x - at) / w) ** 2) - ((z - down) / h) ** 2
                )
                for at, down, w, h, height in hills
            )
            place = mesh.box(x=(x, x + 5), depth=(z, z + 2))
            rho[place] = usual * np.exp(size)
    return rho


def judge(kind, seed):
    """Return the part of one ground that the range holds."""
    warnings.simplefilter("ignore")
    random = np.random.default_rng(1000 + seed)
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = make_ground(kind, mesh, random)
    line = wx.Ground2D(mesh, rho).simulate(
        plan, noise=0.03, random_state=seed
    )
    ert = wx.ERT().fit(line).explore(40, random_state=0)
    table = ert.section_
    # The truth of a block is the mean of its cells.
    block = np.ravel(ert.blocks_.cell)
    truth = np.bincount(block, np.log(np.ravel(rho)), len(table))
    truth = np.exp(truth / np.bincount(block, minlength=len(table)))
    held = (truth >= table["low"]) & (truth <= table["high"])
    held = held[table["x"].between(SPACING, LENGTH - SPACING)]
    upper = table["depth"] < table["depth"].max() / 2
    zones = []
    for x, top in product(range(20, 120, 20), range(0, 20, 5)):
        zone = ert.zone(x=(x, x + 20), depth=(top, top + 5))
        inside, area = ert._inside((x, x + 20), (top, top + 5))
        mean = np.average(np.log(truth[inside]), weights=area)
        zones.append(zone["low"] <= np.exp(mean) <= zone["high"])
    return {
        "ground": kind,
        "all": held.mean(),
        "upper half": held[upper].mean(),
        "lower half": held[~upper].mean(),
        "zones": np.mean(zones),
        "high / low": (table["high"] / table["low"]).median(),
    }


def main():
    jobs = list(product(KINDS, SEEDS))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(judge, *zip(*jobs, strict=True)))
    table = pd.DataFrame(rows).groupby("ground", sort=False)
    print(table.mean().round(2).to_string())


if __name__ == "__main__":
    main()
