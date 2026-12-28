"""Check the range of WaterContent on 24 simulated landfills.

Each one has its own law, its own leachate and its own temperature,
drawn inside of the ranges that are given. The water changes from
place to place. It takes about 8 minutes on four processors.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree

import watex as wx


def landfill(seed):
    """Return a survey, the mesh, and its true water content."""
    random = np.random.default_rng(seed)
    dipole = seed % 2 == 1
    plan = wx.make_survey(
        "dipole_dipole" if dipole else "wenner",
        n_electrodes=30,
        spacing=5,
        **({} if dipole else {"dipoles": range(1, 10)}),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    x = (mesh.x[1:] + mesh.x[:-1]) / 2
    depth = (mesh.depth[1:] + mesh.depth[:-1]) / 2
    # Patches of 10 to 20 m sideways, and 3 m downwards.
    side, down = np.arange(-300, 500, 2.5), np.arange(0, 120, 1.0)
    noise = gaussian_filter(
        random.normal(size=(len(down), len(side))), (3, 5)
    )
    noise *= 0.05 / noise.std()
    level = random.uniform(8, 16)
    dry, wet = random.uniform(0.15, 0.3), random.uniform(0.4, 0.55)
    content = np.empty((len(depth), len(x)))
    for i, z in enumerate(depth):
        mean = dry if z < level else wet
        row = noise[np.abs(down - z).argmin()]
        content[i] = mean + np.interp(x, side, row)
    content = content.clip(0.08, 0.65)
    water = np.exp(random.uniform(*np.log([0.4, 0.8])))
    factor = np.exp(random.uniform(*np.log([1.0, 2.2])))
    exponent = np.exp(random.uniform(*np.log([1.8, 2.4])))
    warm = 1 + 0.02 * (temperature(depth)[:, None] - 25)
    rho = factor * water / warm * content**-exponent
    ground = wx.Ground2D(mesh, rho.reshape(mesh.fill(1).shape))
    line = ground.simulate(plan, random_state=seed)
    place = np.stack(np.meshgrid(x, depth), -1).reshape(-1, 2)
    return line, KDTree(place), content.ravel()


def temperature(depth):
    """Warmer with the depth, as in an active landfill."""
    return np.interp(depth, [0, 5, 20], [15, 30, 45])


def check(seed):
    """Compare the answers with the truth, in three cases."""
    line, near, truth = landfill(seed)
    random = np.random.default_rng(seed)
    ert = wx.ERT().fit(line).explore(40, random_state=0)
    warm = pd.DataFrame({"depth": [0, 5, 20]})
    warm["temperature"] = temperature(warm["depth"])
    rows = [
        (x, z, truth[near.query((x, z))[1]] + random.normal(0, 0.03))
        for x in random.uniform(45, 100, 2)
        for z in range(2, 18, 3)
    ]
    samples = pd.DataFrame(rows, columns=["x", "depth", "content"])
    samples = samples.rename(columns={"content": "water_content"})
    samples["water_content"] = samples["water_content"].clip(0.01)
    cases = {
        "no sample": (warm, None),
        "temperature forgotten": (25, None),
        "2 boreholes": (warm, samples),
    }
    out = []
    for name, (heat, given) in cases.items():
        model = wx.WaterContent(
            (0.4, 0.8), temperature=heat, random_state=0
        ).fit(ert, samples=given)
        table = model.table_
        real = truth[near.query(table[["x", "depth"]])[1]]
        zone = {"x": (30, 115), "depth": (0, 18)}
        inside = table["x"].between(*zone["x"])
        inside &= table["depth"].between(*zone["depth"])
        mean = model.zone(**zone).loc["mean"]
        weight = model._area[inside]
        known = np.average(real[inside], weights=weight)
        wrong = table["water_content"] - real
        good = table["low"].le(real) & table["high"].ge(real)
        row = {
            "case": name,
            "seed": seed,
            "true": known,
            **mean,
            "block_error": np.sqrt((wrong[inside] ** 2).mean()),
            "blocks_inside": good[inside].mean(),
        }
        if given is not None:
            row["hidden_error"] = model.check_samples().attrs["error"]
        out.append(row)
    return out


if __name__ == "__main__":
    rows = Parallel(-1)(delayed(check)(s) for s in range(400, 424))
    table = pd.DataFrame(sum(rows, []))
    table["inside"] = table["true"].between(
        table["low"], table["high"]
    )
    table["mean_error"] = (table["median"] - table["true"]).abs()
    table["width"] = table["high"] - table["low"]
    print(table.round(2).to_string())
    names = ["inside", "mean_error", "width", "block_error"]
    names += ["blocks_inside", "hidden_error"]
    groups = table.groupby("case", sort=False)
    print(groups[names].mean().round(3).to_string())
