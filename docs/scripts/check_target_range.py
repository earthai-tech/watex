"""Check the chance and the area of TargetSection on known ground.

16 simulated landfills, with leachate, clay and metal at random
places. It takes about 10 minutes on four processors.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import watex as wx

STEPS = [-0.01, 0.001, 0.1, 0.3, 0.5, 0.7, 0.9, 1]


def landfill(seed):
    """Return a survey, and the place of its leachate."""
    random = np.random.default_rng(seed)
    dipole = seed % 2 == 1
    plan = wx.make_survey(
        "dipole_dipole" if dipole else "wenner",
        n_electrodes=36,
        spacing=5,
        **({} if dipole else {"dipoles": range(1, 11)}),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(random.uniform(80, 500))
    ip = mesh.fill(random.uniform(1, 5))
    base = random.uniform(12, 18)
    waste = mesh.box(depth=(0, base))
    rho[waste] = random.uniform(15, 45)
    ip[waste] = random.uniform(4, 10)
    leachate = None
    for place, (value, size) in zip(
        random.permutation([20, 75, 125]),
        (
            ((1.5, 5), (18, 60)),
            ((3, 9), (2, 7)),
            ((15, 50), (30, 80)),
        ),
        strict=True,
    ):
        left = place + random.uniform(-5, 5)
        top = random.uniform(3, base - 7)
        body = {
            "x": (left, left + random.uniform(15, 35)),
            "depth": (top, top + random.uniform(6, base - top)),
        }
        leachate = leachate or body
        box = mesh.box(**body)
        rho[box] = random.uniform(*value)
        ip[box] = random.uniform(*size)
    ground = wx.Ground2D(mesh, rho, chargeability=ip)
    return ground.simulate(plan, random_state=seed), leachate


def check(seed):
    """Return the chance of each block, and the area of the line."""
    line, body = landfill(seed)
    ip = wx.IP().fit(line).explore(60, random_state=0)
    found = wx.TargetSection().fit(ip)
    table = found.table_
    real = table["x"].between(*body["x"])
    real &= table["depth"].between(*body["depth"])
    area = found.area_.iloc[0]
    # The blocks at the sides of a line can not be seen.
    blocks = next(iter(found._lines.values())).area
    return (
        pd.DataFrame({"chance": table["chance"], "real": real}),
        {**area, "true": float(real @ blocks)},
    )


if __name__ == "__main__":
    results = Parallel(-1)(
        delayed(check)(seed) for seed in range(200, 216)
    )
    blocks = pd.concat([table for table, _ in results])
    groups = blocks.groupby(pd.cut(blocks["chance"], STEPS))
    print(
        groups.agg(
            blocks=("real", "size"),
            chance=("chance", "mean"),
            leachate=("real", "mean"),
        ).round(2)
    )
    areas = pd.DataFrame([area for _, area in results])
    inside = areas["true"].between(areas["low"], areas["high"])
    print(areas.round(0).to_string())
    print(f"True area in the range: {inside.sum()} of {len(areas)}")
