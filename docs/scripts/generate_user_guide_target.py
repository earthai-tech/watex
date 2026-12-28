"""Draw the figures of the page about TargetSection, and test it.

``python generate_user_guide_target.py test`` also prints the tables
of the page, from 48 simulated landfills. It takes two minutes.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import watex as wx
from watex.exceptions import SurveyError

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEACHATE = {"x": (40, 75), "depth": (6, 16)}
CLAY = {"x": (110, 145), "depth": (5, 14)}
METAL = {"x": (175, 200), "depth": (4, 12)}
WELLS = pd.DataFrame(
    [
        ("P1", 55, 0, 6, 0),
        ("P1", 55, 6, 16, 1),
        ("P1", 55, 16, 22, 0),
        ("P2", 70, 0, 6, 0),
        ("P2", 70, 6, 16, 1),
        ("P2", 70, 16, 20, 0),
        ("P3", 128, 0, 20, 0),
        ("P4", 90, 0, 18, 0),
    ],
    columns=["site", "x", "top", "bottom", "target"],
)


def landfill(clay=5):
    """Leachate, clay and metal in 18 m of waste."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho, ip = mesh.fill(250), mesh.fill(3)
    waste = mesh.box(depth=(0, 18))
    rho[waste], ip[waste] = 25, 8
    for body, value, size in (
        (LEACHATE, 3, 40),
        (CLAY, 5, clay),
        (METAL, 25, 60),
    ):
        rho[mesh.box(**body)], ip[mesh.box(**body)] = value, size
    ground = wx.Ground2D(mesh, rho, chargeability=ip)
    return ground.simulate(plan, random_state=0)


def show_bodies(ax):
    """Draw the true places, with their names."""
    for body, name in (
        (LEACHATE, "leachate"),
        (CLAY, "clay"),
        (METAL, "metal"),
    ):
        (left, right), (top, bottom) = body["x"], body["depth"]
        ax.plot(
            [left, right, right, left, left],
            [-top, -top, -bottom, -bottom, -top],
            color="black",
            ls="--",
            lw=1.2,
            zorder=6,
        )
        ax.text(
            right + 1.5,
            -bottom,
            name,
            fontsize=9,
            zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )


def save(figure, name):
    figure.savefig(
        IMAGES / "user_guide" / name, dpi=130, bbox_inches="tight"
    )
    plt.close(figure)


def try_one(seed):
    """Compare the ways to find leachate on one random landfill."""
    random = np.random.default_rng(seed)
    dipole = seed % 2 == 1
    plan = wx.make_survey(
        "dipole_dipole" if dipole else "wenner",
        n_electrodes=48,
        spacing=5,
        **({} if dipole else {"dipoles": range(1, 15)}),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(random.uniform(80, 500))
    ip = mesh.fill(random.uniform(1, 5))
    base = random.uniform(14, 22)
    waste = mesh.box(depth=(0, base))
    rho[waste] = random.uniform(15, 45)
    ip[waste] = random.uniform(4, 10)
    cover = mesh.box(depth=(0, 2))
    rho[cover], ip[cover] = random.uniform(20, 80), 5
    places = random.permutation([30, 95, 160])
    bodies = {}
    for place, (name, value, size) in zip(
        places,
        (
            ("leachate", (1.5, 5), (18, 60)),
            ("clay", (3, 9), (2, 7)),
            ("metal", (15, 50), (30, 80)),
        ),
        strict=True,
    ):
        # One landfill of six has no leachate.
        if name == "leachate" and seed % 6 == 5:
            continue
        if name != "leachate" and random.random() < 0.35:
            continue
        left = place + random.uniform(-8, 8)
        top = random.uniform(3, base - 8)
        bodies[name] = {
            "x": (left, left + random.uniform(15, 45)),
            "depth": (top, top + random.uniform(6, base - top)),
        }
        box = mesh.box(**bodies[name])
        rho[box], ip[box] = (
            random.uniform(*value),
            random.uniform(*size),
        )
    ground = wx.Ground2D(mesh, rho, chargeability=ip)
    fitted = wx.IP().fit(ground.simulate(plan, random_state=seed))

    def inside(table, name):
        if name not in bodies:
            return np.zeros(len(table), dtype=bool)
        body = bodies[name]
        out = table["x"].between(*body["x"])
        out &= table["depth"].between(*body["depth"])
        return out.to_numpy()

    def drill(count):
        """Log wells, the first one in the leachate."""
        random = np.random.default_rng(seed)
        body = bodies["leachate"]
        at = [np.mean(body["x"]), *random.uniform(20, 215, count - 1)]
        top, bottom = body["depth"]
        rows = []
        for i, x in enumerate(at):
            parts = [(0, 25, 0)]
            if body["x"][0] <= x <= body["x"][1]:
                parts = [
                    (0, top, 0),
                    (top, bottom, 1),
                    (bottom, 25, 0),
                ]
            rows += [(f"P{i}", x, *part) for part in parts]
        names = ["site", "x", "top", "bottom", "target"]
        return pd.DataFrame(rows, columns=names)

    ways = {
        "resistivity": wx.TargetSection(resistivity=(None, 10)),
        "limits": wx.TargetSection(),
        "types": wx.TargetSection(method="types", random_state=0),
    }
    fits = {n: way.fit(fitted) for n, way in ways.items()}
    if "leachate" in bodies:
        for count in (3, 5):
            for rule in ("svm", "lda"):
                model = wx.TargetSection(rule=rule)
                try:
                    model.fit(fitted, wells=drill(count))
                except SurveyError:
                    # The body is thinner than two blocks.
                    continue
                fits[f"{count} wells, {rule}"] = model
    rows = []
    for name, model in fits.items():
        table = model.table_
        found, real = (
            table["found"].to_numpy(),
            inside(table, "leachate"),
        )
        row = {"way": name, "seed": seed, "leachate": real.any()}
        row["marked"] = found.mean()
        if real.any():
            row["recall"] = found[real].mean()
            row["precision"] = real[found].mean() if found.any() else 0
        for other in ("clay", "metal"):
            here = inside(table, other)
            row[other] = found[here].mean() if here.any() else np.nan
        rows.append(row)
    return rows


if __name__ == "__main__":
    line = wx.IP().fit(landfill())
    limits = wx.TargetSection().fit(line)
    print(limits.zones_.round(1).to_string())
    figure = limits.plot("all")
    for ax in figure.axes[:3]:
        show_bodies(ax)
    save(figure, "target_limits.png")

    types = wx.TargetSection(method="types", random_state=0).fit(line)
    print(types.types_.round(1).to_string())
    save(types.plot(["type", "score"]), "target_types.png")

    wells = wx.TargetSection().fit(line, wells=WELLS)
    print(wells.check_wells().round(0).to_string())
    save(wells.plot("score").figure, "target_wells.png")

    line.explore(40, random_state=0)
    sure = wx.TargetSection().fit(line)
    print(sure.area_.round(-1).to_string())
    save(sure.plot(["score", "chance"]), "target_chance.png")

    if "test" in sys.argv:
        found = Parallel(-1)(
            delayed(try_one)(seed) for seed in range(100, 148)
        )
        table = pd.DataFrame(sum(found, []))
        real = table[table["leachate"]]
        names = ["recall", "precision", "clay", "metal"]
        out = 100 * real.groupby("way", sort=False)[names].mean()
        out["missed"] = real.groupby("way")["recall"].apply(
            lambda v: f"{(v < 0.05).sum()} of {len(v)}"
        )
        none = table[~table["leachate"]].groupby("way")["marked"]
        out["false lines"] = none.apply(
            lambda v: f"{(v > 0.005).sum()} of {len(v)}"
        )
        print(out.round(0).to_string())
