"""Learn the rule of the rock depth on simulated quarries, and test it.

It writes ``watex/interpretation/_rule.py``. Run it when the reading
of the sections or the inversion changes::

    export OPENBLAS_NUM_THREADS=1
    python learn_rock_top.py simulate folder
    python learn_rock_top.py learn folder
    python learn_rock_top.py check folder
    python learn_rock_top.py places folder

``simulate`` needs about 25 minutes on four processors. It can be
stopped and started again. The quarries of the check never teach
the rule. Those named "odd" have what no quarry of the lesson has: a
rough rock, fractures in it, and boulders over it. Seeds 3000 to 3039
helped to choose ``_FASTER``, so they are not in the check.
"""

import pickle
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist

import watex as wx
from watex.interpretation._rock_top import (
    Holes,
    Reading,
    Rule,
    covariance,
    draw_tops,
    guess,
    is_strange,
    read_columns,
)

RULE = Path(wx.__file__).parent / "interpretation/_rule.py"
# First seed, and number of quarries.
KINDS = {"learn": (1000, 160), "test": (2000, 60), "odd": (3100, 60)}
COUNTS = (0, 1, 2, 4, 8, 16)
SIDE = 32
# With the most likely variances, the range of 90 percent holds the
# true volume in 83 to 88 percent of the quarries of the lesson. This
# brings it to 90 or more there.
CAUTION = 1.3


def choose_survey(random):
    """Return the electrodes, their spacing and the length."""
    spacing = float(random.choice([5.0, 5.0, 8.0, 10.0]))
    count = int(random.choice([28, 32, 36]))
    arrays = ["dipole_dipole", "dipole_dipole", "schlumberger"]
    plan = wx.make_survey(
        str(random.choice(arrays)), n_electrodes=count, spacing=spacing
    )
    return plan, spacing, (count - 1) * spacing


def place_lines(random, long):
    """Return parallel lines, and up to two lines across them."""
    lines = int(random.integers(2, 5))
    across = int(random.integers(0, 3))
    places = {
        f"E{i}": ((0, y), (long, y))
        for i, y in enumerate(np.linspace(0.1, 0.9, lines) * long)
    }
    for i, x in enumerate({0: [], 1: [0.5], 2: [0.25, 0.75]}[across]):
        places[f"C{i}"] = ((x * long, 0), (x * long, long))
    return places


def draw_surface(random, places, median, spread, reach, least, most):
    """Return a random depth of the rock at each place."""
    link = np.exp(-((cdist(places, places) / reach) ** 1.7))
    link += 1e-6 * np.eye(len(places))
    wave = random.standard_normal(len(places))
    wave = np.linalg.cholesky(link) @ wave
    return np.clip(median * np.exp(spread * wave), least, most)


def fill_section(random, x, depth, top, ground, odd):
    """Return the resistivity of a section: soil, saprolite, rock."""
    soil, sap, rock = ground["soil"], ground["sap"], ground["rock"]
    spacing, long = ground["spacing"], ground["long"]
    z = depth[:, None]
    rho = np.full((len(depth), len(x)), rock)
    if odd:
        for crack in random.uniform(0, long, 2):
            near = np.abs(x - crack) < 0.6 * spacing
            rho[:, near] = rock / random.uniform(4, 15)
    rho[z < top] = np.sqrt(sap * rock)
    rho[z < top * (1 - ground["gradual"])] = sap
    if odd:
        for _ in range(3):
            middle = random.uniform(0, long)
            level = random.uniform(0.2, 0.8) * ground["median"]
            wide = np.abs(x - middle) < 0.7 * spacing
            high = np.abs(z - level) < 0.2 * ground["median"]
            rho[wide & high & (z < top)] = rock / 2
    rho[z < ground["soil_part"] * top] = soil
    return rho


def simulate_one(seed, odd=False):
    """Return a simulated quarry: its block, and its true rock."""
    random = np.random.default_rng(seed)
    plan, spacing, long = choose_survey(random)
    mesh = wx.Mesh2D.from_survey(plan)
    x = (mesh.x[1:] + mesh.x[:-1]) / 2
    depth = (mesh.depth[1:] + mesh.depth[:-1]) / 2
    unit = spacing / 5
    places = place_lines(random, long)
    grid = np.linspace(0, long, SIDE)
    points = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    part = np.clip(x / long, 0, 1)[:, None]
    paths = [
        np.array(start) + part * np.subtract(end, start)
        for start, end in places.values()
    ]
    median = unit * random.uniform(3, 13)
    spread = random.uniform(0.2, 0.65)
    reach = long * random.uniform(0.2, 0.75)
    if odd:
        spread = random.uniform(0.5, 0.8)
        reach = long * random.uniform(0.12, 0.3)
    top = draw_surface(
        *(random, np.vstack([points, *paths]), median, spread, reach),
        *(0.3 * unit, 30 * unit),
    )
    ground = {
        "soil": 10 ** random.uniform(1.7, 3.5),
        "sap": 10 ** random.uniform(1.4, 2.5),
        "rock": 10 ** random.uniform(3.1, 4.1),
        "gradual": random.uniform(0, 0.6),
        "soil_part": random.uniform(0.05, 0.4),
        "median": median,
        "spacing": spacing,
        "long": long,
    }
    lines = {}
    tops = np.split(top[len(points) :], len(paths))
    for i, (name, line) in enumerate(zip(places, tops, strict=True)):
        rho = fill_section(random, x, depth, line, ground, odd)
        measured = wx.Ground2D(mesh, rho.ravel()).simulate(
            plan, random_state=seed * 10 + i
        )
        lines[name] = wx.ERT().fit(measured), places[name]
    return {
        "seed": seed,
        "gx": grid,
        "truth": top[: len(points)].reshape(SIDE, SIDE),
        "block": wx.make_block(lines),
        "floor": median * random.uniform(1.2, 2.2),
    }


def _simulate(work):
    folder, kind, seed = work
    file = folder / f"{kind}{seed}.pkl"
    if not file.exists():
        site = simulate_one(seed, kind == "odd")
        file.write_bytes(pickle.dumps(site))
        print(file.name, flush=True)


def simulate(folder):
    """Simulate all the quarries that the folder does not have."""
    folder.mkdir(exist_ok=True, parents=True)
    work = [
        (folder, kind, first + i)
        for kind, (first, count) in KINDS.items()
        for i in range(count)
    ]
    with Pool(4) as pool:
        pool.map(_simulate, work, chunksize=1)


def load(file):
    """Return what a quarry says, and the true depth of its rock."""
    site = pickle.loads(file.read_bytes())
    block = site["block"]
    known, reading = read_columns(block)
    x, y = np.meshgrid(block.easting, block.northing)
    place = np.c_[x[known], y[known]]
    true = RegularGridInterpolator(
        (site["gx"], site["gx"]),
        site["truth"],
        bounds_error=False,
        fill_value=None,
    )(place[:, ::-1])
    size = np.linalg.norm(np.ptp(place, axis=0))
    return site, place, reading, true, size


def learn(folder):
    """Learn the rule, and write it."""
    with Pool(4) as pool:
        sites = pool.map(load, sorted(folder.glob("learn*.pkl")))
    random = np.random.default_rng(0)
    clues, errors, places, doubts, sizes = [], [], [], [], []
    for _, place, reading, true, size in sites:
        some = random.choice(len(place), 70, replace=False)
        clues.append(reading.clues[some])
        errors.append((np.log(true) - reading.depth)[some])
        places.append(place[some])
        doubts.append(reading.doubt[some])
        sizes.append(size)
    low, high = np.percentile(np.vstack(clues), [1, 99], axis=0)
    low[0] = high[0] = 1
    low[7], high[7] = 0, 1
    clues = [np.clip(part, low, high) for part in clues]
    every = np.vstack(clues)
    weights = np.linalg.solve(
        every.T @ every + 3 * np.eye(every.shape[1]),
        every.T @ np.concatenate(errors),
    )
    left = [
        error - part @ weights
        for error, part in zip(errors, clues, strict=True)
    ]
    work = [
        (reach, between, left, places, doubts, sizes)
        for reach in (0.2, 0.4, 0.8, 1.6, 3.0)
        for between in (1, 3, 10, 30)
    ]
    with Pool(4) as pool:
        best = max(pool.map(_score, work, chunksize=1))
    _, common, local, reach, between = best
    others = common, round(CAUTION * local, 3), reach, between
    numbers = [np.round(v, 4).tolist() for v in (weights, low, high)]
    write(Rule(*map(tuple, numbers), *others))


def _score(work):
    """Return the best variances for one reach, by likelihood."""
    reach, between, left, places, doubts, sizes = work
    links = []
    for place, doubt, size in zip(places, doubts, sizes, strict=True):
        grow = np.sqrt(1 + between * doubt**2)
        away = cdist(place, place) / (reach * size)
        links.append(np.exp(-away) * np.outer(grow, grow))
    best = None
    for common in (0.001, 0.01, 0.03, 0.06, 0.1):
        for local in (0.04, 0.07, 0.1, 0.15, 0.25, 0.4):
            total = 0.0
            for link, error in zip(links, left, strict=True):
                spread = common + local * link
                spread += 0.0025 * np.eye(len(error))
                root = np.linalg.cholesky(spread)
                z = np.linalg.solve(root, error)
                total -= z @ z / 2 + np.log(np.diag(root)).sum()
            tried = (total, common, local, reach, between)
            best = tried if best is None else max(best, tried)
    return best


def write(rule):
    """Write the rule in the package."""
    rows = []
    for name, value in rule._asdict().items():
        if isinstance(value, tuple):
            rows += [f"    {name}=("]
            rows += [f"        {number}," for number in value]
            rows += ["    ),"]
        else:
            rows += [f"    {name}={value},"]
    text = "\n".join(
        [
            '"""The rule of the rock depth. Do not edit it by hand.',
            "",
            "Written by ``docs/scripts/learn_rock_top.py``.",
            '"""',
            "",
            "from ._rock_top import Rule",
            "",
            "RULE = Rule(",
            *rows,
            ")",
            "",
        ]
    )
    RULE.write_text(text)
    print(text)


def spread_holes(place, count, random):
    """Choose boreholes far from each other, as a team would."""
    chosen = [int(random.integers(len(place)))]
    while len(chosen) < count:
        away = cdist(place, place[chosen]).min(axis=1)
        far = np.argsort(-away)[: max(5, len(place) // 20)]
        chosen.append(int(random.choice(far)))
    return np.array(chosen)


def _check(file):
    from watex.interpretation import _rule

    rule = _rule.RULE

    site, place, reading, true, size = load(file)
    random = np.random.default_rng(site["seed"])
    drilled = spread_holes(place, max(COUNTS), random)
    # 700 columns are enough to measure a volume.
    most = min(700, len(place))
    other = random.choice(len(place), most, replace=False)
    some = np.unique(np.r_[drilled, other])
    drilled = np.searchsorted(some, drilled)
    place, true = place[some], true[some]
    reading = Reading(*(v[some] for v in reading))
    floor = site["floor"]
    volume = np.maximum(floor - true, 0).sum()
    middle = guess(reading, rule)
    spread = covariance(place, reading, rule, size)
    rows = []
    for count in COUNTS:
        at = drilled[:count]
        # The driller is right within 5 percent.
        top = true[at] * np.exp(random.normal(0, 0.05, count))
        end = np.full(count, 1.1 * floor)
        holes = Holes(at, np.where(top > end, np.nan, top), end)
        tops = draw_tops(middle, spread, holes, 400, random)
        found = np.maximum(floor - tops, 0).sum(axis=1)
        low, half, high = np.percentile(found, [5, 50, 95])
        rows.append(
            {
                "boreholes": count,
                "inside": low <= volume <= high,
                "too_much": volume < low,
                "error": abs(half / volume - 1),
                "range": (high - low) / 2 / volume,
                "strange": is_strange(reading, rule),
            }
        )
    return rows


def check(folder):
    """Print how often the range holds the true volume."""
    for kind in KINDS:
        files = sorted(folder.glob(f"{kind}*.pkl"))
        with Pool(4) as pool:
            rows = sum(pool.map(_check, files), [])
        table = pd.DataFrame(rows).groupby("boreholes")
        out = table[["inside", "too_much"]].mean()
        out[["error", "range", "strange"]] = table[
            ["error", "range", "strange"]
        ].median()
        print(f"\n{kind}: {len(files)} quarries")
        print(out.round(2))


def _compare_places(file):
    """Drill four boreholes in three ways, from none."""
    site, place, _, true, _ = load(file)
    block, floor = site["block"], site["floor"]
    random = np.random.default_rng(site["seed"])
    volume = np.maximum(floor - true, 0).sum() * block.cell[0] ** 2
    model = wx.QuarryEstimate(floor=floor, slope=90).fit(block)
    table = model.plan_boreholes(4)
    chosen = table.loc[table["planned"], ["easting", "northing"]]
    ways = {
        "none": None,
        "planned": cdist(chosen, place).argmin(axis=1),
        "random": random.choice(len(place), 4, replace=False),
        "spread": spread_holes(place, 4, random),
    }
    rows = []
    for name, at in ways.items():
        found = model
        if at is not None:
            top = true[at] * np.exp(random.normal(0, 0.05, 4))
            end = 1.1 * floor
            holes = pd.DataFrame(place[at], columns=chosen.columns)
            holes["top"] = np.where(top > end, np.nan, top)
            found = wx.QuarryEstimate(floor=floor, slope=90).fit(
                block, boreholes=holes.assign(bottom=end)
            )
        error = abs(found.volume_ / volume - 1)
        rows.append({"places": name, "error": error})
    return rows


def places(folder):
    """Print the error of the volume for each choice of places."""
    for kind in ("test", "odd"):
        files = sorted(folder.glob(f"{kind}*.pkl"))
        with Pool(4) as pool:
            rows = sum(pool.map(_compare_places, files), [])
        error = pd.DataFrame(rows).groupby("places")["error"]
        out = {
            "median": error.median(),
            "9 of 10": error.quantile(0.9),
        }
        print(f"\n{kind}: {len(files)} quarries")
        print(pd.DataFrame(out).round(2))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    globals()[sys.argv[1]](Path(sys.argv[2]))
