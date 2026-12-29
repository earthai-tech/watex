"""Write the invented files of the pages about boreholes.

The water boreholes are those of a village on granite. The ore is a
vein that goes down to the east, with copper and gold. The quarry is
a granite that is broken at its top.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import watex as wx

DATA = Path(__file__).parents[1] / "source/user_guide/boreholes/data"
# The vein: a point of it, its direction, its dip and its thickness.
MIDDLE = np.array([500.0, 300.0, 250.0])
STRIKE, DIP, THICK = 10.0, 65.0, 9.0


def write_water():
    """Write the tables of four boreholes for water."""
    collars = pd.DataFrame(
        {
            "hole": ["F1", "F2", "F3", "F4"],
            "easting": [1010, 1065, 1130, 1190],
            "northing": [2004, 1997, 2006, 2000],
            "elevation": [312.0, 309.5, 306.0, 307.5],
            "length": [62, 70, 75, 58],
            "static_level": [9.8, 7.6, 5.1, 6.9],
        }
    )
    limits = {
        "F1": [0, 4, 16, 21, 62],
        "F2": [0, 5, 24, 33, 70],
        "F3": [0, 3, 31, 46, 75],
        "F4": [0, 4, 19, 23, 58],
    }
    words = "laterite", "weathered granite", "fractured granite"
    words = *words, "granite"
    rocks = [
        (hole, a, b, word)
        for hole, cuts in limits.items()
        for a, b, word in zip(cuts, cuts[1:], words, strict=False)
    ]
    tubes = {
        "F1": [(0, 15, 24, 62)],
        "F2": [(0, 24, 36, 70)],
        "F3": [(0, 18, 30, 60), (60, 60, 66, 75)],
        "F4": [(0, 18, 27, 58)],
    }
    parts = []
    for hole, rows in tubes.items():
        parts.append((hole, 0, 6, "surface casing", 219))
        for start, top, bottom, end in rows:
            if top > start:
                parts.append((hole, start, top, "casing", 125))
            parts.append((hole, top, bottom, "screen", 125))
            parts.append((hole, bottom, end, "casing", 125))
    fill = [
        (hole, a, b, word)
        for hole, end in zip(
            collars["hole"], collars["length"], strict=True
        )
        for a, b, word in (
            (0, 6, "cement"),
            (6, 11, "cuttings"),
            (11, 14, "clay"),
            (14, end, "gravel"),
        )
    ]
    inflows = [
        *(("F1", 18.5, 0.9), ("F2", 27, 2.1), ("F2", 32, 1.6)),
        *(("F3", 28, 0.8), ("F3", 38.5, 4.2), ("F3", 63, 0.5)),
        ("F4", 21.5, 1.1),
    ]
    depths = ["hole", "from", "to"]
    tables = {
        "collars": collars,
        "rocks": pd.DataFrame(rocks, columns=[*depths, "rock"]),
        "construction": pd.DataFrame(
            parts, columns=[*depths, "part", "diameter"]
        ),
        "fill": pd.DataFrame(fill, columns=[*depths, "fill"]),
        "inflows": pd.DataFrame(
            inflows, columns=["hole", "depth", "flow"]
        ),
    }
    for name, table in tables.items():
        table.to_csv(DATA / f"water_{name}.csv", index=False)


def measure_distance(place):
    """Return the distance to the middle of the vein, across it."""
    side, fall = np.radians([STRIKE + 90, DIP])
    across = np.array(
        [
            np.sin(fall) * np.sin(side),
            np.sin(fall) * np.cos(side),
            np.cos(fall),
        ]
    )
    return (place - MIDDLE) @ across


def write_ore():
    """Drill the vein with nine boreholes that bend a little."""
    draw = np.random.default_rng(5)
    rows, ways = [], []
    for j, north in enumerate((230, 290, 350)):
        for i, (east, length) in enumerate(
            ((560, 120), (610, 190), (660, 260))
        ):
            hole = f"D{3 * j + i + 1}"
            level = 372 + 0.05 * (east - 560) + 2 * j
            rows.append((hole, east, north, level, length))
            turn, dip = 270.0, 60.0
            for depth in range(0, length, 30):
                ways.append(
                    (hole, depth, round(turn, 1), round(dip, 1))
                )
                turn += draw.normal(0.4, 0.5)
                dip -= draw.uniform(0, 1.0)
    collars = pd.DataFrame(
        rows, columns=["BHID", "XCOLLAR", "YCOLLAR", "ZCOLLAR", "TD"]
    )
    ways = pd.DataFrame(ways, columns=["BHID", "AT", "AZ", "DIP"])
    empty = pd.DataFrame(
        {"BHID": collars["BHID"], "depth": collars["TD"], "x": 1.0}
    )
    holes = wx.Boreholes(empty, collars, ways)
    rocks, assays, runs = [], [], []
    for hole, end in zip(collars["BHID"], collars["TD"], strict=True):
        depth = np.arange(0.05, end, 0.1)
        place = holes.locate(hole, depth)
        away = measure_distance(
            place[["easting", "northing", "elevation"]].to_numpy()
        )
        thick = THICK * draw.uniform(0.75, 1.25) / 2
        kind = np.select(
            [
                *(np.abs(away) < thick, np.abs(away) < thick + 4),
                depth < 6,
            ],
            ["quartz vein", "breccia", "saprolite"],
            "andesite",
        )
        change = np.select(
            [np.abs(away) < thick + 2, np.abs(away) < thick + 14],
            ["silicic", "sericitic"],
            "propylitic",
        )
        new = (kind[1:] != kind[:-1]) | (change[1:] != change[:-1])
        cuts = np.r_[0, np.round(depth[1:][new] - 0.05, 1), end]
        for a, b in zip(cuts, cuts[1:], strict=False):
            row = int((a + b) / 2 / 0.1)
            rocks.append((hole, a, b, kind[row], change[row]))
        for a in np.arange(0, end, 2.0):
            b = min(a + 2, end)
            some = (depth > a) & (depth < b)
            vein = np.mean(np.abs(away[some]) < thick)
            halo = np.mean(np.abs(away[some]) < thick + 4) - vein
            copper = 0.01 + 1.5 * vein + 0.25 * halo
            copper *= draw.lognormal(0, 0.35)
            gold = (0.02 + 2.6 * vein + 0.3 * halo) * draw.lognormal(
                0, 0.7
            )
            lost = draw.exponential(2) + (vein + halo) * draw.uniform(
                0, 28
            )
            runs.append(
                (
                    *(hole, a, b, round(max(100 - lost, 40), 0)),
                    round(max(92 - 2 * lost, 0), 0),
                )
            )
            if halo + vein == 0 and np.abs(away[some]).min() > 30:
                continue  # poor core that was not sent
            assays.append(
                (
                    *(hole, a, b, max(round(copper, 3), 0.005)),
                    "<0.05" if gold < 0.05 else round(gold, 2),
                )
            )
    depths = ["BHID", "FROM", "TO"]
    tables = {
        "collars": collars,
        "directions": ways,
        "rocks": pd.DataFrame(
            rocks, columns=[*depths, "rock", "alteration"]
        ),
        "assays": pd.DataFrame(assays, columns=[*depths, "Cu", "Au"]),
        "core": pd.DataFrame(
            runs, columns=[*depths, "recovery", "RQD"]
        ),
        "controls": make_controls(draw),
    }
    for name, table in tables.items():
        table.to_csv(DATA / f"ore_{name}.csv", index=False)


def make_controls(draw):
    """Return the control samples of a machine that moves."""
    moved = np.r_[np.zeros(26), np.linspace(0.01, 0.07, 10)]
    first = np.round(draw.lognormal(-0.6, 0.8, 40), 3)
    standards = pd.DataFrame(
        {
            "kind": "standard",
            "value": (0.82 + draw.normal(0, 0.018, 36) + moved).round(
                3
            ),
            "expected": 0.82,
            "deviation": 0.02,
        }
    )
    blanks = pd.DataFrame(
        {"kind": "blank", "value": draw.uniform(0, 0.012, 30).round(3)}
    )
    blanks.loc[17, "value"] = 0.064
    pairs = pd.DataFrame(
        {
            "kind": "duplicate",
            "value": (first * draw.lognormal(0, 0.07, 40)).round(3),
            "expected": first,
        }
    )
    return pd.concat([standards, blanks, pairs], ignore_index=True)


def write_quarry():
    """Core six boreholes in a granite, in runs of 1.5 m."""
    draw = np.random.default_rng(11)
    # Places, then where the granite begins, and the sound one.
    sites = {
        "SC1": (120, 80, 214.0, 3.0, 4.5),
        "SC2": (180, 84, 217.5, 4.5, 9.0),
        "SC3": (240, 78, 219.0, 1.5, 3.0),
        "SC4": (125, 140, 212.5, 6.0, 7.5),
        "SC5": (184, 138, 216.0, 3.0, 9.0),
        "SC6": (243, 142, 218.0, 1.5, 4.5),
    }
    end, long = 24.0, 1.5
    core, loads, tests = [], [], []
    for hole, (_, _, _, top, good) in sites.items():
        for a in np.arange(0, end, long):
            b = a + long
            # A crushed zone crosses the borehole SC5.
            crushed = hole == "SC5" and 15 <= a < 18
            if a < top:
                name, back, part, load = "laterite", 0.55, 0.0, 0.0
                breaks = np.nan
            elif a < good or crushed:
                name, back, part, load = "granite", 0.86, 0.1, 2.2
                breaks = draw.integers(16, 26)
            else:
                name, back, part, load = "granite", 0.98, 0.78, 5.6
                breaks = draw.integers(2, 8)
            back = min(back + draw.normal(0, 0.03), 1)
            part = min(max(part + draw.normal(0, 0.05), 0), back)
            part = part if a >= top else 0
            core.append(
                (
                    *(hole, a, b, name, round(back * long, 2)),
                    *(round(part * long, 2), breaks),
                )
            )
            if load:
                for depth in (a + 0.4, a + 1.1):
                    loads.append(
                        (
                            *(hole, round(depth, 1)),
                            round(load * draw.lognormal(0, 0.2), 2),
                        )
                    )
        # One sample of the laboratory for half of the good rock.
        half = good + round((end - good) / 2 / long) * long
        for a, b in ((good, half), (half, end)):
            soft = 9 if hole == "SC4" else 0
            wear = 24 + soft + draw.normal(0, 1)
            rub = 13 + soft / 2 + draw.normal(0, 0.7)
            tests.append((hole, a, b, round(wear), round(rub)))
    names = ["easting", "northing", "elevation"]
    collars = pd.DataFrame(
        [(h, *row[:3]) for h, row in sites.items()],
        columns=["hole", *names],
    )
    depths = ["hole", "from", "to"]
    tables = {
        "collars": collars,
        "core": pd.DataFrame(
            core,
            columns=[*depths, "rock", "recovery", "RQD", "fractures"],
        ).astype({"fractures": "Int64"}),
        "point_load": pd.DataFrame(
            loads, columns=["hole", "depth", "Is50"]
        ),
        "tests": pd.DataFrame(tests, columns=[*depths, "LA", "MDE"]),
    }
    for name, table in tables.items():
        table.to_csv(DATA / f"quarry_{name}.csv", index=False)


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    write_water()
    write_ore()
    write_quarry()
