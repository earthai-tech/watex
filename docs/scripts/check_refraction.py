"""Check the depth of the rock from refraction, ERT, and both.

Usage:
    python check_refraction.py [--cases 40] [--workers 4]

Each case is a new ground with a wavy rock. Half of them have a
weathered rock, one to five metres thick, between the soil and the
fresh rock. It takes about 5 minutes.
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import watex as wx

COUNT, SPACING = 48, 3.0


def make_ground(rng):
    """Return the depth of the rock and two functions of the ground."""
    base = rng.uniform(5, 16)
    size, turn = rng.uniform(0.5, 3, 3), rng.uniform(0, 2 * np.pi, 3)
    weathered = rng.uniform(1, 5) if rng.random() < 0.5 else 0.0
    soil, more = rng.uniform(300, 800), rng.uniform(0.01, 0.06)
    hard = rng.uniform(1800, 4500)
    wet, fresh = rng.uniform(30, 300), rng.uniform(1500, 6000)

    def top(x):
        wave = sum(
            a * np.sin(2 * np.pi * x / long + b)
            for a, long, b in zip(
                size, (60, 110, 200), turn, strict=True
            )
        )
        return np.clip(base + wave, 3, 26)

    def fill(mesh, over, under):
        place = mesh.centers
        depth, rock = place["depth"], top(place["x"])
        middle = np.sqrt(over * under)
        value = np.where(depth < rock, middle, under)
        return np.where(depth < rock - weathered, over, value)

    def speed(mesh):
        depth = mesh.centers["depth"].to_numpy()
        return fill(mesh, soil * (1 + more * depth), hard)

    def rho(mesh):
        return fill(mesh, wet, fresh)

    return top, speed, rho, weathered


def try_case(seed):
    """Return the depths found at each place, and the true one."""
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    top, speed, rho, weathered = make_ground(rng)
    plan = wx.make_refraction(COUNT, spacing=SPACING)
    mesh = wx.Mesh2D.from_stations(plan.stations, depth=40, cells=3)
    times = wx.simulate_arrivals(
        plan, mesh, speed(mesh), noise=0.5, random_state=seed
    )
    array = wx.make_survey(
        "dipole_dipole", n_electrodes=COUNT, spacing=SPACING
    )
    mesh = wx.Mesh2D.from_survey(array)
    line = wx.Ground2D(mesh, rho(mesh)).simulate(
        array, random_state=seed
    )
    ert = wx.ERT(style="sharp", verbose=0).fit(line)
    both = wx.join_sections(ert, wx.SRT(verbose=0).fit(times))
    rock = both.rock_.assign(case=seed, weathered=weathered)
    print("case", seed, "done", flush=True)
    return rock.assign(true=top(rock["x"]))


def main():
    """Try all the cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=40)
    parser.add_argument("--first", type=int, default=700)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seeds = range(args.first, args.first + args.cases)
    with ProcessPoolExecutor(args.workers) as pool:
        rock = pd.concat(pool.map(try_case, seeds))
    old = rock["weathered"] > 0
    rock["kind"] = np.where(old, "weathered", "clear")
    for kind, part in [*rock.groupby("kind"), ("all", rock)]:
        print(f"\n{kind}, {part['case'].nunique()} grounds")
        for name in ("refraction", "ert", "depth"):
            away = np.abs(part[name] / part["true"] - 1)
            alone = away.groupby(part["case"]).median()
            deep = (part[name] / part["true"] - 1).median()
            print(
                f"  {name}: found on {away.notna().mean():.0%} of the "
                f"places, usual error {100 * alone.median():.0f}%, "
                f"90% within {100 * away.quantile(0.9):.0f}%, "
                f"too deep by {100 * deep:.0f}%"
            )
        known = part.dropna(subset=["depth"])
        inside = known["true"].between(known["low"], known["high"])
        for name, one in inside.groupby(known["agree"]):
            print(
                f"  agree={name}: range right in {one.mean():.0%} of "
                f"{len(one)} places"
            )
    out = rock[rock["refraction"].notna() & rock["ert"].notna()]
    out = out[~out["agree"]]
    print(f"\n{len(out)} places where the two do not agree")


if __name__ == "__main__":
    main()
