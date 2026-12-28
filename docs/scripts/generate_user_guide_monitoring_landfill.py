"""Draw the figures of the page about a landfill in time.

``python generate_user_guide_monitoring_landfill.py test`` also prints
the tables of the page, from 24 simulated landfills. It takes about
three minutes on four processors.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
DATES = ["2026-01-20", "2026-04-20", "2026-07-20"]
LEAK = {"x": (60, 85), "depth": (4, 10)}


def landfill(heat, leak=LEAK, seed=0, swing=1.0):
    """The same waste at each date. The leachate comes in July."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    random = np.random.default_rng(seed)
    fixed = np.exp(random.normal(0, 0.03, len(plan)))
    drift = random.normal(0, 0.5, len(plan))
    depth = (mesh.depth[1:] + mesh.depth[:-1]) / 2
    lines = {}
    for number, (date, table) in enumerate(heat.groupby("date")):
        warm = np.interp(depth, table["depth"], table["temperature"])
        warm = 15 + swing * (warm - 15)
        rho = 30 / np.repeat(1 + 0.02 * (warm - 25), len(mesh.x) - 1)
        part = mesh.fill(8)
        if leak is not None and number == 2:
            box = mesh.box(**leak)
            rho[box] *= 0.4
            part[box] = 25
        line = wx.Ground2D(mesh, rho, chargeability=part).simulate(
            plan,
            noise=0.007,
            chargeability_noise=0.2,
            random_state=100 * seed + number,
        )
        lines[date] = line.with_data(
            resistance=line.data["resistance"] * fixed,
            chargeability=line.data["chargeability"] + drift,
        )
    return lines


def save(figure, name):
    figure.savefig(
        IMAGES / "user_guide" / name, dpi=110, bbox_inches="tight"
    )
    plt.close(figure)


def try_one(seed):
    """Compare what is seen with and without the temperature.

    The guess of the season is wrong by up to 20 percent.
    """
    random = np.random.default_rng(seed)
    heat = wx.season_temperature(DATES, mean=15, swing=10)
    leak = None
    if seed % 2 == 0:
        left, top = random.uniform(30, 100), random.uniform(2, 7)
        leak = {
            "x": (left, left + random.uniform(15, 30)),
            "depth": (top, top + random.uniform(4, 7)),
        }
    swing = random.uniform(0.8, 1.2)
    lines = landfill(heat, leak, seed, swing)
    ways = {
        "nothing": wx.TimeLapse(wx.IP()).fit(lines),
        "season": wx.TimeLapse(wx.IP()).fit(lines, temperatures=heat),
    }
    rows = []
    for name, lapse in ways.items():
        july = DATES[-1]
        place = lapse.sections_
        seen = lapse.ert_.section_["coverage"] > 0.02
        real = np.zeros(len(place), dtype=bool)
        near = real.copy()
        if leak is not None:
            real = place["x"].between(*leak["x"])
            real &= place["depth"].between(*leak["depth"])
            # A change spreads around its place.
            near = place["x"].between(
                leak["x"][0] - 10, leak["x"][1] + 10
            )
        fall = lapse.clear_[july] & (lapse.changes_[july] < -10)
        rise = lapse.ip_clear_[july] & (lapse.ip_changes_[july] > 20)
        for what, found in (
            ("resistivity", fall),
            ("polarization", rise),
            ("both", fall & rise),
        ):
            rows.append(
                {
                    "temperature": name,
                    "found by": what,
                    "leak found": found[real].mean()
                    if real.any()
                    else np.nan,
                    "false": found[seen & ~near].mean(),
                }
            )
    return rows


if __name__ == "__main__":
    heat = wx.season_temperature(DATES, mean=15, swing=10)
    lines = landfill(heat)
    raw = wx.TimeLapse(wx.IP()).fit(lines)
    lapse = wx.TimeLapse(wx.IP()).fit(lines, temperatures=heat)
    zones = {
        "leak": LEAK,
        "top": {"x": (110, 140), "depth": (0, 3)},
    }
    for zone in zones.values():
        print(raw.zone(**zone).round(1).to_string())
        print(lapse.zone(**zone).round(1).to_string())
    for name, one in (("raw", raw), ("season", lapse)):
        ax = one.plot(DATES[-1])
        save(ax.figure, f"landfill_{name}.png")
    ax = lapse.plot(DATES[-1], kind="ip_change")
    save(ax.figure, "landfill_ip.png")

    if "test" in sys.argv:
        found = Parallel(-1)(delayed(try_one)(s) for s in range(24))
        table = pd.DataFrame(sum(found, []))
        groups = table.groupby(["temperature", "found by"], sort=False)
        print((100 * groups.mean()).round(0).to_string())
        print(groups["leak found"].agg(lambda v: (v > 0.25).sum()))
