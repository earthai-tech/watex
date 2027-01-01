"""Draw the figures of the pages about the stations."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import watex as wx
from watex.plotting._style import tidy

IMAGES = Path(__file__).parents[1] / "source/images/user_guide"
# False alerts in a month and percent of the sudden pollutions seen,
# on real series: three standard deviations, then WaterWatch. The
# series of Sandy Creek and Pioneer River are those of Leigh et al.
# (2019), which are not in WATex.
REAL = {
    "Sandy Creek, conductivity": ((1.91, 71), (0.17, 98)),
    "Sandy Creek, turbidity": ((2.84, 67), (0.76, 98)),
    "Pioneer River, conductivity": ((1.47, 82), (0.21, 100)),
    "Pioneer River, turbidity": ((1.65, 75), (0.22, 100)),
    "Mara River, turbidity": ((2.52, 67), (0.97, 77)),
}


def save(ax, name):
    """Save a figure where the page looks for it."""
    ax.figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def draw_real():
    """Compare both rules on the real rivers."""
    _, ax = plt.subplots(figsize=(7.5, 4.6))
    for old, new in REAL.values():
        ax.plot(*zip(old, new, strict=True), color="#c9ccd1", zorder=1)
    for k, (label, color, marker) in enumerate(
        [
            ("Three standard deviations", "#d9480f", "s"),
            ("WaterWatch", "#1c5fd4", "o"),
        ]
    ):
        points = [rule[k] for rule in REAL.values()]
        ax.scatter(
            *zip(*points, strict=True),
            s=55,
            color=color,
            marker=marker,
            label=label,
            zorder=2,
        )
    ax.set(xlim=(0, 3.1), ylim=(50, 103))
    ax.set_xlabel("False alerts in a month")
    ax.set_ylabel("Sudden pollutions seen (%)")
    ax.legend(loc="lower left")
    return tidy(ax, "Two rules on five real series", below=None)


def main():
    """Draw one figure for each tool."""
    station = wx.simulate_station()
    probe = wx.ProbeCorrection()
    probe.fit(station.records, station.visits)
    save(probe.plot("conductivity"), "probe_correction.png")

    watch = wx.WaterWatch({"turbidity": 400, "ph": (6, 9)})
    watch.fit(station.records, visits=station.visits)
    save(watch.plot("turbidity"), "water_watch.png")
    save(draw_real(), "water_watch_real.png")

    river = wx.simulate_station(60, sites=3)
    network = wx.StationNetwork(["S1", "S2", "S3"])
    save(network.fit(river.records).plot(), "station_network.png")

    parts = pd.DataFrame(
        [
            ("board asleep", 3.7, 0.5, None, "always"),
            ("board awake", 3.7, 80, 40, "measure"),
            ("probes", 5.0, 120, 30, "measure"),
            ("network", 3.7, 250, 40, "message"),
        ],
        columns=["name", "volts", "current", "seconds", "per"],
    )
    power = wx.StationPower(battery=22, panel=6).fit(parts)
    save(power.plot(), "station_power.png")


if __name__ == "__main__":
    main()
