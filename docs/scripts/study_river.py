"""Calculate the suspended matter that a river carries.

Usage:
    python study_river.py [station] [--samples samples.csv]
        [--upstream other.csv] [--year-start 9] [--step 1h]

The station file has a date, a flow (m3/s), and a turbidity or a
concentration (mg/L). The samples have a turbidity and a
concentration. The results go to a new folder, "river_results".
Without a file, the Mara River in Kenya is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx


def main():
    """Complete the series, and add the flux of each year."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", nargs="?")
    parser.add_argument("--samples")
    parser.add_argument("--upstream")
    parser.add_argument("--year-start", type=int, default=1)
    parser.add_argument("--step", default="1h")
    parser.add_argument("--max-gap", default="30D")
    given = parser.parse_args()
    results = Path("river_results")
    results.mkdir(exist_ok=True)

    stations = {}
    if given.station is None:
        samples = wx.datasets.load_mara_samples()
        river = wx.datasets.load_mara()
        stations["Emarti"] = wx.datasets.load_mara("Emarti")
    else:
        samples = given.samples
        river = wx.read_river(given.station)
        if given.upstream:
            stations["upstream"] = wx.read_river(given.upstream)
    if samples is not None:
        curve = wx.TurbidityCurve().fit(samples)
        print(curve.summary())
        curve.plot().figure.savefig(results / "curve.png", dpi=150)
        river = curve.transform(river)

    names = ["date", "flow", "rain", "concentration"]
    river = river[[n for n in names if n in river]]
    filler = wx.GapFiller(step=given.step, max_gap=given.max_gap)
    filler.fit(river, stations=stations)
    print(filler.summary())
    print(filler.scores_.round(2))
    flux = wx.SedimentFlux(year_start=given.year_start).fit(filler)
    print(flux.summary())

    filler.data_.to_csv(results / "series.csv", index=False)
    for period in ("year", "month"):
        flux.by(period).to_csv(results / f"load_by_{period}.csv")
    filler.plot().figure.savefig(results / "missing.png", dpi=150)
    figure = flux.plot("series")[0].figure
    figure.savefig(results / "flux.png", dpi=150)
    for view in ("years", "months", "total", "time"):
        figure = flux.plot(view).figure
        figure.savefig(results / f"{view}.png", dpi=150)
    plt.close("all")
    print(f"The results are in {results.resolve()}")


if __name__ == "__main__":
    main()
