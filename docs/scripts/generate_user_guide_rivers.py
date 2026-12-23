"""Draw the figures of the pages about rivers."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import lfilter

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
COLORS = {"rating": "#f47230", "trees": "#009e73"}


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def read_mara():
    """Give the curve, and the two stations with their matter."""
    samples = wx.datasets.load_mara_samples()
    curve = wx.TurbidityCurve().fit(samples)
    river = curve.transform(wx.datasets.load_mara())
    upstream = curve.transform(wx.datasets.load_mara("Emarti"))
    return curve, river, upstream


def simulate_river(seed, years=3):
    """Simulate a river whose floods wash a stock of loose matter.

    The first flood after a calm period carries more matter than the
    next one with the same flow. A curve of the flow cannot see it.
    """
    random = np.random.default_rng(seed)
    number = years * 365 * 24
    day = np.arange(number) / 24
    season = 0.5 + 0.5 * np.cos(2 * np.pi * (day - 20) / 365.25)
    storm = random.random(number) < 0.006 * (0.4 + season)
    rain = storm * random.gamma(1.2, 25, number)
    rain = lfilter(np.ones(6) / 6, 1, rain)
    fast = lfilter([1], [1, -np.exp(-1 / 20)], rain)
    slow = lfilter([1], [1, -np.exp(-1 / 500)], rain)
    flow = 5 + 4 * season + 1.5 * fast + 0.12 * slow
    stock, left = np.empty(number), 1.0
    for i in range(number):
        left += (1.6 - left) / (24 * 25)
        left -= left * min(0.004 * rain[i] + 0.0004 * fast[i], 0.5)
        stock[i] = left
    keep = np.exp(-1 / 60)
    noise = 0.35 * np.sqrt(1 - keep**2) * random.normal(size=number)
    noise = lfilter([1], [1, -keep], noise)
    matter = 8 * (flow / 8) ** 1.6 * stock**1.5
    matter *= np.exp(0.12 * rain + noise)
    dates = pd.date_range("2021-01-01", periods=number, freq="1h")
    return pd.DataFrame(
        {
            "date": dates,
            "flow": flow,
            "rain": rain,
            "concentration": matter,
        }
    )


def make_flux():
    """The curve, the flux of a year, and its totals."""
    curve, river, _ = read_mara()
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 5.2), layout="constrained"
    )
    curve.plot(ax=axes[0])
    flux = wx.SedimentFlux().fit(river)
    flux.plot("time", ax=axes[1])
    save(figure, "river_turbidity_and_time.png")
    axes = flux.plot("series", start="2014-10", end="2014-12-14")
    save(axes[0].figure, "river_flux.png")
    figure, axes = plt.subplots(
        1, 2, figsize=(14, 4.8), layout="constrained"
    )
    flux.plot("years", ax=axes[0])
    flux.plot("total", ax=axes[1])
    save(figure, "river_totals.png")


def make_gap():
    """Two weeks hidden from the Mara River."""
    _, river, upstream = read_mara()
    hidden = river["date"].between("2014-10-20", "2014-11-05")
    damaged = river[["date", "flow", "concentration"]].copy()
    damaged.loc[hidden, "concentration"] = np.nan
    filler = wx.GapFiller(max_gap="20D", method="trees")
    filler.fit(damaged, stations={"Emarti": upstream})
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
        layout="constrained",
        width_ratios=(2, 1),
    )
    filler.plot(start="2014-10-08", end="2014-11-18", ax=axes[0])
    axes[0].plot(
        river["date"][hidden],
        river["concentration"][hidden],
        color="0.35",
        lw=1,
        label="Hidden from WATex",
    )
    axes[0].legend(
        loc="lower left",
        bbox_to_anchor=(0, -0.32),
        ncols=4,
        frameon=False,
        fontsize="small",
    )
    filler.plot("test", ax=axes[1])
    save(figure, "river_gap.png")


def make_models():
    """The rating curve and the trees on a river with rain."""
    truth = simulate_river(4)
    damaged = truth.copy()
    start, end = pd.Timestamp("2022-11-01"), pd.Timestamp("2022-12-05")
    hidden = truth["date"].between(start, end)
    damaged.loc[hidden, "concentration"] = np.nan
    figure, axes = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, layout="constrained"
    )
    part = truth[hidden]
    axes[0].plot(
        part["date"],
        part["concentration"],
        color="0.2",
        lw=2,
        label="True value, hidden",
    )
    axes[1].plot(
        part["date"],
        (part["flow"] * part["concentration"] * 3.6e-3).cumsum(),
        color="0.2",
        lw=2,
    )
    for method, color in COLORS.items():
        filler = wx.GapFiller(method=method).fit(damaged)
        found = filler.data_[hidden.to_numpy()]
        axes[0].plot(
            found["date"],
            found["concentration"],
            color=color,
            lw=1.4,
            label=f"Estimated, method {method!r}",
        )
        axes[1].plot(
            found["date"],
            (found["flow"] * found["concentration"] * 3.6e-3).cumsum(),
            color=color,
            lw=1.4,
        )
    axes[0].set(yscale="log", ylabel="Suspended matter (mg/L)")
    axes[0].legend(frameon=False)
    axes[1].set(ylabel="Carried since the start of the gap (t)")
    axes[1].xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(axes[1].xaxis.get_major_locator())
    )
    for ax in axes:
        ax.grid(color="#e7e7e7")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    save(figure, "river_models.png")


def check_models(numbers=range(20)):
    """Print the errors on simulated rivers, for the table."""
    rows = []
    for seed in numbers:
        truth = simulate_river(seed)
        random = np.random.default_rng(1000 + seed)
        damaged = truth.copy()
        for _ in range(12):
            first = random.integers(0, len(truth) - 800)
            last = first + random.integers(48, 700)
            damaged.loc[first:last, "concentration"] = np.nan
        gap = damaged["concentration"].isna().to_numpy()
        real = truth["concentration"].to_numpy()
        load = (truth["flow"] * real).sum() * 3.6e-3
        for method in COLORS:
            filler = wx.GapFiller(method=method).fit(damaged)
            found = filler.data_[gap]
            wrong = np.log(found["concentration"] / real[gap])
            flux = wx.SedimentFlux(
                flow_error=0, concentration_error=0
            ).fit(filler)
            low, high = flux.total_interval_
            rows.append(
                {
                    "method": method,
                    "error": np.exp(np.sqrt(np.mean(wrong**2))),
                    "inside": 100
                    * np.mean(
                        (real[gap] >= found["low"])
                        & (real[gap] <= found["high"])
                    ),
                    "total inside": low <= load <= high,
                    "total error": 100 * abs(flux.total_ / load - 1),
                }
            )
    table = pd.DataFrame(rows).groupby("method")
    print(table.median(numeric_only=True).round(2))
    print(table["total inside"].sum())


def make_contaminants():
    """The limits, the trends and the loads of the simulated river."""
    from watex.cli._examples import make_contaminants, make_river

    samples = make_contaminants()
    quality = wx.SedimentQuality().fit(samples)
    save(quality.plot().figure, "river_limits.png")
    names = ["lead", "cadmium", "total PCB"]
    axes = quality.plot("trend", substances=names)
    save(axes.flat[0].figure, "river_trends.png")
    filler = wx.GapFiller().fit(make_river())
    flux = wx.ContaminantFlux().fit(filler, samples)
    figure, axes = plt.subplots(
        2, 2, figsize=(12, 7.5), layout="constrained"
    )
    names = ["lead", "total PCB"]
    flux.plot("years", substances=names, ax=axes[0])
    flux.plot("series", substances=names, ax=axes[1])
    save(figure, "river_contaminants.png")


def make_budget():
    """The matter and the lead of three tributaries."""
    from watex.cli._examples import make_basin

    files = make_basin()
    names = ("alpine", "southern", "northern", "outlet")
    lab = files["lead.csv"]
    flux = {
        n: wx.ContaminantFlux().fit(
            files[f"{n}.csv"], wx.read_contaminants(lab, site=n)
        )
        for n in names
    }
    outlet = flux.pop("outlet")
    budget = wx.FluxBudget(year_start=9).fit(outlet, flux)
    figure, axes = plt.subplots(
        1, 2, figsize=(14, 4.8), layout="constrained"
    )
    budget.plot("years", ax=axes[0])
    budget.plot("months", ax=axes[1])
    save(figure, "river_budget.png")
    save(budget.plot("stored").figure, "river_stored.png")
    budget = wx.FluxBudget(year_start=9)
    budget.fit(outlet, flux, substance="lead")
    save(budget.plot("share").figure, "river_lead.png")


if __name__ == "__main__":
    make_flux()
    make_gap()
    make_models()
    make_contaminants()
    make_budget()
    check_models()
