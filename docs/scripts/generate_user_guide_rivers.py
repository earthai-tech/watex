"""Draw the figures of the pages about rivers."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from scipy.signal import lfilter

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
COLORS = {"rating": "#f47230", "trees": "#009e73"}


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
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


def show(name, model, kind=None, **options):
    """Draw one view of a method and save it."""
    if kind is not None:
        options["kind"] = kind
    axes = model.plot(**options)
    save(np.ravel(axes)[0].figure, name)


def make_flux():
    """The curves, the flux of three months, and the totals."""
    curve, river, _ = read_mara()
    show("river_turbidity.png", curve)
    show("river_rating.png", wx.SedimentRating().fit(river))
    flux = wx.SedimentFlux().fit(river)
    months = {"start": "2014-10", "end": "2014-12-14"}
    show("river_flux.png", flux, "series", **months)
    show("river_totals.png", flux, "years")
    show("river_since.png", flux, "total")
    show("river_double.png", flux, "double")
    show("river_time.png", flux, "time")


def make_gap():
    """Two weeks hidden from the Mara River."""
    _, river, upstream = read_mara()
    hidden = river["date"].between("2014-10-20", "2014-11-05")
    damaged = river[["date", "flow", "concentration"]].copy()
    damaged.loc[hidden, "concentration"] = np.nan
    filler = wx.GapFiller(max_gap="20D", method="trees")
    filler.fit(damaged, stations={"Emarti": upstream})
    ax = filler.plot(
        start="2014-10-08", end="2014-11-18", legend="none"
    )
    ax.plot(
        river["date"][hidden],
        river["concentration"][hidden],
        color="0.3",
        lw=0.9,
        label="Hidden from WATex",
    )
    ax.legend(loc="upper left", ncols=4, framealpha=0.9)
    save(ax.figure, "river_gap.png")
    show("river_gap_test.png", filler, "test")


def make_methods():
    """The three methods around a flood that was measured."""
    from watex.cli._examples import make_river

    filler = wx.GapFiller().fit(make_river())
    show("river_methods.png", filler, "methods")
    flux = wx.SedimentFlux().fit(filler)
    show("river_months.png", flux, "months")
    show(
        "river_look.png",
        flux,
        "years",
        language="fr",
        title="Flux de MES de la rivière",
        colors={"matter": "#33506b", "estimated": "#c9d3dc"},
        frame="box",
        letters=True,
        size=(8, 5.4),
    )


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
    show("river_limits.png", quality)
    show("river_boxes.png", quality, "boxes")
    names = ["lead", "cadmium", "total PCB"]
    show("river_trends.png", quality, "trend", substances=names)
    filler = wx.GapFiller().fit(make_river())
    flux = wx.ContaminantFlux().fit(filler, samples)
    names = ["lead", "zinc", "total PCB"]
    show("river_contaminants.png", flux, "years", substances=names)
    show("river_contents.png", flux, "series", substances=names)
    show("river_regime.png", flux, "regime", substances=names)


def make_products():
    """Flow, matter and lead, multiplied two times."""
    from watex.cli._examples import make_contaminants, make_river

    filler = wx.GapFiller().fit(make_river())
    samples = wx.read_contaminants(make_contaminants())
    metals = wx.ContaminantFlux().fit(filler, samples)
    days = metals.flux_.series_.set_index("date")
    number = list(metals.substances_).index("lead")
    days = days.iloc[:-1].copy()
    days["content"] = metals._content[number]
    days["lead"] = days["flux"] * days["content"] / 1000
    days = days.loc["2021-01":"2021-04"]
    water, matter, metal = "#2a7de1", "#9b5b11", "#6741d9"
    rows = [
        [
            ("flow", "Flow (m³/s)", water),
            ("concentration", "Suspended matter (mg/L)", matter),
            ("flux", "Flux of matter (t/day)", matter),
        ],
        [
            ("flux", "Flux of matter (t/day)", matter),
            ("content", "Lead in the matter (mg/kg)", metal),
            ("lead", "Flux of lead (kg/day)", metal),
        ],
    ]
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 5.6))
    figure.subplots_adjust(wspace=0.42, hspace=0.42)
    for line, row in zip(axes, rows, strict=True):
        for ax, (name, title, color) in zip(line, row, strict=True):
            ax.fill_between(
                days.index, days[name], color=color, alpha=0.2, lw=0
            )
            ax.plot(days.index, days[name], color=color, lw=1.6)
            ax.set_title(title, loc="left", fontsize=11)
            ax.set_ylim(0, None)
            ax.margins(x=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e9ecef", lw=0.8)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        for ax, sign in zip(line, ("×", "="), strict=False):
            ax.text(
                1.2,
                0.5,
                sign,
                transform=ax.transAxes,
                fontsize=26,
                ha="center",
                va="center",
                color="#495057",
            )
    save(figure, "river_products.png")


def make_report():
    """The page of a report, with four views."""
    from watex.cli._examples import make_contaminants, make_river

    filler = wx.GapFiller().fit(make_river())
    flux = wx.SedimentFlux().fit(filler)
    samples = wx.read_contaminants(make_contaminants())
    quality = wx.SedimentQuality().fit(samples)
    figure, axes = plt.subplots(
        2, 2, figsize=(13, 9), layout="constrained"
    )
    views = [
        (flux, "years", "Load of each year"),
        (flux, "regime", "Mean year"),
        (filler, "methods", "Test of the estimates"),
        (quality, "limits", "Limits of toxicity"),
    ]
    for ax, (result, view, title) in zip(
        axes.flat, views, strict=True
    ):
        result.plot(view, ax=ax, title=title, font_size=9)
    save(figure, "river_report.png")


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
    show("river_budget.png", budget, "years")
    show("river_budget_months.png", budget, "months")
    show("river_ring.png", budget, "ring")
    show("river_stored.png", budget, "total")
    budget = wx.FluxBudget(year_start=9)
    budget.fit(outlet, flux, substance="lead")
    show("river_lead.png", budget, "share")
    show("river_branches.png", budget, "river")


if __name__ == "__main__":
    make_flux()
    make_gap()
    make_methods()
    make_models()
    make_contaminants()
    make_products()
    make_report()
    make_budget()
    check_models()
