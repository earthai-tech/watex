"""Draw the figures of the tutorial on the Mara River, in Kenya."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
IMAGES = SOURCE / "images" / "tutorials" / "mara"
BLUE, BROWN, ORANGE = "#15458f", "#9c5a10", "#f59f00"
LOST = ("2014-10-12 11:00", "2014-10-22 11:00")


def save(figure, name):
    IMAGES.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(IMAGES / f"{name}.png", dpi=150)
    plt.close(figure)


def clean(ax, title):
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(color="#dee2e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw_stations(stations):
    """The flow and the matter of both stations, one over the other."""
    figure, axes = plt.subplots(
        2, 1, figsize=(10, 5.6), sharex=True, layout="constrained"
    )
    for (name, river), color in zip(
        stations.items(), (BLUE, BROWN), strict=True
    ):
        rows = river[river["date"].between("2014-10-06", "2014-12-15")]
        rows = rows.set_index("date").resample("1h").mean()
        for ax, column in zip(
            axes, ("flow", "concentration"), strict=True
        ):
            ax.plot(rows[column], color=color, lw=1.4, label=name)
    clean(axes[0], "Flow")
    axes[0].set(ylabel="m³/s", ylim=(0, 100))
    axes[0].legend(frameon=False, ncols=2, loc="upper right")
    clean(axes[1], "Suspended matter")
    axes[1].set(ylabel="mg/L", ylim=0)
    save(figure, "stations")


def draw_gap(bridge):
    """Hide a flood, estimate it, and compare the loads."""
    inside = bridge["date"].between(
        "2014-10-06 13:00", "2014-12-14 20:00"
    )
    names = ["date", "flow", "concentration"]
    known = bridge.loc[inside, names].reset_index(drop=True)
    lost = known.copy()
    hidden = lost["date"].between(*LOST)
    lost.loc[hidden, "concentration"] = None
    filler = wx.GapFiller().fit(lost)
    filled = wx.SedimentFlux().fit(filler)

    figure, (ax, bars) = plt.subplots(
        1,
        2,
        figsize=(11, 4.2),
        width_ratios=(2.6, 1),
        layout="constrained",
    )
    near = known["date"].between("2014-10-08", "2014-10-27")
    ax.plot(
        known["date"][near],
        known["concentration"][near],
        color=BROWN,
        lw=1.5,
        label="Measured",
    )
    guess = filler.data_
    guess = guess[guess["date"].between(*LOST)]
    ax.fill_between(
        guess["date"],
        guess["low"],
        guess["high"],
        color=ORANGE,
        alpha=0.25,
        lw=0,
        label="90% interval",
    )
    ax.plot(
        guess["date"],
        guess["concentration"],
        color=ORANGE,
        lw=2,
        label="Estimated without the sensor",
    )
    clean(ax, "Ten days without the sensor")
    ax.set_yscale("log")
    ax.set_ylabel("Suspended matter (mg/L)")
    ax.legend(frameon=False, ncols=3, loc="lower center")
    ax.set_ylim(bottom=ax.get_ylim()[0] / 2)
    ax.tick_params(axis="x", rotation=25)

    row = filled.by("year").iloc[0]
    loads = [
        wx.SedimentFlux().fit(known).total_,
        wx.SedimentFlux().fit(lost).total_,
        filled.total_,
    ]
    places = bars.bar(
        ["True", "Gap left\nempty", "Gap\nestimated"],
        [load / 1000 for load in loads],
        color=[BROWN, "#adb5bd", ORANGE],
        width=0.65,
    )
    bars.bar_label(
        places, fmt="%.0f", label_type="center", color="white"
    )
    bars.errorbar(
        2,
        filled.total_ / 1000,
        [
            [(filled.total_ - row["low"]) / 1000],
            [(row["high"] - filled.total_) / 1000],
        ],
        color="#212529",
        capsize=5,
    )
    clean(bars, "Load of the ten weeks")
    bars.set_ylabel("thousand t")
    save(figure, "gap")


def main():
    curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
    stations = {
        name: curve.transform(wx.datasets.load_mara(name))
        for name in ("Emarti", "New Mara Bridge")
    }
    save(curve.plot(title="Mara River").figure, "curve")
    draw_stations(stations)
    loads = {
        name: wx.SedimentFlux().fit(river)
        for name, river in stations.items()
    }
    bridge = loads.pop("New Mara Bridge")
    save(
        _figure(bridge.plot("years", title="New Mara Bridge")), "years"
    )
    budget = wx.FluxBudget().fit(bridge, loads, name="New Mara Bridge")
    title = "What enters, and what leaves"
    save(_figure(budget.plot("years", title=title)), "budget")
    draw_gap(stations["New Mara Bridge"])


def _figure(axes):
    """Return the figure of one or of several axes."""
    while not hasattr(axes, "figure"):
        axes = axes[0]
    return axes.figure


if __name__ == "__main__":
    main()
