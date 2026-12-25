"""Draw the figures of the Bagoue tutorial."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from matplotlib.colors import LogNorm
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
IMAGES = SOURCE / "images" / "tutorials" / "bagoue"
DATA = SOURCE / "user_guide" / "tutorials" / "bagoue" / "data"
SOUNDINGS = {
    "SE1": (11, 60),
    "SE2": (9, 120),
    "SE3": (10, 160),
    "SE4": (10, 80),
}
POINTS = {
    "SE1": (11, 60),
    "SE2": (9, 120),
    "SE4": (10, 80),
    "Low of line 9": (9, 140),
    "Low of line 10": (10, 170),
}
SURVEY = ["power", "magnitude", "shape", "type", "geology"]
GEOLOGIES = {
    "GRANITES": ("Granites", "#2a78d6", "o"),
    "GEOSYN. GRANITES": ("Geosynclinal granites", "#1baf7a", "s"),
    "GNEISS-MIGMATITES": ("Gneiss and migmatites", "#eda100", "^"),
    "VOLCANO-SEDIM. SCHISTS": (
        "Volcano-sedimentary schists",
        "#4a3aa7",
        "D",
    ),
}
CLASSES = ["FR0", "FR1", "FR2", "FR3"]
BLUES = ["#cde2fb", "#86b6ef", "#2a78d6", "#0d366b"]


def save(figure, name):
    """Save a figure where the page looks for it."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def place(lines, line, station):
    """Position of one station, from the west corner of the site."""
    here = (lines["line"] == line) & (lines["station"] == station)
    row = lines[here].iloc[0]
    return row["easting"] - 790_000, row["northing"] - 1_092_000


def draw_lines(ax, lines, labels, highest=5000):
    """Draw the stations, colored by their resistivity."""
    points = ax.scatter(
        lines["easting"] - 790_000,
        lines["northing"] - 1_092_000,
        c=lines["resistivity"],
        norm=LogNorm(50, highest),
        cmap="viridis",
        s=26,
        edgecolor="white",
        linewidth=0.4,
        zorder=2,
    )
    for number in labels:
        line = lines[lines["line"] == number]
        steps = line[["easting", "northing"]].diff()
        far = np.hypot(steps["easting"], steps["northing"]) > 60
        line = line[far.cumsum() == 0]
        end = line.iloc[-1]
        before = line.iloc[-2]
        step = np.array(
            [
                end["easting"] - before["easting"],
                end["northing"] - before["northing"],
            ]
        )
        step = 13 * step / np.hypot(*step)
        ax.annotate(
            f"L{number}",
            (end["easting"] - 790_000, end["northing"] - 1_092_000),
            xytext=step,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_aspect("equal")
    ax.set_xlabel("Easting - 790 000 (m)")
    ax.set_ylabel("Northing - 1 092 000 (m)")
    ax.grid(alpha=0.25)
    return points


def draw_map(lines):
    """All the lines, and the west of the site."""
    figure, (left, right) = plt.subplots(
        2,
        1,
        figsize=(10.5, 11.5),
        height_ratios=[1.45, 1],
        layout="constrained",
    )
    draw_lines(left, lines, range(1, 12))
    west = lines[lines["line"] >= 6]
    points = draw_lines(right, west, range(6, 12))
    for name, where in SOUNDINGS.items():
        x, y = place(lines, *where)
        for ax in (left, right):
            ax.plot(x, y, "v", color="#e34948", ms=8, mec="white")
        right.annotate(
            name,
            (x, y),
            xytext=(8, 9),
            textcoords="offset points",
            fontsize=9,
            color="#b02a29",
            fontweight="bold",
            bbox={
                "fc": "white",
                "ec": "none",
                "alpha": 0.75,
                "pad": 1,
            },
        )
    left.set_title("All the profiles")
    right.set_title("The west, where the lines cross")
    figure.colorbar(
        points,
        ax=[left, right],
        label="Apparent resistivity (ohm.m)",
        shrink=0.6,
    )
    save(figure, "map_of_lines.png")


def draw_profiles(lines):
    """Line 9 alone, then the seven lines that were kept."""
    figure, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    wx.ResistivityProfiling().fit(lines[lines["line"] == 9]).plot(ax)
    ax.set_title("Line 9")
    save(figure, "line_9.png")

    figure, axes = plt.subplots(
        4, 2, figsize=(12, 11), sharey=True, layout="constrained"
    )
    for ax, number in zip(axes.flat, range(5, 12), strict=False):
        line = lines[lines["line"] == number]
        erp = wx.ResistivityProfiling().fit(line)
        zone = erp.zone_["station"]
        ax.axvspan(zone.min(), zone.max(), color="#cde2fb")
        ax.plot(
            line["station"],
            line["resistivity"],
            "o-",
            color="#0b0b0b",
            lw=1.5,
            ms=4,
        )
        ax.axvline(erp.station_, color="#eb6834", lw=1.5)
        for name, (where, station) in SOUNDINGS.items():
            if where == number:
                ax.plot(station, 45, "^", color="#e34948", ms=9)
                ax.text(
                    station + 4, 41, name, color="#b02a29", va="center"
                )
        ax.set_yscale("log")
        ax.set_ylim(35, 700)
        ax.set_yticks([50, 100, 200, 500], ["50", "100", "200", "500"])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
        ax.set_title(
            f"Line {number}: {erp.power_:.0f} m wide, "
            f"{erp.shape_}, {erp.type_}",
            loc="left",
        )
        ax.set_xlabel("Station (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Resistivity (ohm.m)")
    axes[-1, -1].set_axis_off()
    save(figure, "profiles.png")


def fit_soundings():
    """Fit four layers under each sounding."""
    return {
        name: wx.VerticalSounding(n_layers=4, error=0.1).fit(
            DATA / "gbalo_soundings.csv", sounding=name
        )
        for name in SOUNDINGS
    }


def draw_soundings(models):
    """The four curves, with the style of WATex."""
    figure, axes = plt.subplots(
        2, 2, figsize=(12, 9), layout="constrained"
    )
    pairs = zip(axes.flat, models.items(), strict=True)
    for ax, (name, model) in pairs:
        model.plot(ax)
        ax.set_title(name, loc="right", fontweight="bold")
        ax.set_title("")
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
        ax.set_title(
            f"Misfit {model.misfit_:.0f} percent, "
            f"ohmic area {model.ohmic_area_:.0f} ohm.m2",
            loc="left",
        )
    labels = [
        "Model" if text.startswith("Model") else text
        for text in labels
    ]
    figure.legend(handles, labels, ncols=5, loc="outside lower center")
    save(figure, "soundings.png")


def draw_layers(models):
    """Columns of layers, with the interval of the deepest limit."""
    figure, ax = plt.subplots(figsize=(9.5, 6), layout="constrained")
    norm, colors = LogNorm(15, 3000), plt.get_cmap("viridis")
    for k, model in enumerate(models.values()):
        tops = [0, *model.depth_]
        for i, rho in enumerate(model.resistivity_):
            bottom = tops[i + 1] if i < 3 else 80
            color = colors(norm(rho))
            ax.bar(
                k,
                bottom - tops[i],
                bottom=tops[i],
                width=0.5,
                color=color,
                edgecolor="white",
                linewidth=1.5,
            )
            if bottom - tops[i] > 4:
                dark = sum(color[:3]) < 1.5
                ax.text(
                    k,
                    (bottom + tops[i]) / 2,
                    f"{rho:.0f} ohm.m",
                    ha="center",
                    va="center",
                    color="white" if dark else "black",
                )
        third = model.layers_.iloc[2]
        low = tops[2] + third["thickness_low"]
        high = tops[2] + third["thickness_high"]
        ax.plot([k + 0.34] * 2, [low, high], color="#e34948", lw=2.5)
        ax.plot(k + 0.34, tops[3], "o", color="#e34948", ms=7)
        ax.text(k + 0.38, tops[3], f"{tops[3]:.0f} m", va="center")
    ax.set_xticks(range(4), list(models))
    ax.set_xlim(-0.5, 3.75)
    ax.set_ylim(80, 0)
    ax.set_ylabel("Depth (m)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    save(figure, "layers.png")


def draw_boreholes(known, classes):
    """Flow against width, and the classes in each geology."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.2), layout="constrained"
    )
    left.scatter(
        known["power"],
        known["flow"],
        s=22,
        color="#2a78d6",
        alpha=0.45,
        linewidth=0,
    )
    left.axhline(1, color="#eb6834", ls="--")
    left.text(490, 1.15, "need of a village", ha="right", va="bottom")
    left.set_xlabel("Width of the anomaly, power (m)")
    left.set_ylabel("Flow (m3/h)")
    left.set_title("The 431 boreholes")
    left.grid(alpha=0.3)
    share = pd.crosstab(known["geology"], classes, normalize="index")
    share = 100 * share.loc[list(GEOLOGIES)[::-1]]
    start = np.zeros(len(share))
    for name, color in zip(CLASSES, BLUES, strict=True):
        right.barh(
            range(len(share)),
            share[name],
            left=start,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            label=name,
        )
        for k, value in enumerate(share[name]):
            right.text(
                start[k] + value / 2,
                k,
                f"{value:.0f}",
                ha="center",
                va="center",
                color="white" if name in ("FR2", "FR3") else "black",
            )
        start += share[name].to_numpy()
    counts = known["geology"].value_counts()
    right.set_yticks(
        range(len(share)),
        [f"{GEOLOGIES[g][0]}\n({counts[g]})" for g in share.index],
    )
    right.set_xlabel("Boreholes (percent)")
    right.set_title("Classes of flow in each geology", pad=30)
    right.legend(
        ncols=4,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
    )
    right.set_xlim(0, 100)
    save(figure, "boreholes.png")


def draw_confusion(known, classes):
    """What is lost without the columns that know the answer."""
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.9), layout="constrained"
    )
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    choices = {
        "Eight columns": [*SURVEY, "sfi", "ohmic_area", "lwi"],
        "The five columns of the survey": SURVEY,
    }
    for ax, (title, columns) in zip(
        axes, choices.items(), strict=True
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = cross_val_predict(
                wx.GroundwaterClassifier("svm"),
                known[columns],
                classes,
                cv=folds,
            )
        table = pd.crosstab(classes, found).reindex(
            index=CLASSES, columns=CLASSES, fill_value=0
        )
        table = 100 * table.div(table.sum(axis=1), axis=0)
        ax.imshow(table, cmap="Blues", vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                value = table.iloc[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    color="white" if value > 55 else "black",
                )
        right = np.mean(found == classes)
        ax.set_title(f"{title}: {right:.0%} right")
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
    save(figure, "confusion.png")


def rank_points(known, lines):
    """Predict the points in each geology."""
    study = wx.GroundwaterExploration(
        features=SURVEY, minimum_flow=1.0, random_state=0
    ).fit(known)
    figure, ax = plt.subplots(figsize=(6.5, 6), layout="constrained")
    study.plot(ax=ax)
    save(figure, "quality.png")
    sites = wx.collect_features(
        {
            name: [
                wx.ResistivityProfiling(station=station).fit(
                    lines[lines["line"] == number]
                )
            ]
            for name, (number, station) in POINTS.items()
        }
    )
    return {
        name: study.predict(sites.assign(geology=name))
        for name in GEOLOGIES
    }


def draw_ranking(tables):
    """Expected flows, with the interval in granite."""
    first = tables["GRANITES"]
    order = list(first.index)[::-1]
    figure, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    low, high = first.loc[order, "low"], first.loc[order, "high"]
    ax.barh(
        range(5), high - low, left=low, height=0.34, color="#cde2fb"
    )
    for k, (name, (label, color, mark)) in enumerate(
        GEOLOGIES.items()
    ):
        ax.plot(
            tables[name].loc[order, "flow"],
            np.arange(5) + 0.21 - 0.14 * k,
            mark,
            color=color,
            ms=8,
            mec="white",
            label=label,
        )
    ax.axvline(1, color="#eb6834", ls="--")
    ax.set_yticks(
        range(5),
        [f"{n}\n{first.loc[n, 'chance']:.0%} chance" for n in order],
    )
    ax.set_xlim(0, None)
    ax.set_xlabel("Flow (m3/h)")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save(figure, "ranking.png")


def draw_decision(lines):
    """The two proposed points among the stations of the west."""
    figure, ax = plt.subplots(figsize=(11, 7.6), layout="constrained")
    west = lines[lines["line"] >= 6]
    points = draw_lines(ax, west, range(6, 12), highest=500)
    ax.set_xlim(110, 450)
    ax.set_ylim(990, 1165)
    figure.colorbar(
        points,
        ax=ax,
        label="Apparent resistivity (ohm.m)",
        location="bottom",
        shrink=0.7,
    )
    texts = {
        "SE1": (30, -10),
        "SE2": (24, -22),
        "SE3": (24, -24),
        "SE4": (28, -14),
    }
    for name, where in SOUNDINGS.items():
        x, y = place(lines, *where)
        ax.plot(x, y, "o", mfc="none", mec="#0b0b0b", ms=13, mew=1.6)
        ax.annotate(
            name,
            (x, y),
            xytext=texts[name],
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "color": "#52514e"},
            bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1},
        )
    stars = {
        "1. Drill first\nline 9, station 140": ((9, 140), (-70, 52)),
        "2. Measure again\nline 10, station 170": (
            (10, 170),
            (-62, 62),
        ),
    }
    for text, (where, shift) in stars.items():
        x, y = place(lines, *where)
        ax.plot(x, y, "*", color="#e34948", ms=22, mec="white")
        ax.annotate(
            text,
            (x, y),
            xytext=shift,
            textcoords="offset points",
            fontweight="bold",
            ha="center",
            arrowprops={"arrowstyle": "-", "color": "#b02a29"},
            bbox={"fc": "white", "ec": "#e34948", "pad": 3},
        )
    save(figure, "decision.png")


def main():
    """Draw all the figures."""
    lines = pd.read_csv(DATA / "gbalo_profiles.csv")
    known = wx.datasets.load_bagoue()
    classes = wx.flow_classes(known["flow"])
    draw_map(lines)
    draw_profiles(lines)
    models = fit_soundings()
    draw_soundings(models)
    draw_layers(models)
    draw_boreholes(known, classes)
    draw_confusion(known, classes)
    draw_ranking(rank_points(known, lines))
    draw_decision(lines)


if __name__ == "__main__":
    main()
