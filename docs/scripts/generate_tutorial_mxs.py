"""Draw the figures of the MXS tutorial."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
IMAGES = SOURCE / "images" / "tutorials" / "mxs"
LOGS = {
    "resistivity": "Resistivity",
    "gamma_gamma": "Gamma-gamma",
    "natural_gamma": "Natural gamma",
    "sp": "SP",
    "short_distance_gamma": "Short-distance\ngamma",
}
ROCKS = {
    "coal": "#2b2b2b",
    "carbonaceous mudstone": "#75675d",
    "mudstone": "#a39c92",
    "siltstone": "#d3cdc0",
    "fine-grained sandstone": "#f6e6b4",
    "medium-grained sandstone": "#eec767",
    "coarse-grained sandstone": "#dc9a28",
    "soils and gravel": "#b98a63",
}
SOILS = ["topsoil", "loess", "clay", "gravel"]
CLASSES = {"K1": "#9ec5f4", "K2": "#2a78d6", "K3": "#0d366b"}
GROUPS = {1: "#8f7fd6", 2: "#1baf7a", 3: "#2b2b2b"}
INK = "#52514e"
ORANGE = "#e8710a"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#9ec5f4", "#2a78d6", "#0d366b"]
)


def save(figure, name):
    """Save a figure where the page looks for it."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(IMAGES / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def clean(ax):
    """Remove the frame that carries no information."""
    ax.spines[["top", "right"]].set_visible(False)


def draw_rocks(ax, layers, x=0.0, width=1.0):
    """Draw the rocks of one borehole as a column."""
    rocks = layers["strata"].replace(SOILS, "soils and gravel")
    ax.bar(
        np.full(len(layers), x),
        layers["depth_bottom"] - layers["depth_top"],
        width,
        bottom=layers["depth_top"],
        color=rocks.map(ROCKS),
        linewidth=0,
    )


def find_sections(layers):
    """Give one row to each pumped section of the boreholes."""
    known = layers[layers["k"].notna()]
    sections = known.groupby(["borehole", "k"], as_index=False).agg(
        layers=("k", "size"),
        top=("depth_top", "min"),
        bottom=("depth_bottom", "max"),
    )
    sections["class"] = wx.permeability_classes(sections["k"])
    return sections


def rock_legend(target, **options):
    """Add the names of the rocks."""
    marks = [Patch(color=c, label=r) for r, c in ROCKS.items()]
    target.legend(handles=marks, frameon=False, **options)


def draw_boreholes(layers, sections):
    """Draw the eleven boreholes, with their pumped sections."""
    figure, ax = plt.subplots(figsize=(11, 6.2))
    names = sorted(layers["borehole"].unique())
    for x, name in enumerate(names):
        draw_rocks(ax, layers[layers["borehole"] == name], x, 0.42)
    for row in sections.itertuples():
        ax.bar(
            names.index(row.borehole) + 0.31,
            row.bottom - row.top,
            0.13,
            bottom=row.top,
            color=CLASSES[row[-1]],
            edgecolor="white",
            linewidth=0.8,
        )
    ax.set_xticks(range(len(names)), names)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set(ylim=(735, 0), ylabel="Depth (m)", xlim=(-0.5, 10.6))
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    rocks = [Patch(color=c, label=r) for r, c in ROCKS.items()]
    tests = [
        Patch(color=c, label=f"Pumped, class {name}")
        for name, c in CLASSES.items()
    ]
    figure.legend(
        handles=rocks,
        loc="upper left",
        bbox_to_anchor=(0.9, 0.9),
        title="Rock",
        alignment="left",
        frameon=False,
    )
    figure.legend(
        handles=tests,
        loc="upper left",
        bbox_to_anchor=(0.9, 0.48),
        title="Band at the right",
        alignment="left",
        frameon=False,
    )
    save(figure, "boreholes.png")


def draw_logs(layers, sections, name="H502"):
    """Draw the rocks, the logs and K of one borehole."""
    here = layers[layers["borehole"] == name]
    figure, axes = plt.subplots(
        1,
        7,
        figsize=(11.5, 7.2),
        sharey=True,
        width_ratios=[0.5, 1, 1, 1, 1, 1, 0.8],
        layout="constrained",
    )
    draw_rocks(axes[0], here)
    axes[0].set(xticks=[], ylabel="Depth (m)", ylim=(725, 0))
    axes[0].set_title("Rock", fontsize=10)
    colors = ["#15458f", "#4a3aa7", "#1baf7a", ORANGE, "#b02a29"]
    edges = np.r_[here["depth_top"], here["depth_bottom"].iloc[-1]]
    for ax, column, color in zip(axes[1:6], LOGS, colors, strict=True):
        ax.stairs(
            here[column],
            edges,
            orientation="horizontal",
            baseline=None,
            color=color,
            linewidth=0.9,
        )
        ax.set_title(LOGS[column], fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        clean(ax)
    tests = sections[sections["borehole"] == name]
    for ax in axes[1:6]:
        ax.axhspan(
            tests["top"].min(),
            tests["bottom"].max(),
            color=CLASSES["K2"],
            alpha=0.1,
            lw=0,
        )
    axes[6].barh(
        tests["top"],
        tests["k"],
        tests["bottom"] - tests["top"],
        align="edge",
        color=CLASSES["K2"],
        edgecolor="white",
    )
    for row in tests.itertuples():
        axes[6].text(
            row.k + 0.002,
            (row.top + row.bottom) / 2,
            f"{row.k:.3f}",
            va="center",
            fontsize=9,
        )
    axes[6].set_xlim(0, 0.08)
    axes[6].set_title("K (m/d)", fontsize=10)
    axes[6].text(0.04, 560, "K not\nmeasured", ha="center", color=INK)
    clean(axes[6])
    rock_legend(figure, loc="outside lower center", ncols=4)
    save(figure, "h502_logs.png")


def draw_levels(layers):
    """Compare the level of two logs from borehole to borehole."""
    names = sorted(layers["borehole"].unique())
    figure, axes = plt.subplots(
        2, 1, figsize=(10, 5.4), sharex=True, layout="constrained"
    )
    for ax, column in zip(
        axes, ["sp", "short_distance_gamma"], strict=True
    ):
        values = [
            layers.loc[layers["borehole"] == name, column].dropna()
            for name in names
        ]
        boxes = ax.boxplot(
            values,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            widths=0.55,
            medianprops={"color": "white", "linewidth": 2},
        )
        for name, box in zip(names, boxes["boxes"], strict=True):
            level = layers.loc[layers["borehole"] == name, column]
            low = level.median() < {"sp": -20}.get(column, 1000)
            box.set(facecolor=ORANGE if low else "#2a78d6", lw=0)
        ax.set_ylabel(LOGS[column].replace("\n", " "))
        ax.grid(axis="y", alpha=0.25)
        clean(ax)
    axes[1].set_xticks(range(1, len(names) + 1), names)
    save(figure, "levels.png")


def draw_permeability(sections):
    """Draw K of each pumped section against its depth."""
    figure, ax = plt.subplots(figsize=(10, 5.6))
    limits = [1e-4, 0.01, 0.07, 0.4]
    for name, low, high in zip(
        CLASSES, limits[:-1], limits[1:], strict=True
    ):
        ax.axvspan(low, high, color=CLASSES[name], alpha=0.16, lw=0)
        ax.text(
            np.sqrt(low * high),
            40,
            name,
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=CLASSES[name] if name != "K1" else "#5b93d4",
        )
    for row in sections.itertuples():
        ax.plot(
            [row.k, row.k],
            [row.top, row.bottom],
            color=CLASSES[row[-1]] if row[-1] != "K1" else "#5b93d4",
            lw=6,
            solid_capstyle="butt",
        )
    for name, here in sections.groupby("borehole"):
        last = here.sort_values("top").iloc[0]
        shift = {"H1405": -1, "H604": -1, "H2602": -1, "H805": -1}.get(
            name, 1
        )
        ax.annotate(
            name,
            (last["k"], last["top"]),
            xytext=(6 * shift, 1),
            textcoords="offset points",
            ha="left" if shift > 0 else "right",
            fontsize=9,
        )
    ax.set_xscale("log")
    ax.set(
        xlim=(1e-4, 0.4),
        ylim=(730, 0),
        xlabel="Permeability coefficient K (m/d)",
        ylabel="Depth (m)",
    )
    ax.grid(axis="y", alpha=0.25)
    clean(ax)
    save(figure, "permeability.png")


def prepare(model, logs):
    """Return the numbers that the groups are made from."""
    ready = model.pipeline_["prepare"].transform(logs)
    return np.asarray(ready, dtype=float)


def draw_groups(logs, model):
    """Show the choice of three groups, and the groups."""
    ready = prepare(model, logs)
    counts = np.arange(2, 9)
    spread = []
    for count in counts:
        found = KMeans(count, n_init=10, random_state=0).fit(ready)
        spread.append(found.inertia_)
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.6), width_ratios=[1, 1.35]
    )
    axes[0].plot(counts, spread, "o-", color="#15458f", lw=2)
    axes[0].plot(
        3, spread[1], "o", ms=15, mfc="none", mec=ORANGE, mew=2
    )
    axes[0].set(
        xlabel="Number of groups",
        ylabel="Scatter inside the groups",
        title="A. Number of groups",
    )
    axes[0].grid(alpha=0.25)
    clean(axes[0])
    pca = PCA(2, random_state=0).fit(ready)
    flat = pca.transform(ready)
    for group, color in GROUPS.items():
        here = model.groups_ == group
        axes[1].scatter(
            *flat[here].T,
            s=16,
            color=color,
            alpha=0.55,
            linewidth=0,
            label=f"Group {group}, {here.sum()} layers",
        )
    axes[1].legend(frameon=False, markerscale=1.8)
    share = pca.explained_variance_ratio_
    axes[1].set(
        xlabel=f"First component ({share[0]:.0%})",
        ylabel=f"Second component ({share[1]:.0%})",
        title="B. The 1148 layers, on two axes",
    )
    clean(axes[1])
    figure.tight_layout()
    save(figure, "groups.png")


def draw_meaning(logs, model):
    """Show the rocks and the logs of each group."""
    rocks = logs["strata"].replace(SOILS, "soils and gravel")
    table = pd.crosstab(rocks, model.groups_).loc[list(ROCKS)]
    share = table.div(table.sum(axis=1), axis=0)
    columns = ["depth_top", "thickness", *LOGS]
    middle = logs[columns].median()
    width = logs[columns].quantile(0.75) - logs[columns].quantile(0.25)
    levels = (
        logs[columns].groupby(model.groups_).median() - middle
    ) / width
    figure, axes = plt.subplots(
        1, 2, figsize=(11.5, 4.6), width_ratios=[1, 1.1]
    )
    left = np.zeros(len(share))
    for group, color in GROUPS.items():
        axes[0].barh(
            share.index,
            share[group],
            left=left,
            color=color,
            edgecolor="white",
            label=f"Group {group}",
        )
        left += share[group].to_numpy()
    axes[0].invert_yaxis()
    axes[0].set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    axes[0].set_title("A. Group of the layers of each rock")
    axes[0].spines[:].set_visible(False)
    axes[0].tick_params(length=0)
    axes[0].legend(
        ncols=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
    )
    names = ["Depth", "Thickness", *LOGS.values()]
    places = np.arange(len(names))
    for group, color in GROUPS.items():
        axes[1].plot(
            levels.loc[group].clip(-2, 2.6),
            places,
            "o-",
            color=color,
            lw=1.5,
            ms=8,
        )
    axes[1].axvline(0, color=INK, lw=0.8)
    axes[1].set_yticks(places, names)
    axes[1].invert_yaxis()
    axes[1].set(
        xlabel="Usual value of the group, from the usual value of all",
        title="B. Logs of each group",
    )
    axes[1].set_xticks(
        [-1, 0, 1, 2], ["low", "usual", "high", "very high"]
    )
    axes[1].grid(axis="y", alpha=0.25)
    clean(axes[1])
    figure.tight_layout()
    save(figure, "meaning.png")


def fill_table(ax, table, texts, limit=0.55):
    """Draw a table of shares in blue."""
    ax.imshow(table, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for row, column in np.ndindex(table.shape):
        ax.text(
            column,
            row,
            texts[row][column],
            ha="center",
            va="center",
            color="white" if table[row, column] > limit else "#0b0b0b",
        )
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def draw_mixture(model):
    """Show the similarity, and the labels that come from it."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    shares = model.similarity_.to_numpy()
    counts = model.counts_.to_numpy()
    texts = [
        [f"{s:.0%}\n{n} layers" for s, n in zip(a, b, strict=True)]
        for a, b in zip(shares, counts, strict=True)
    ]
    fill_table(axes[0], shares, texts)
    axes[0].set_xticks(range(3), ["Group 1", "Group 2", "Group 3"])
    axes[0].set_yticks(range(3), model.similarity_.index)
    axes[0].set_title("A. Classes of K measured in each group")
    labels = pd.Series(model.labels_).value_counts()
    order = ["K1", "K2", "K3", "1*", "K12*", "K13*"]
    colors = [*CLASSES.values(), *GROUPS.values()]
    axes[1].barh(order, labels[order], color=colors)
    for place, name in enumerate(order):
        axes[1].text(
            labels[name] + 6, place, labels[name], va="center"
        )
    axes[1].axhline(2.5, color=INK, lw=0.8, ls="--")
    axes[1].text(440, 1, "K measured", color=INK, ha="right")
    axes[1].text(440, 5.05, "group only", color=INK, ha="right")
    axes[1].invert_yaxis()
    axes[1].set(xlim=(0, 450), xlabel="Layers")
    axes[1].set_title("B. Labels that the model learns")
    clean(axes[1])
    figure.tight_layout()
    save(figure, "mixture.png")


def draw_confusion(logs, target):
    """Compare the right and the predicted labels."""
    rows = np.arange(len(logs))
    train, test = train_test_split(
        rows, test_size=0.2, stratify=target, random_state=0
    )
    names = ["K1", "K2", "K3", "1*", "K12*", "K13*"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    models = {
        "A. Support vector machine": SVC(C=32),
        "B. Boosted trees": HistGradientBoostingClassifier(
            random_state=0
        ),
    }
    for ax, (title, machine) in zip(axes, models.items(), strict=True):
        model = wx.GroundwaterClassifier(machine, random_state=0)
        model.fit(logs.iloc[train], target[train])
        found = model.predict(logs.iloc[test])
        table = confusion_matrix(
            target[test], found, labels=names, normalize="true"
        )
        texts = [[f"{v:.0%}" if v else "" for v in r] for r in table]
        fill_table(ax, table, texts)
        score = np.mean(found == target[test])
        ax.set_title(f"{title}: {score:.0%} right")
        ax.set_xticks(range(6), names)
        ax.set_yticks(range(6), names)
        ax.set_xlabel("Predicted label")
    axes[0].set_ylabel("Right label")
    figure.tight_layout()
    save(figure, "confusion.png")


def draw_importance(logs, classes):
    """Show what the model looks at."""
    known = classes.notna()
    model = wx.GroundwaterClassifier(random_state=0)
    model.fit(logs[known], classes[known].astype(str))
    names = model.pipeline_["prepare"].get_feature_names_out()
    parts = pd.Series(
        model.pipeline_[-1].feature_importances_,
        [
            "strata" if "strata" in n else n.split("__")[-1]
            for n in names
        ],
    )
    parts = parts.groupby(level=0).sum().sort_values()
    labels = {"depth_top": "Depth", "thickness": "Thickness"}
    labels |= {"strata": "Rock"} | {
        k: v.replace("\n", " ") for k, v in LOGS.items()
    }
    figure, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([labels[n] for n in parts.index], parts, color="#15458f")
    for place, value in enumerate(parts):
        ax.text(value + 0.004, place, f"{value:.0%}", va="center")
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    save(figure, "importance.png")


def hide_deepest(layers, share=1 / 3):
    """Find the deepest pumped layers of each borehole."""
    known = layers[layers["k"].notna()]
    limit = known.groupby("borehole")["depth_top"].transform(
        lambda depth: depth.quantile(1 - share)
    )
    return known.index[known["depth_top"] >= limit]


def test_model(layers, logs, classes):
    """Predict the deepest layers, then whole boreholes."""
    hidden = hide_deepest(layers)
    seen = classes.copy()
    seen[hidden] = None
    model = wx.MXS(random_state=0).fit(logs, seen)
    deeper = pd.DataFrame(
        {
            "right": model.predict(logs.loc[hidden])
            == classes[hidden],
            "risk": model.predict_risk(logs.loc[hidden]),
        }
    )
    parts = []
    for name in layers["borehole"].unique():
        here = layers["borehole"] == name
        test = here & classes.notna()
        model = wx.MXS(random_state=0).fit(logs[~here], classes[~here])
        parts.append(
            pd.DataFrame(
                {
                    "right": model.predict(logs[test])
                    == classes[test],
                    "risk": model.predict_risk(logs[test]),
                }
            )
        )
    return deeper, pd.concat(parts)


def draw_tests(layers, logs, classes):
    """Show how the score and the risk hold in the two tests."""
    tests = dict(
        zip(
            ["Deeper in a tested borehole", "In a new borehole"],
            test_model(layers, logs, classes),
            strict=True,
        )
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), sharey=True, layout="constrained"
    )
    limits = [0, 0.2, 0.4, 1]
    names = ["below 0.2", "0.2 to 0.4", "above 0.4"]
    for ax, (title, test) in zip(axes, tests.items(), strict=True):
        part = pd.cut(test["risk"], limits, labels=names)
        table = test.groupby(part, observed=False)["right"]
        table = table.agg(["mean", "size"])
        ax.bar(
            names, table["mean"], color=["#1baf7a", "#eda100", ORANGE]
        )
        for place, row in enumerate(table.itertuples()):
            ax.text(
                place,
                row.mean + 0.02,
                f"{row.mean:.0%} of {row.size}",
                ha="center",
                fontsize=11,
            )
        ax.axhline(test["right"].mean(), color=INK, ls="--", lw=1)
        ax.set_title(f"{title}: {test['right'].mean():.0%} right")
        ax.set(xlabel="Risk given by the model", ylim=(0, 1.12))
        clean(ax)
    axes[0].set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    axes[0].set_ylabel("Layers with the right class")
    save(figure, "tests.png")
    return tests


def draw_decision(layers, logs, classes, sections, name="H502"):
    """Draw the prediction in one borehole, and the next sections."""
    model = wx.MXS(random_state=0).fit(logs, classes)
    here = layers["borehole"] == name
    column = layers[here].assign(
        group=model.groups_[here],
        predicted=model.predict(logs[here]),
        risk=model.predict_risk(logs[here]),
    )
    tests = sections[sections["borehole"] == name]
    figure, axes = plt.subplots(
        1,
        5,
        figsize=(11, 7.4),
        sharey=True,
        width_ratios=[0.6, 0.5, 0.6, 1.4, 1.9],
        layout="constrained",
    )
    draw_rocks(axes[0], column)
    axes[1].bar(
        0,
        column["depth_bottom"] - column["depth_top"],
        1,
        bottom=column["depth_top"],
        color=column["group"].map(GROUPS),
        linewidth=0,
    )
    axes[2].bar(
        0,
        tests["bottom"] - tests["top"],
        1,
        bottom=tests["top"],
        color=CLASSES["K2"],
        edgecolor="white",
    )
    axes[2].set_xlim(-0.5, 0.5)
    risky = np.select(
        [column["risk"] < 0.2, column["risk"] < 0.4],
        ["#1baf7a", "#eda100"],
        ORANGE,
    )
    axes[3].barh(
        column["depth_top"],
        column["risk"],
        column["depth_bottom"] - column["depth_top"],
        align="edge",
        color=risky,
        linewidth=0,
    )
    axes[3].axvline(0.2, color=INK, ls="--", lw=1)
    axes[3].set_xlim(0, 0.6)
    axes[3].set_xlabel("Risk")
    clean(axes[3])
    thick = column["strata"].str.contains("sandstone")
    thick &= (column["thickness"] > 8) & column["k"].isna()
    below = column["depth_top"] > tests["bottom"].max() - 1
    for row in column[thick & below].itertuples():
        good = row.risk < 0.2
        axes[4].barh(
            row.depth_top,
            1,
            row.depth_bottom - row.depth_top,
            align="edge",
            color=CLASSES[row.predicted],
            alpha=1 if good else 0.35,
        )
        axes[4].text(
            1.06,
            (row.depth_top + row.depth_bottom) / 2,
            f"{row.depth_top:.0f} to {row.depth_bottom:.0f} m: "
            f"{row.predicted}, risk {row.risk:.2f}",
            va="center",
            fontsize=9.5,
            fontweight="bold" if good else "normal",
        )
    axes[4].set_xlim(0, 4)
    axes[4].spines[:].set_visible(False)
    for ax in (*axes[:3], axes[4]):
        ax.set_xticks([])
    titles = [
        "Rock",
        "Group",
        "K pumped",
        "Risk of the class",
        "Thick sandstones below",
    ]
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, fontsize=10.5)
        ax.tick_params(length=0)
    axes[0].set(ylabel="Depth (m)", ylim=(725, 0))
    rock_legend(figure, loc="outside lower center", ncols=4)
    save(figure, "decision.png")


def main():
    """Draw all the figures."""
    warnings.simplefilter("ignore")
    layers = wx.datasets.load_hongliu()
    logs, k = wx.datasets.load_hongliu(return_X_y=True)
    classes = pd.Series(wx.permeability_classes(k), logs.index)
    sections = find_sections(layers)
    paper = wx.MXS(min_agreement=0, random_state=0).fit(logs, classes)
    draw_boreholes(layers, sections)
    draw_logs(layers, sections)
    draw_levels(layers)
    draw_permeability(sections)
    draw_groups(logs, paper)
    draw_meaning(logs, paper)
    draw_mixture(paper)
    draw_importance(logs, classes)
    draw_confusion(logs, paper.labels_.astype(str))
    draw_tests(layers, logs, classes)
    draw_decision(layers, logs, classes, sections)


if __name__ == "__main__":
    main()
