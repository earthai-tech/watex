"""Draw the figures of the SSIP tutorial.

Usage:
    python generate_tutorial_ssip.py folder [--output folder]
        [--only name ...]

The folder has one folder of .SRS files for each line (L22, L24 and
L26) and the survey tables L22_ground.csv, L24_ground.csv and
L26_ground.csv. The field files are not in the repository. The
inversions take some minutes for each line, so they are kept in the
folder "fitted" beside the data.
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _look import dress
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

import watex as wx
from watex.geophysics.ip._section import invert_polarization
from watex.processing import SpreadSpectrumProcessor

IMAGES = Path(__file__).parents[1] / "source" / "images"
LINES = ("L22", "L24", "L26")
INK, BLUE, RED, GREEN = "#22313f", "#1f6fb2", "#c8553d", "#2f8f6b"
LIMITS = [0, 200, 500, 1000, 1500, 3500]


class Tutorial:
    """The files of the tutorial and what was found from them."""

    def __init__(self, folder, output):
        self.folder, self.output = Path(folder), Path(output)
        self.output.mkdir(parents=True, exist_ok=True)

    def ground(self, line):
        """Return the surveyed elevations of a line."""
        return pd.read_csv(self.folder / f"{line}_ground.csv")

    def survey(self, line):
        """Read the recordings of a line."""
        return wx.read_srs(
            self.folder / line,
            topography=self.folder / f"{line}_ground.csv",
        )

    def fitted(self, line, **options):
        """Return the sections of a line, from the disk if possible."""
        name = "_".join([line, *map(str, options)])
        file = self.folder / "fitted" / f"{name}.pkl"
        if not file.exists():
            file.parent.mkdir(exist_ok=True)
            found = wx.SSIP(**options).fit(self.survey(line))
            file.write_bytes(pickle.dumps(found))
        return pickle.loads(file.read_bytes())

    def save(self, figure, name):
        """Write a figure."""
        file = self.output / f"{name}.png"
        dress(figure)
        figure.savefig(file, dpi=150, bbox_inches="tight")
        plt.close(figure)


def show(work, ax, fit, line, name, limits, colors, log=False):
    """Draw one quantity of a section, with the real ground."""
    section, blocks = fit.section_, fit.blocks_
    ground = work.ground(line)
    x, depth = blocks.x, blocks.depth
    values = section[name].to_numpy()
    if name == "phase":
        values = -values
    values = values.reshape(len(depth) - 1, len(x) - 1)
    top = np.interp(x, ground["x"], ground["elevation"])
    image = ax.pcolormesh(
        np.broadcast_to(x, (len(depth), len(x))),
        top - depth[:, None],
        values,
        cmap=colors,
        norm=LogNorm(*limits) if log else None,
        **({} if log else {"vmin": limits[0], "vmax": limits[1]}),
        rasterized=True,
    )
    ax.plot(ground["x"], ground["elevation"], color=INK, lw=1)
    ax.set(xlim=(0, 2300), ylim=(-800, 230), aspect="equal")
    return image


def distance(table):
    """Return the distance from the current to the middle of MN."""
    return (table[["m", "n"]].mean(axis=1) - table["a"]).abs()


def tidy(ax, title="", x="", y=""):
    """Give the same look to the simple graphs."""
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def draw_ground(work):
    """The three lines seen from the side, and the electrodes."""
    figure, (top, low) = plt.subplots(
        2, 1, figsize=(9, 5.4), height_ratios=[3, 2], sharex=True
    )
    for line, color in zip(LINES, (RED, GREEN, BLUE), strict=True):
        ground = work.ground(line)
        top.plot(ground["x"], ground["elevation"], color=color)
        ends = ground.iloc[-1]
        top.annotate(
            line,
            (ends["x"], ends["elevation"]),
            xytext=(5, 0),
            textcoords="offset points",
            color=color,
            va="center",
        )
    tidy(top, "Surveyed ground", y="Elevation (m)")
    survey = work.survey("L22")
    a = sorted({shot.a for shot in survey.shots})
    m = sorted({x for s in survey.shots for x in (*s.m, *s.n)})
    low.plot(a, np.ones(len(a)), "v", color=RED, ms=5)
    low.plot(m, np.zeros(len(m)), "|", color=BLUE, ms=11, mew=1.6)
    low.set_yticks([0, 1], ["Potential\nelectrodes", "Current\nA"])
    low.set_ylim(-0.6, 1.6)
    tidy(low, "Electrodes of L22", x="Distance along the line (m)")
    figure.tight_layout()
    work.save(figure, "ground")


def draw_polarity(work):
    """The sign of the near voltages of each shot of L24."""
    figure, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for ax, line in zip(axes, ("L22", "L24"), strict=True):
        for shot in work.survey(line).shots:
            m, n = np.abs(shot.m - shot.a), np.abs(shot.n - shot.a)
            order = np.argsort(np.minimum(m, n))
            # Between M and N, the sign says nothing.
            outside = np.abs(m - n) > 39
            pick = [i for i in order if outside[i]][:6]
            ratio = (shot.voltage[pick] * shot.current.conj()).sum(
                axis=(1, 2)
            )
            side = np.where(n > m, 1, -1)[pick]
            good = np.cos(np.angle(ratio)) * side
            color = np.where(good > 0, BLUE, RED)
            ax.scatter(np.full(len(good), shot.a), good, 14, c=color)
        ax.set_ylim(-1.4, 1.4)
        ax.set_yticks([-1, 1], ["opposite", "as expected"])
        tidy(ax, f"{line}: sign of the six nearest voltages")
    axes[1].set_xlabel("Position of the current electrode (m)")
    figure.tight_layout()
    work.save(figure, "polarity")


def draw_repeats(work):
    """The same place measured on two occasions."""
    pairs = {
        "L22": [("540S1", "540S1J"), ("940S1", "940S1J")],
        "L24": [("1020S1", "1020S1J"), ("1260S1", "1260S1J")],
        "L26": [("140S2", "140S3"), ("740S2", "740S2J")],
    }
    figure, ax = plt.subplots(figsize=(6.4, 4.4))
    colors = zip(LINES, (RED, GREEN, BLUE), strict=True)
    for line, color in colors:
        survey = work.survey(line)
        shots = {s.name.split("P")[-1]: s for s in survey.shots}
        label = line
        for names in pairs[line]:
            one, two = (
                SpreadSpectrumProcessor()
                .fit(wx.survey.SpreadSpectrumSurvey([shots[name]]))
                .table_.set_index("m")
                for name in names
            )
            both = one.index.intersection(two.index)
            away = distance(one.reset_index()).to_numpy()
            away = pd.Series(away, one.index)[both]
            change = (two["phase"][both] - one["phase"][both]).abs()
            ax.loglog(
                away,
                change.clip(lower=0.02),
                "o",
                ms=4,
                alpha=0.7,
                color=color,
                label=label,
            )
            label = None
    usual = SpreadSpectrumProcessor().fit(work.survey("L22")).table_
    group = pd.cut(distance(usual), np.geomspace(60, 3000, 9))
    error = usual.groupby(group, observed=True)["phase_error"]
    middle = [i.mid for i in error.median().index]
    ax.plot(middle, error.median(), color=INK, lw=1.5)
    ax.text(
        middle[2],
        error.median().iloc[2] * 1.9,
        "usual error",
        color=INK,
    )
    ax.legend(frameon=False, loc="lower right")
    tidy(
        ax,
        "Two recordings of the same place",
        "Distance between the current and the voltage (m)",
        "Difference of the phases (mrad)",
    )
    work.save(figure, "repeats")


def draw_near_and_far(work):
    """The phase against the frequency, near and far."""
    found = SpreadSpectrumProcessor().fit(work.survey("L22"))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (a, m) in zip(
        axes, ((540, 640), (2260, 400)), strict=True
    ):
        found.plot(a=a, m=m, ax=ax)
        away = abs(m + 20 - a)
        ax.set_title(f"{away} m away", loc="left", fontsize=10)
        for legend in [ax.get_legend(), *figure.legends]:
            if legend is not None:
                legend.remove()
    lines, names = axes[0].get_legend_handles_labels()
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.legend(
        lines, names, loc="lower center", ncols=3, frameon=False
    )
    work.save(figure, "near_and_far")


def draw_cables(work):
    """The size of the coupling and of the ground with distance."""
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharex=True, sharey=True
    )
    titles = ("Current before the voltages", "Current after them")
    for line, color in zip(LINES, (RED, GREEN, BLUE), strict=True):
        table = SpreadSpectrumProcessor().fit(work.survey(line)).table_
        away, size = distance(table), table["coupling"].abs()
        before = table[["m", "n"]].mean(axis=1) > table["a"]
        group = pd.cut(away, np.geomspace(60, 3000, 12))
        for ax, side in zip(axes, (before, ~before), strict=True):
            ax.loglog(
                away[side], size[side], ".", ms=3, alpha=0.3, c=color
            )
            middle = size[side].groupby(group[side], observed=True)
            middle = middle.median()
            place = [i.mid for i in middle.index]
            ax.plot(place, middle, c=color, label=line)
    for ax, title in zip(axes, titles, strict=True):
        ax.axhspan(10, 25, color="#e8c547", alpha=0.35, lw=0)
        ax.set(xlim=(35, 4000), ylim=(0.1, 3000))
        tidy(ax, title, "Distance to the voltage (m)")
    axes[0].text(40, 28, "phase of the ground", fontsize=9, color=INK)
    axes[0].set_ylabel("Coupling at 1 Hz (mrad)")
    axes[1].legend(frameon=False, loc="lower right")
    figure.tight_layout()
    work.save(figure, "cables")


def draw_sections(work):
    """The resistivity and the phase of L22."""
    fit = work.fitted("L22")
    with wx.option_context(section_colors="jet"):
        figure = fit.plot(["section", "phase"])
    work.save(figure, "sections")


def draw_check(work):
    """The misfit and the coverage of L22."""
    with wx.option_context(section_colors="jet"):
        figure = work.fitted("L22").plot(["misfit", "coverage"])
    work.save(figure, "check")


def draw_correction(work):
    """The phase of L22 with the cables, and without them."""
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 7.6), sharex=True, layout="constrained"
    )
    cases = {
        "Coupling left in the phases": {"remove_coupling": False},
        "Coupling removed": {},
    }
    for ax, (title, options) in zip(axes, cases.items(), strict=True):
        fit = work.fitted("L22", **options)
        image = show(work, ax, fit, "L22", "phase", (0, 60), "jet")
        tidy(ax, title, y="Elevation (m)")
    axes[-1].set_xlabel("Distance along the line (m)")
    figure.colorbar(image, ax=axes, label="Minus phase (mrad)")
    work.save(figure, "correction")


# Read from Figure 12 of the paper: x (m), then elevation (m).
ZONES = {
    "M4": [(650, 950, -20, 70), (880, 1280, -340, -120)],
    "M3": [(1330, 1560, -500, 60), (1640, 2060, -800, -60)],
}
# From Figure 13b of the paper: x (m) and elevation of the bottom (m).
BOREHOLES = {
    "ZK222": (1160, -665),
    "ZK221": (1270, -560),
    "ZK2203": (1480, -1020),
}


def draw_paper(work):
    """The phase of L22 with the zones and boreholes of the paper."""
    figure, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    fit = work.fitted("L22")
    image = show(work, ax, fit, "L22", "phase", (0, 60), "jet")
    for name, boxes in ZONES.items():
        for x, end, low, high in boxes:
            ax.add_patch(
                Rectangle(
                    (x, low),
                    end - x,
                    high - low,
                    fill=False,
                    ec="black",
                    ls="--",
                    lw=1.4,
                )
            )
        ax.text(x + 15, low + 20, name, color="black", weight="bold")
    ground = work.ground("L22")
    for name, (x, bottom) in BOREHOLES.items():
        top = np.interp(x, ground["x"], ground["elevation"])
        ax.plot([x, x], [top, max(bottom, -800)], color=INK, lw=1.6)
        ax.annotate(
            name,
            (x, top),
            xytext=(0, 4),
            textcoords="offset points",
            rotation=60,
            fontsize=8,
        )
    tidy(ax, "", "Distance along the line (m)", "Elevation (m)")
    figure.colorbar(
        image, ax=ax, label="Minus phase (mrad)", shrink=0.7
    )
    work.save(figure, "paper")


#: Depths where the paper gives copper in a borehole of L22 (m).
COPPER = {"ZK222": [(171, 413)], "ZK221": [(69, 314), (346, 523)]}


def draw_ore(work):
    """The indicators of ore of L22, beside the boreholes."""
    fit = work.fitted("L22")
    # The usual limit first, then the one set with the boreholes.
    usual = fit.ore_indicators()
    limit = 1.5 * usual.attrs["limits"]["background"]
    table = fit.ore_indicators(polarized=limit)
    print(usual.attrs["limits"], limit)
    with wx.option_context(section_distance="top"):
        figure = fit.plot(
            ["phase", "metal_factor", "ore"], title="L22"
        )
    ground = work.ground("L22")
    near = np.zeros(len(table), dtype=bool)
    for name, parts in COPPER.items():
        x, bottom = BOREHOLES[name]
        top = np.interp(x, ground["x"], ground["elevation"])
        for ax in figure.axes[:3]:
            for color, width in (("white", 4.5), (INK, 1.8)):
                ax.plot([x, x], [top, bottom], color=color, lw=width)
            for start, end in parts:
                ax.plot(
                    [x, x],
                    [top - start, top - end],
                    color="#39d353",
                    lw=5,
                    solid_capstyle="butt",
                )
        for start, end in parts:
            near |= (
                table["x"].between(x - 60, x + 60)
                & table["depth"].between(start, end)
            ).to_numpy()
    # The blocks near the copper, against all the others.
    drawn = table["x"].between(0, 2300) & table["depth"].between(
        50, 550
    )
    print(usual["kind"][near].value_counts(normalize=True).round(2))
    print(table["kind"][near].value_counts(normalize=True).round(2))
    print(table["kind"][drawn].value_counts(normalize=True).round(2))
    for name in ("times", "metal_factor", "resistivity"):
        values, ore = table[name][drawn], near[drawn]
        rank = values.rank().to_numpy()
        count = ore.sum(), (~ore).sum()
        score = rank[ore].sum() - count[0] * (count[0] + 1) / 2
        score /= count[0] * count[1]
        middle = np.median(values[ore]), np.median(values[~ore])
        print(name, np.round(middle, 2), round(score, 2))
    work.save(figure, "ore")


def force_zone(fit, inside, sizes):
    """Return the misfits for each phase imposed in a zone.

    All the other blocks are free to change, always with the same
    smoothing. Only the measurements that see the zone well count.
    """
    survey, cell = fit.spectral_survey_, fit.blocks_.cell
    model = np.log(fit.section_["resistivity"].to_numpy())
    _, change = fit._solver.sensitivity(np.exp(model)[cell], cell)
    error = np.hypot(fit.phase_error, survey.phase_error)
    seen = np.average(-survey.phase, axis=1, weights=error**-2)
    error = error.min(axis=1)
    links = fit.blocks_.links
    # A link to the zone would pull its neighbors to the old values.
    links = links[~(links[:, inside] != 0).any(axis=1)][:, ~inside]
    start = np.log(-fit.section_["phase"].to_numpy())[~inside]
    share = change[:, inside].sum(axis=1) / change.sum(axis=1)
    sees = np.abs(share) > 0.1
    print(sees.sum(), "measurements see the zone")
    out, amount = {}, None
    for size in sizes:
        given = change[:, inside].sum(axis=1) * size
        found = invert_polarization(
            change[:, ~inside],
            seen - given,
            error=error,
            links=links,
            start=start,
            robust=True,
            blocky=False,
            max_iter=8,
            amount=amount,
        )
        left = (found.predicted + given - seen) / error
        amount = found.amount
        out[size] = left[sees]
    return out


def draw_required(work):
    """What the data say about the strongest zone of the paper."""
    fit = work.fitted("L22")
    x, depth = fit.blocks_.centers
    ground = work.ground("L22")
    level = np.interp(x, ground["x"], ground["elevation"]) - depth
    left, right, low, high = ZONES["M3"][1]
    inside = (x > left) & (x < right) & (level > low) & (level < high)
    sizes = [22, 10, 40, 60, 90]
    found = force_zone(fit, inside, sizes)
    usual = {
        size: np.median(np.abs(left)) / 0.6745
        for size, left in sorted(found.items())
    }
    print(pd.Series(usual).round(3).to_string())
    figure, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(list(usual), list(usual.values()), "o-", color=BLUE)
    ax.axvspan(70, 100, color=RED, alpha=0.15, lw=0)
    ax.text(72, ax.get_ylim()[1] * 0.98, "paper", color=RED, va="top")
    now = float(-fit.section_["phase"][inside].median())
    ax.axvline(now, color=GREEN, ls="--")
    ax.text(
        now + 1, ax.get_ylim()[1] * 0.98, "WATex", c=GREEN, va="top"
    )
    tidy(
        ax,
        "Zone from 1640 to 2060 m",
        "Minus phase imposed in the zone (mrad)",
        "Usual misfit (1 = the error)",
    )
    work.save(figure, "required")


def draw_lines(work):
    """The three lines, one above the other."""
    for name, label, limits, colors, log in (
        (
            "resistivity",
            "Resistivity (ohm.m)",
            (30, 10000),
            "jet",
            True,
        ),
        ("phase", "Minus phase (mrad)", (0, 60), "jet", False),
    ):
        figure, axes = plt.subplots(
            3, 1, figsize=(9, 11), sharex=True, layout="constrained"
        )
        for ax, line in zip(axes, LINES, strict=True):
            fit = work.fitted(line)
            image = show(
                work, ax, fit, line, name, limits, colors, log
            )
            tidy(ax, line, y="Elevation (m)")
        axes[-1].set_xlabel("Distance along the line (m)")
        figure.colorbar(image, ax=axes, label=label, shrink=0.6)
        work.save(figure, f"lines_{name}")


FIGURES = {
    name.removeprefix("draw_"): function
    for name, function in list(globals().items())
    if name.startswith("draw_")
}


def main():
    """Draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument(
        "--output", default=IMAGES / "tutorials" / "ssip"
    )
    parser.add_argument("--only", nargs="*", choices=list(FIGURES))
    given = parser.parse_args()
    work = Tutorial(given.folder, given.output)
    for name in given.only or FIGURES:
        FIGURES[name](work)


if __name__ == "__main__":
    main()
