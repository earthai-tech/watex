"""Draw the simulated figures of the pages about 3D sites."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress
from matplotlib.patches import Rectangle

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
LEVELS = [10, 16, 25, 40, 60, 100, 160, 250, 400, 600, 1000]


def save(figure, name):
    dress(figure)
    file = IMAGES / "user_guide" / name
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_maps(cases, depth, body, name, levels=LEVELS):
    """One map of each volume at one depth, with the true body."""
    figure = plt.figure(figsize=(12, 3.9), layout="constrained")
    axes = figure.subplots(1, len(cases))
    for ax, (title, model) in zip(axes, cases.items(), strict=True):
        points = model.survey_.points
        model.block_.plot_depths(
            [depth], levels=levels, electrodes=points, axes=[ax]
        )
        (x0, x1), (y0, y1) = body.easting, body.northing
        corner, sides = (x0, y0), (x1 - x0, y1 - y0)
        ax.add_patch(
            Rectangle(corner, *sides, fill=False, ec="k", lw=2)
        )
        ax.set_title(title)
        under = model.block_.at(
            sum(body.easting) / 2, sum(body.northing) / 2
        )
        print(name, title, f"{model.misfit_:.1f} %", len(model.data_))
        print(under[["depth", "resistivity"]].round(1).T.to_string())
    save(figure, name)


def draw_grid():
    """A body between two lines, with and without cross readings."""
    clay = wx.KnownVolume(
        20, easting=(15, 35), northing=(11, 19), depth=(2, 7)
    )
    ground = wx.Ground3D(300, zones=[clay])
    size = dict(rows=4, columns=12, spacing=5, row_spacing=10)
    plans = {
        "Lines alone": dict(offsets=(0,), both=False),
        "Lines and between them": dict(offsets=(0, 1)),
    }
    cases = {}
    for title, options in plans.items():
        plan = wx.make_site_survey(**size, **options)
        site = ground.simulate(plan, random_state=0)
        cases[title] = wx.ERT3D().fit(site)
    draw_maps(cases, 4, clay, "volume_grid.png")


def draw_lake():
    """Clay under a lake, with the water and without it."""
    clay = wx.KnownVolume(
        20, easting=(10, 30), northing=(5, 20), depth=(3, 9)
    )
    ground = wx.Ground3D(150, zones=[clay])
    plan = wx.make_site_survey(rows=6, columns=10, spacing=5)
    lake = plan.with_water(25, depth=3)
    site = ground.simulate(lake, noise=0.01, random_state=0)
    cases = {"With the water": wx.ERT3D(error=0.01).fit(site)}
    site.known = {}
    cases["Taken as dry ground"] = wx.ERT3D(error=0.01).fit(site)
    draw_maps(cases, 5, clay, "volume_lake.png")


def draw_known():
    """Rock under soil, without and with its top from boreholes."""
    top = [(0, 0, 4), (50, 0, 8), (0, 25, 4), (50, 25, 8)]
    rock = wx.KnownVolume(1000, depth=(top, None))
    ground = wx.Ground3D(60, zones=[rock])
    plan = wx.make_site_survey(rows=6, columns=11, spacing=5)
    site = ground.simulate(plan, noise=0.01, random_state=0)
    cases = {"Without the boreholes": wx.VolumeSettings()}
    cases["With the top of the rock"] = wx.VolumeSettings(
        borders=[top]
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(9, 4.5), sharey=True, layout="constrained"
    )
    places = {"In the west": (10, 4.8), "In the east": (40, 7.2)}
    for ax, (title, (_, limit)) in zip(
        axes, places.items(), strict=True
    ):
        true = [60, 60, 1000, 1000], [0, limit, limit, 10]
        ax.plot(*true, "k--", label="True ground")
        ax.set_title(title)
    for color, (name, settings) in zip(
        ("tab:orange", "tab:blue"), cases.items(), strict=True
    ):
        model = wx.ERT3D(error=0.01, settings=settings).fit(site)
        print("volume_known.png", name, f"{model.misfit_:.1f} %")
        for ax, (east, _) in zip(axes, places.values(), strict=True):
            under = model.block_.at(east, 12.5)
            line = under["resistivity"], under["depth"]
            ax.plot(*line, color=color, lw=2, label=name)
            deep = under["resistivity"].iloc[-1]
            print(east, f"deepest {deep:.0f} ohm.m")
    for ax in axes:
        ax.set(xscale="log", xlabel="Resistivity (ohm.m)")
        ax.set_ylim(9.5, 0)
    axes[0].set_ylabel("Depth (m)")
    axes[0].legend()
    save(figure, "volume_known.png")


if __name__ == "__main__":
    draw_grid()
    draw_lake()
    draw_known()
