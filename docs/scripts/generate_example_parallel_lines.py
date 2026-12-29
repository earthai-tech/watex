"""Draw the figures of the example "Ore zone across parallel lines"."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx

SOURCE = Path(__file__).parents[1] / "source"
IMAGES = SOURCE / "images" / "examples"
PAGES = SOURCE / "_static" / "view3d"
HOME = SOURCE / "_static" / "home"
LEVELS = {
    "resistivity": [40, 60, 90, 130, 190, 280, 420, 620, 900],
    "chargeability": [4, 6, 9, 13, 18, 24, 31, 39, 48],
}


def measure(start, end, seed=0):
    """Simulate a line over the clay and the ore, and fit it."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=10)
    mesh = wx.Mesh2D.from_survey(plan)
    cells = mesh.centers
    part = cells["x"].clip(0, 310) / 310
    x = start[0] + part * (end[0] - start[0])
    y = start[1] + part * (end[1] - start[1])
    side, depth = x - (120 + 0.3 * y), cells["depth"]
    clay = side.between(-65, -20) & (depth < 25)
    ore = side.between(0, 35) & y.between(50, 250)
    ore &= depth.between(8, 45)
    rho = np.select([clay, ore, depth < 6], [40, 700, 250], 900)
    m = np.select([clay, ore], [5, 45], 3)
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    line = ground.simulate(plan, noise=0.02, random_state=seed)
    return wx.IP(style="blocky").fit(line)


def find_zones(lines):
    """The ends of the polarized zone of each line, 10 to 35 m deep."""
    zones = {}
    for name, (ip, _) in lines.items():
        section = ip.section_
        deep = section[section["depth"].between(10, 35)]
        zone = deep.loc[deep["chargeability"] > 15, "x"]
        if len(zone):
            zones[name] = zone.min(), zone.max()
    return zones


def draw_plan(lines, zones):
    """The zone of each line, on the map."""
    figure, ax = plt.subplots(figsize=(8.5, 6), layout="constrained")
    for name, (_, path) in lines.items():
        (x0, y0), (x1, y1) = path
        ax.plot([x0, x1], [y0, y1], color="#9aa8b1", linewidth=1.2)
        up = name == "C1"
        ax.annotate(
            name,
            (x1, y1),
            xytext=(0, 6) if up else (6, 0),
            textcoords="offset points",
            ha="center" if up else "left",
            va="bottom" if up else "center",
        )
        if name in zones:
            a, b = zones[name]
            xs, ys = ([x0] * 2, [a, b]) if up else ([a, b], [y0] * 2)
            ys = [y + y0 for y in ys] if up else ys
            ax.plot(xs, ys, color="#b0225a", linewidth=6)
    y = np.array([50, 250])
    for side in (0, 35):
        ax.plot(
            120 + 0.3 * y + side, y, "--", color="#15458f", linewidth=1
        )
    ax.plot([], [], color="#b0225a", linewidth=6, label="Over 15 mV/V")
    ax.plot(
        [], [], "--", color="#15458f", label="Sides of the true ore"
    )
    ax.set(
        xlabel="Easting (m)", ylabel="Northing (m)", ylim=(-25, 335)
    )
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left")
    dress(figure)
    figure.savefig(IMAGES / "parallel_plan.png", dpi=150)
    plt.close(figure)


def main():
    """Draw the sections, the plan and the pages that turn."""
    places = {
        f"L{i + 1}": [(0, y), (310, y)]
        for i, y in enumerate(range(0, 301, 60))
    }
    places["C1"] = [(185, -5), (185, 305)]
    lines = {
        name: (measure(*path, seed=i), path)
        for i, (name, path) in enumerate(places.items())
    }
    for name, levels in LEVELS.items():
        view = wx.View3D(lines, name=name, levels=levels)
        figure = view.plot(
            lines=list(lines)[:-1], spacing="auto"
        ).figure
        dress(figure)
        figure.savefig(IMAGES / f"parallel_{name}.png", dpi=130)
        plt.close(figure)
        view.save(
            PAGES / f"parallel_{name}.html",
            title=f"Seven lines, {name}",
        )
        if name == "resistivity":
            figure = view.plot(distances=False).figure
            dress(figure)
            figure.savefig(HOME / "view3d.webp", dpi=130)
            plt.close(figure)
    draw_plan(lines, find_zones(lines))


if __name__ == "__main__":
    main()
