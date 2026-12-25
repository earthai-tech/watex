"""Draw the figure of the page about ore bodies."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"
ORE = {"x": (440, 520), "depth": (30, 90)}


def measure(resistivity, chargeability):
    """A body under a weathered cover, in a resistant ground."""
    plan = wx.make_survey(
        "dipole_dipole",
        n_electrodes=48,
        spacing=20,
        dipoles=(1, 2),
        separations=range(1, 9),
    )
    mesh = wx.Mesh2D.from_survey(plan)
    cover, ore = mesh.box(depth=(0, 8)), mesh.box(**ORE)
    rho, m = mesh.fill(1000), mesh.fill(5)
    rho[cover], m[cover] = 150, 8
    rho[ore], m[ore] = resistivity, chargeability
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    return ground.simulate(plan, random_state=0)


def in_ore(ip):
    """Return the middle values in the body."""
    table = ip.section_
    inside = table["x"].between(*ORE["x"])
    inside &= table["depth"].between(*ORE["depth"])
    columns = ["resistivity", "chargeability"]
    return table.loc[inside, columns].median()


if __name__ == "__main__":
    limits = wx.KnownZone(20, **ORE, sharp=True)
    known = {"zones": [limits]}
    spread, massive, barren = (
        measure(700, 60),
        measure(20, 60),
        measure(20, 5),
    )
    models = {
        "Disseminated ore, measurements alone": wx.IP().fit(spread),
        "Massive ore, measurements alone": wx.IP().fit(massive),
        "Massive ore, with its limits from boreholes": wx.IP(
            settings=known
        ).fit(massive),
        "Conductor without ore, with the same limits": wx.IP(
            settings=known
        ).fit(barren),
    }
    for name, model in models.items():
        print(name, in_ore(model).round(1).tolist())
        print(round(model.ip_misfit_, 2), model.fit_log_)
    levels = [5, 8, 12, 17, 23, 30, 38, 47, 57]
    figure = wx.plot_lines(models, "ip", levels=levels, legend="one")
    (left, right), (top, bottom) = ORE["x"], ORE["depth"]
    for ax in figure.axes:
        ax.plot(
            [left, right, right, left, left],
            [-top, -top, -bottom, -bottom, -top],
            "k--",
            lw=1.8,
        )
    file = IMAGES / "user_guide" / "ip_ore.png"
    dress(figure)
    figure.savefig(file, dpi=130, bbox_inches="tight")
    plt.close(figure)
