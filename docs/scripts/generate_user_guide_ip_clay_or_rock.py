"""Draw the figure of the page about clay and chargeable rock."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def draw_section():
    """Clay on the left and a chargeable rock on the right."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    clay = mesh.box(x=(30, 55), depth=(3, 14))
    rock = mesh.box(x=(90, 125), depth=(5, 40))
    rho, m = mesh.fill(150), mesh.fill(4)
    rho[clay], m[clay] = 20, 25
    rho[rock], m[rock] = 1000, 40
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    ip = wx.IP().fit(ground.simulate(plan, random_state=0))
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 9), layout="constrained"
    )
    ip.plot(["section", "ip", "normalized"], axes)
    save(figure, "ip_clay_or_rock.png")


if __name__ == "__main__":
    draw_section()
