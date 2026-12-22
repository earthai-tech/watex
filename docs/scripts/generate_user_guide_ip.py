"""Draw the figure of the page about induced polarization."""

from pathlib import Path

import matplotlib.pyplot as plt

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_line():
    """Clay on the left and salt water on the right."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    clay = mesh.box(x=(35, 60), depth=(3, 14))
    salt = mesh.box(x=(95, 120), depth=(3, 14))
    rho = mesh.fill(200)
    rho[clay | salt] = 30
    m = mesh.fill(5)
    m[clay] = 60
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    return ground.simulate(plan, random_state=0)


def make_section():
    """Resistivity, chargeability and normalized chargeability."""
    ip = wx.IP().fit(simulate_line())
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 9), layout="constrained"
    )
    ip.plot(["section", "ip", "normalized"], axes)
    save(figure, "user_guide/ip_clay_salt_water.png")


if __name__ == "__main__":
    make_section()
