"""Draw the figure of the page about polarization data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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


def simulate_line():
    """A line with more noise where the voltage is weak."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    clay = mesh.box(x=(35, 60), depth=(3, 14))
    rho, m = mesh.fill(200), mesh.fill(5)
    rho[clay], m[clay] = 30, 60
    ground = wx.Ground2D(mesh, rho, chargeability=m)
    line = ground.simulate(plan, chargeability_noise=0, random_state=0)
    field = line.to_frame()[["a", "b", "m", "n", "resistance"]]
    random = np.random.default_rng(1).normal(size=len(field))
    noise = random * (0.5 + 0.25 / field["resistance"].abs())
    return field.assign(
        chargeability=line.data["chargeability"] + noise
    )


def draw_noise():
    """The misfit, and the section with two errors."""
    field = simulate_line()
    ip = wx.IP().fit(field)
    levels = [5, 10, 15, 20, 30, 40, 50, 60]
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 9.5), layout="constrained"
    )
    ip.plot("ip_misfit", axes[0], title="Misfit")
    ip.plot("ip", axes[1], levels=levels, title="Default")
    wx.IP(ip_error=10).fit(field).plot(
        "ip", axes[2], levels=levels, title="ip_error=10"
    )
    save(figure, "ip_noise.png")


if __name__ == "__main__":
    draw_noise()
