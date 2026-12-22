"""Draw the figures of the page about spectral polarization."""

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
    """Two zones that differ only by their relaxation time."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    left = mesh.box(x=(25, 45), depth=(3, 12))
    right = mesh.box(x=(70, 90), depth=(3, 12))
    m = mesh.fill(0.02)
    m[left | right] = 0.25
    time = mesh.fill(0.1)
    time[left], time[right] = 1, 0.03
    ground = wx.SpectralGround2D(mesh, 100, m, time)
    frequencies = [0.05, 0.15, 0.5, 1.5, 5, 15, 50, 100]
    return ground.simulate(plan, frequencies, random_state=0)


def make_figures():
    """The sections, then the spectrum of a block in each zone."""
    sip = wx.SIP().fit(simulate_line())
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 6.5), layout="constrained"
    )
    sip.plot(["phase", "relaxation_time"], axes)
    save(figure, "user_guide/sip_relaxation_time.png")

    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4), sharey=True, layout="constrained"
    )
    for ax, x in zip(axes, (35, 80), strict=True):
        sip.plot_spectrum(x=x, depth=7, ax=ax)
    save(figure, "user_guide/sip_two_spectra.png")


if __name__ == "__main__":
    make_figures()
