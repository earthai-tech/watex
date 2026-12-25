"""Draw the figures of the page about spectral polarization."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx
from watex.forward import cole_cole

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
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


def make_figures(sip):
    """The sections, then the spectrum of a block in each zone."""
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 6.5), layout="constrained"
    )
    sip.plot(["phase", "relaxation_time"], axes)
    save(figure, "sip_relaxation_time.png")

    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4), sharey=True, layout="constrained"
    )
    for ax, x in zip(axes, (35, 80), strict=True):
        sip.plot_spectrum(x=x, depth=7, ax=ax)
    save(figure, "sip_two_spectra.png")


def draw_frequencies(sip):
    """The same section at three frequencies."""
    levels = [5, 10, 15, 20, 30, 40, 50, 60]
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 10), layout="constrained"
    )
    for ax, frequency in zip(axes, (0.05, 5, 100), strict=True):
        sip.plot("phase", ax, frequency=frequency, levels=levels)
        ax.set_title(f"{frequency:g} Hz", loc="right")
    save(figure, "sip_three_frequencies.png")


def draw_truth(sip):
    """The phase of two blocks against the true ground."""
    f = np.geomspace(0.03, 200, 200)
    figure, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for x, m, time, color, name in (
        (35, 0.25, 1, "#d55e00", "slow zone"),
        (80, 0.25, 0.03, "#0072b2", "fast zone"),
        (57, 0.02, 0.1, "#777777", "between them"),
    ):
        true = cole_cole(f, 100, m, time, 0.5)
        ax.plot(f, -1000 * np.angle(true).ravel(), color=color)
        seen = sip.spectrum(x=x, depth=7)
        ax.plot(
            seen["frequency"],
            -seen["phase"],
            "o",
            color=color,
            label=name,
        )
    ax.set(
        xscale="log",
        xlabel="Frequency (Hz)",
        ylabel="Minus the phase (mrad)",
    )
    ax.grid(color="0.9")
    ax.legend()
    save(figure, "sip_against_truth.png")


if __name__ == "__main__":
    sip = wx.SIP().fit(simulate_line())
    make_figures(sip)
    draw_frequencies(sip)
    draw_truth(sip)
    save(sip.plot("all"), "sip_all_views.png")
