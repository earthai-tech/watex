"""Draw the figures of the page about spread-spectrum data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress
from matplotlib.patches import Rectangle

import watex as wx
from watex.processing import pseudorandom_signal
from watex.survey import Shot, SpreadSpectrumSurvey

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_line():
    """A polarized zone, measured with long cables."""
    random = np.random.default_rng(0)
    plan = wx.make_survey("pole_dipole", n_electrodes=32, spacing=20)
    mesh = wx.Mesh2D.from_survey(plan)
    m = mesh.fill(0.03)
    m[mesh.box(x=(260, 340), depth=(20, 70))] = 0.25
    ground = wx.SpectralGround2D(mesh, 200, m, 1.0, 0.2)
    frequency = 0.0625 * np.arange(1, 17)
    line = ground.simulate(plan, frequency, noise=0, phase_noise=0)
    place = plan.to_frame()
    distance = place[["m", "n"]].mean(axis=1) - place["a"]
    cables = -4e-7 * distance.to_numpy()[:, None] ** 2 * frequency
    size = np.abs(line.resistance)
    true = size * np.exp(0.001j * line.phase) + 1j * size * cables
    shots = []
    for a, rows in place.groupby("a").indices.items():
        current = np.full((10, 16), 2 + 0j)
        voltage = true[rows][:, None] * current
        noise = random.normal(0, 0.002, (2, *voltage.shape))
        shots.append(
            Shot(
                name=f"at {a:g} m",
                a=a,
                b=np.inf,
                m=place["m"].to_numpy()[rows],
                n=place["n"].to_numpy()[rows],
                frequency=frequency,
                current=current,
                voltage=voltage * (1 + noise[0] + 1j * noise[1]),
            )
        )
    return SpreadSpectrumSurvey(shots)


def draw_signal():
    """The current against time, and its energy."""
    order = pseudorandom_signal(5)
    square = np.where(np.arange(31) < 16, 1.0, -1.0)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4), layout="constrained"
    )
    left.step(
        np.arange(62) / 31 * 16,
        np.tile(order, 2),
        where="post",
        color="#15458f",
    )
    left.set(xlabel="Time (s)", ylabel="Current, part of its maximum")
    hertz = 0.0625 * np.arange(1, 16)
    for signal, move, color, name in (
        (order, -0.012, "#15458f", "Pseudorandom"),
        (square, 0.012, "#f7931e", "Square"),
    ):
        energy = np.abs(np.fft.rfft(signal))[1:] / 31
        right.bar(
            hertz + move, energy, width=0.022, color=color, label=name
        )
    right.set(xlabel="Frequency (Hz)", ylabel="Energy")
    right.legend()
    save(figure, "ssip_signal.png")


def draw_sections(ssip):
    """The three sections, with the true zone."""
    figure, axes = plt.subplots(
        3, 1, figsize=(9, 10), layout="constrained"
    )
    ssip.plot(["section", "phase", "normalized"], axes)
    for ax in axes:
        ax.add_patch(
            Rectangle(
                (260, -70), 80, 50, fill=False, linestyle="--", lw=2
            )
        )
    save(figure, "ssip_sections.png")


def draw_near_and_far(ssip):
    """One short measurement and one long one."""
    figure, axes = plt.subplots(
        1, 2, figsize=(12, 4.6), layout="constrained"
    )
    for ax, m in zip(axes, (60, 300), strict=True):
        ssip.plot_signal(a=0, m=m, ax=ax)
    save(figure, "ssip_near_and_far.png")


if __name__ == "__main__":
    draw_signal()
    ssip = wx.SSIP().fit(simulate_line())
    draw_sections(ssip)
    draw_near_and_far(ssip)
