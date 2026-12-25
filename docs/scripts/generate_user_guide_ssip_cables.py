"""Draw the figure of the page about the effect of the cables."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx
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


def draw_cables():
    """The sections with and without them, and one measurement."""
    survey = simulate_line()
    clean = wx.SSIP().fit(survey)
    raw = wx.SSIP(remove_coupling=False).fit(survey)
    levels = [2, 3, 4, 5, 6, 8, 10, 12, 15]
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(9, 13),
        height_ratios=[1, 1, 1.4],
        layout="constrained",
    )
    raw.plot("phase", axes[0], levels=levels, title="Kept")
    clean.plot("phase", axes[1], levels=levels, title="Removed")
    clean.plot_signal(a=0, m=300, ax=axes[2])
    save(figure, "ssip_cables.png")


if __name__ == "__main__":
    draw_cables()
