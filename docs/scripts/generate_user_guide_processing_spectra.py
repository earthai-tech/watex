"""Draw the figure of the page about the processing of spectra."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _look import dress

import watex as wx
from watex.survey import SpectralSurvey

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / "user_guide" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def simulate_line():
    """A line with noise, spikes and coupling, and its truth."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=24)
    mesh = wx.Mesh2D.from_survey(plan)
    m = mesh.fill(0.05)
    m[mesh.box(x=(45, 70), depth=(3, 12))] = 0.3
    ground = wx.SpectralGround2D(mesh, 100, m, 0.1, 0.4)
    band = np.geomspace(0.1, 100, 10)
    true = ground.simulate(plan, band, noise=0, phase_noise=0)
    good = ground.simulate(plan, band, random_state=0)
    random = np.random.default_rng(0)
    place = plan.to_frame()
    length = (place["m"] - place["b"]).abs().to_numpy()
    phase = good.phase + np.outer(length, band / 100)
    phase += 30 * (random.random(phase.shape) < 0.01)
    phase[::25] += random.normal(0, 10, phase[::25].shape)
    surveys = {
        f: survey.with_data(phase=phase[:, i])
        for i, (f, survey) in enumerate(
            zip(band, good.surveys, strict=True)
        )
    }
    return SpectralSurvey(surveys), true.phase


def draw_processing():
    """Two spectra, and the error at each frequency."""
    line, true = simulate_line()
    steps = ["spectral_spikes", "spectral_rough", "spectral_coupling"]
    work = wx.DataProcessor(steps).fit(line)
    band = line.frequency
    use = work.table_["use"].to_numpy()
    new = work.work_.spectra["phase"]
    jump = np.abs(np.diff(line.phase[:, :6], axis=1)).max(axis=1)
    spike = int(np.argmax(jump * use))
    noisy = 25
    figure, axes = plt.subplots(
        1, 3, figsize=(13, 4.3), layout="constrained"
    )
    titles = ("A spike and the coupling", "Noise: rejected")
    for i, row in enumerate((spike, noisy)):
        ax = axes[i]
        ax.semilogx(
            band,
            line.phase[row],
            "o-",
            color="#adb5bd",
            label="Before",
        )
        if use[row]:
            ax.semilogx(
                band, new[row], "o-", color="#15458f", label="After"
            )
        ax.semilogx(
            band, true[row], "--", color="#f7931e", label="True"
        )
        ax.set_ylabel("Phase (mrad)")
        ax.set_title(titles[i], loc="left")
    ax = axes[2]
    for phase, color, label in (
        (line.phase, "#adb5bd", "Before"),
        (new, "#15458f", "After"),
    ):
        error = np.median(np.abs(phase - true)[use], axis=0)
        ax.loglog(band, error, "o-", color=color, label=label)
    ax.set_ylabel("Usual error (mrad)")
    ax.set_title("All the measurements in use", loc="left")
    for ax in axes:
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(frameon=False)
    save(figure, "processing_spectra.png")


if __name__ == "__main__":
    draw_processing()
