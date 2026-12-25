"""Draw the figure of the page about pipelines."""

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


def remove_spikes(profile):
    """Replace a value that is twice the mean of its neighbours."""
    rho = profile["resistivity"]
    near = (rho.shift(1) + rho.shift(-1)) / 2
    profile["resistivity"] = rho.where(~(rho > 2 * near), near)
    return profile


def cut_peaks(profile):
    """Cut the values above 150 ohm.m."""
    profile["resistivity"] = profile["resistivity"].clip(upper=150)
    return profile


def draw_steps():
    """What was measured, and what the method receives."""
    field = wx.datasets.load_gbalo(line=3)
    field.loc[5, "resistivity"] = 400
    pipeline = wx.SurveyPipeline([remove_spikes, cut_peaks, "erp"])
    pipeline.fit(field)
    figure, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.plot(
        field["station"],
        field["resistivity"],
        "o--",
        color="0.6",
        label="Measured",
    )
    seen = cut_peaks(remove_spikes(field.copy()))
    ax.plot(
        seen["station"],
        seen["resistivity"],
        "o-",
        color="#15458f",
        label="After the two steps",
    )
    ax.axvline(pipeline.station_, color="#f7931e")
    ax.set(xlabel="Station (m)", ylabel="Resistivity (ohm.m)")
    ax.legend()
    ax.grid(color="0.9")
    save(figure, "pipeline_steps.png")


if __name__ == "__main__":
    draw_steps()
