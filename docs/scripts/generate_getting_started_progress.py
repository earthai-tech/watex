"""Draw the figure of the page about the progress of a fit."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def make_figure():
    """Two lines over the same ground, one with noisy contacts."""
    plan = wx.make_survey("wenner", n_electrodes=20)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(300)
    rho[mesh.box(depth=(0, 5))] = 50
    ground = wx.Ground2D(mesh, rho)

    figure, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for noise, color, marker, name in (
        (0.03, "#15458f", "o", "Noise of 3 %, as announced"),
        (0.12, "#f7931e", "s", "Noise of 12 %, announced as 3 %"),
    ):
        line = ground.simulate(plan, noise=noise, random_state=0)
        # The file would not say that its errors are too small.
        data = line.data.drop(columns="error", errors="ignore")
        ert = wx.ERT(error=0.03).fit(wx.ElectricalSurvey(data))
        steps = ert.fit_history_.query("stage == 'inversion'")
        print(name, steps["misfit"].round(2).tolist())
        ax.plot(
            steps["step"],
            steps["misfit"],
            color=color,
            marker=marker,
            label=name,
        )
    ax.axhline(1, color="0.4", linestyle="--")
    ax.text(1, 1.05, "as good as the errors allow", color="0.3")
    ax.set(
        xlabel="Iteration",
        ylabel="Misfit (errors of the data)",
        yscale="log",
        yticks=[1, 2, 5, 10],
        yticklabels=["1", "2", "5", "10"],
    )
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(alpha=0.3)
    ax.legend()
    path = IMAGES / "getting_started" / "misfit_of_two_lines.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    make_figure()
