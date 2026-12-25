"""Draw the figure of the page on the planning of time-lapse."""

from pathlib import Path

import matplotlib.pyplot as plt
from _look import dress

import watex as wx

IMAGES = Path(__file__).parents[1] / "source" / "images"


def save(figure, name):
    """Save a figure where the page looks for it."""
    file = IMAGES / name
    file.parent.mkdir(parents=True, exist_ok=True)
    dress(figure)
    figure.savefig(file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_limits():
    """The change that is found, at three depths and two errors."""
    plan = wx.make_survey("dipole_dipole", n_electrodes=32)
    mesh = wx.Mesh2D.from_survey(plan)
    dry = mesh.fill(300)
    dry[mesh.box(depth=(0, 3))] = 100
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True, layout="constrained"
    )
    colors = {3: "#15458f", 9: "#6b8e23", 15: "#d9730d"}
    for ax, noise in zip(axes, (0.005, 0.02), strict=True):
        before = wx.Ground2D(mesh, dry).simulate(
            plan, noise=noise, random_state=0
        )
        for top, color in colors.items():
            zone = {"x": (60, 80), "depth": (top, top + 6)}
            found, clear = [0.0], [0.0]
            for change in (20, 40):
                wet = dry.copy()
                wet[mesh.box(**zone)] *= 1 - change / 100
                after = wx.Ground2D(mesh, wet).simulate(
                    plan, noise=noise, random_state=1
                )
                lapse = wx.TimeLapse(change_error=1.4 * noise)
                lapse = lapse.fit([before, after])
                last = lapse.zone(**zone).iloc[-1]
                found.append(-last["change"])
                clear.append(last["clear"])
            ax.plot(
                [0, 20, 40],
                found,
                color=color,
                label=f"{top} to {top + 6} m deep",
            )
            ax.scatter(
                [20, 40],
                found[1:],
                s=70,
                zorder=3,
                edgecolor=color,
                facecolor=[
                    color if part > 0.5 else "white"
                    for part in clear[1:]
                ],
            )
        ax.plot([0, 40], [0, 40], "--", color="gray")
        ax.set(
            title=f"Error of {100 * noise:g} %",
            xlabel="True fall of the resistivity (%)",
        )
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Fall that is found (%)")
    axes[0].legend(frameon=False)
    save(figure, "user_guide/timelapse_limits.png")


if __name__ == "__main__":
    make_limits()
