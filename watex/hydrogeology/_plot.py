from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import (
    DATA,
    FORBIDDEN,
    MARK,
    fit_log_axis,
    new_axes,
    tidy,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._pumping import PumpingTest
    from ._steps import StepDrawdownTest

_POINTS = {"linestyle": "none", "marker": "o", "markersize": 6}


def plot_test(model: PumpingTest, ax: Axes | None) -> Axes:
    """Draw a pumping test. The drawdown goes down."""
    ax = new_axes(ax, (8, 5))
    time = model.data_["time"].to_numpy()
    depth, used = model.data_["drawdown"].to_numpy(), model.used_
    ax.plot(
        time[used],
        depth[used],
        color=DATA,
        label="Measured",
        **_POINTS,
    )
    if not used.all():
        ax.plot(
            time[~used],
            depth[~used],
            color=FORBIDDEN,
            markerfacecolor="none",
            label="Not used",
            **_POINTS,
        )
    smooth = np.geomspace(time[0], time[-1], 200)
    ax.plot(
        smooth,
        model.predict(smooth),
        color=MARK,
        linewidth=2,
        label=f"Model, {100 * model.misfit_:.1f} cm misfit",
    )
    fit_log_axis(ax.xaxis, time)
    ax.set_ylim(top=0)
    ax.set_ylim(bottom=1.08 * max(depth.max(), 0.01), top=0)
    recovery = model.method == "recovery"
    since = "the pump stopped" if recovery else "pumping started"
    ax.set_xlabel(f"Time since {since} ({model.time_unit})")
    ax.set_ylabel("Drawdown (m)")
    title = f"Transmissivity {model.transmissivity_:.1e} m2/s"
    if np.isfinite(model.storativity_):
        title += f", storativity {model.storativity_:.1e}"
    return tidy(ax, title, below=-0.27, full=True)


def plot_steps(model: StepDrawdownTest, ax: Axes | None) -> Axes:
    """Draw a step test, with the two parts of the drawdown."""
    ax = new_axes(ax, (8, 5))
    flow = model.data_["flow"].to_numpy()
    q = np.linspace(0, 1.1 * flow.max(), 100)
    total = model.predict(q)
    aquifer = np.zeros_like(q)
    aquifer[1:] = total[1:] * model.efficiency(q[1:]) / 100
    ax.fill_between(
        q, 0, aquifer, color=DATA, alpha=0.15, lw=0, label="Aquifer"
    )
    ax.fill_between(
        q,
        aquifer,
        total,
        color=MARK,
        alpha=0.3,
        lw=0,
        label="Borehole",
    )
    ax.plot(q, total, color=MARK, linewidth=2, label="Model")
    ax.plot(
        flow,
        model.data_["drawdown"],
        color=DATA,
        label="Measured",
        **_POINTS,
    )
    ax.set_xlim(0, q[-1])
    ax.set_ylim(bottom=1.08 * total.max(), top=0)
    ax.set_xlabel(f"Flow ({model.flow_unit})")
    ax.set_ylabel("Drawdown (m)")
    share = float(model.efficiency(flow.max()))
    title = f"Efficiency {share:.0f}% at {flow.max():g} "
    return tidy(ax, title + model.flow_unit, below=-0.27, full=True)
