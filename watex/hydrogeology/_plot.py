from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotting import (
    FORBIDDEN,
    MARK,
    apply_look,
    data_color,
    fit_log_axis,
    new_axes,
    points_style,
    tidy,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._inflows import InflowDepth
    from ._pumping import PumpingTest
    from ._steps import StepDrawdownTest

_POINTS = {
    "linestyle": "none",
    "marker": "o",
    "markersize": 6,
}


def plot_test(model: PumpingTest, ax: Axes | None) -> Axes:
    """Draw a pumping test. The drawdown goes down."""
    ax = new_axes(ax, (8, 5))
    time = model.data_["time"].to_numpy()
    depth, used = model.data_["drawdown"].to_numpy(), model.used_
    ax.plot(
        time[used],
        depth[used],
        label="Measured",
        **points_style({**_POINTS, "color": data_color()}),
    )
    if not used.all():
        ax.plot(
            time[~used],
            depth[~used],
            label="Not used",
            **points_style({**_POINTS, "color": FORBIDDEN})
            | {"markerfacecolor": "none"},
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
        q,
        0,
        aquifer,
        color=data_color(),
        alpha=0.15,
        lw=0,
        label="Aquifer",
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
        label="Measured",
        **points_style({**_POINTS, "color": data_color()}),
    )
    ax.set_xlim(0, q[-1])
    ax.set_ylim(bottom=1.08 * total.max(), top=0)
    ax.set_xlabel(f"Flow ({model.flow_unit})")
    ax.set_ylabel("Drawdown (m)")
    share = float(model.efficiency(flow.max()))
    title = f"Efficiency {share:.0f}% at {flow.max():g} "
    return tidy(ax, title + model.flow_unit, below=-0.27, full=True)


def plot_inflows(model: InflowDepth, ax: Axes | None) -> Axes:
    """Draw inflows for each slice, and the share with water."""
    ax = new_axes(ax, (7, 6))
    table = model.table_
    ax.barh(
        (table["top"] + table["bottom"]) / 2,
        table["inflows_per_100m"],
        height=0.86 * (table["bottom"] - table["top"]),
        color=data_color(),
        alpha=0.55,
        label="Inflows for 100 m drilled",
    )
    for row in table.itertuples():
        if row.n_inflows:
            ax.annotate(
                str(row.n_inflows),
                (row.inflows_per_100m, (row.top + row.bottom) / 2),
                (4, 0),
                textcoords="offset points",
                va="center",
                fontsize="small",
            )
    depth, met = model.curve_
    share = ax.twiny()
    share.step(
        np.r_[0, 100 * met, 100 * met[-1]],
        np.r_[table["top"].iloc[0], depth, table["bottom"].iloc[-1]],
        where="pre",
        color=MARK,
        linewidth=2.4,
        label="Boreholes that have met water",
    )
    if np.isfinite(model.depth_):
        share.axhline(
            model.depth_,
            color=FORBIDDEN,
            linestyle="--",
            linewidth=1.2,
            label=f"{model.share:.0%} at {model.depth_:g} m",
        )
    share.set_xlim(0, 100)
    share.set_xlabel("Boreholes that have met water (%)")
    share.spines[["right", "left", "bottom"]].set_visible(False)
    handles, names = ax.get_legend_handles_labels()
    more = share.get_legend_handles_labels()
    low = table["top"].iloc[0]
    ax.set_ylim(table["bottom"].iloc[-1], low)
    where = "ground" if model.below == "ground" else "weathered zone"
    ax.set_xlabel("Inflows for 100 m drilled")
    ax.set_ylabel(f"Depth below the {where} (m)")
    tidy(ax, "")
    ax.legend(
        handles + more[0],
        names + more[1],
        fontsize="small",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, -0.13),
        ncols=3,
    )
    return apply_look(ax)
