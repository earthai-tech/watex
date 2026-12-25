"""The decay of the voltage after the current stops."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.ticker import (
    LogLocator,
    NullFormatter,
    StrMethodFormatter,
)

from ..plotting import MARK, data_color
from ..plotting._look import read_look
from ..processing._lines_decay import (
    has_decays,
    judge_decays,
    smooth_terms,
)
from ..processing._work import Option, Work
from ..survey._operation import find_windows
from ._registry import view

#: More curves than this are only a stain.
_MOST = 400


@view(
    "decays",
    "Decay curves of the IP",
    group="Operation",
    makes="figure",
    kinds=("line",),
    options=(
        Option(
            "relative",
            "Same height for all",
            True,
            "yes",
            tip="Divide each curve by its mean, to compare the "
            "shapes.",
        ),
    ),
    when=has_decays,
)
def decays(work: Work, ax: Any, *, relative: bool) -> None:
    """The chargeability of each window after the current stops, one
    curve for each measurement. Good curves fall smoothly and have
    similar shapes. The thick curve is the median of those in use.
    """
    look = read_look({})
    windows = find_windows(work.table)
    time = windows.mean(axis=1).to_numpy()
    value = work.table[windows.index].to_numpy(dtype=float)
    if relative:
        mean = np.abs(judge_decays(work)["mean"].to_numpy())
        with np.errstate(divide="ignore", invalid="ignore"):
            value = value / mean[:, None]
        value[~np.isfinite(value)] = np.nan
    every = int(np.ceil(len(value) / _MOST))
    for rows, color, text in (
        (work.use, data_color(), "Used"),
        (~work.use, MARK, "Rejected"),
    ):
        drawn = value[rows][::every]
        if not len(drawn):
            continue
        ax.plot(time, drawn.T, color=color, linewidth=0.6, alpha=0.35)
        ax.plot([], [], color=color, label=look.say(text))
    good = value[work.use]
    good = good[:, np.isfinite(good).any(axis=0)]
    seen = np.isfinite(value[work.use]).any(axis=0)
    if good.size:
        middle = np.nanmedian(good, axis=0)
        ax.plot(
            time[seen],
            middle,
            color=look.color("outlet"),
            linewidth=2.2,
            label=look.say("Median"),
        )
        # One wild curve must not hide the others.
        low, high = np.nanpercentile(good, [1, 99])
        room = 0.15 * (high - low)
        ax.set_ylim(min(0, low - room), high + room)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(look.say("Time after the current stops (ms)"))
    ax.set_ylabel(
        look.say(
            "Chargeability / its mean"
            if relative
            else "Chargeability (mV/V)"
        )
    )
    title = look.say(
        "{n} curves in use of {m}", n=int(work.use.sum()), m=len(value)
    )
    look.finish(ax, look.heading(title), grid="both")


@view(
    "decay_windows",
    "Windows of the decay",
    group="Operation",
    makes="table",
    kinds=("line",),
    when=has_decays,
)
def decay_windows(work: Work) -> pd.DataFrame:
    """The middle chargeability of each window, and its noise: how far
    the curves in use are from a smooth decay. Leave out the windows
    whose noise is much larger than that of the others.
    """
    windows = find_windows(work.table)
    value = work.table.loc[work.use, windows.index].to_numpy(float)
    time = np.log(windows.mean(axis=1).to_numpy())
    noise = np.full(len(windows), np.nan)
    whole = value[np.isfinite(value).all(axis=1)]
    if len(whole):
        terms = smooth_terms(time)
        shape = np.linalg.lstsq(terms, whole.T, rcond=None)[0]
        left = np.abs(whole - (terms @ shape).T)
        noise = np.median(left, axis=0)
    middle = np.full(len(windows), np.nan)
    some = np.isfinite(value).any(axis=0)
    middle[some] = np.nanmedian(value[:, some], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        percent = 100 * noise / np.abs(middle)
    return pd.DataFrame(
        {
            "start_ms": windows["start"].to_numpy(),
            "end_ms": windows["end"].to_numpy(),
            "chargeability": middle,
            "noise": noise,
            "noise_percent": percent,
        },
        index=pd.RangeIndex(1, len(windows) + 1, name="window"),
    )
