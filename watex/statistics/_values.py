"""Tables and figures of the values."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..exceptions import ValidationError
from ..plotting import DATA, MARK, tidy
from ..processing._work import Option, Work
from ._registry import VALUES, value_names, view

COLUMN = Option(
    "column",
    "Value",
    "resistivity",
    "choice",
    choices=VALUES,
)


def read_values(work: Work, column: str) -> np.ndarray:
    """Return the values in use of one column."""
    if column not in work.table:
        raise ValidationError(f"These data have no {column}.")
    values = work.table.loc[work.use, column].to_numpy(dtype=float)
    return values[np.isfinite(values)]


@view("summary", "Summary", group="Values", makes="table")
def summary(work: Work) -> pd.DataFrame:
    """Count, median, spread and limits of each measured value."""
    rows = {}
    for name in value_names(work):
        values = read_values(work, name)
        if not values.size:
            continue
        low, middle, high = np.percentile(values, [25, 50, 75])
        rows[name] = {
            "count": values.size,
            "least": values.min(),
            "quarter": low,
            "median": middle,
            "three_quarters": high,
            "most": values.max(),
            "mean": values.mean(),
            "deviation": values.std(ddof=1) if values.size > 1 else 0,
        }
    return pd.DataFrame(rows).T.rename_axis("value")


@view(
    "histogram",
    "Histogram",
    group="Values",
    makes="figure",
    options=(
        COLUMN,
        Option(
            "bins",
            "Bars",
            None,
            "whole",
            low=3,
            high=200,
            empty="auto",
        ),
    ),
)
def histogram(
    work: Work, ax: Any, *, column: str, bins: int | None
) -> None:
    """How many measurements have each value. A second group far from
    the others is often an error.
    """
    values = read_values(work, column)
    if not values.size:
        raise ValidationError("No measurement is left in use.")
    log = column in ("resistivity", "resistance")
    log = log and 0 < 5 * values.min() < values.max()
    shown = np.log10(values) if log else values
    edges = np.histogram_bin_edges(shown, bins or "auto")
    ax.hist(
        values,
        10**edges if log else edges,
        color=DATA,
        edgecolor="white",
        linewidth=0.8,
        label="Measurements in use",
    )
    if log:
        ax.set_xscale("log")
    middle = np.median(values)
    ax.axvline(
        middle, color=MARK, linewidth=2, label=f"Median {middle:.3g}"
    )
    ax.set_xlabel(VALUES[column])
    ax.set_ylabel("Number of measurements")
    tidy(ax, f"{len(values)} measurements")
