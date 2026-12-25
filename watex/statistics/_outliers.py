"""Tables and figures of the suspicious measurements."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..exceptions import ValidationError
from ..plotting import MARK, data_color, fit_log_axis
from ..plotting._look import read_look
from ..processing._work import Option, Work
from ._common import (
    LIMIT,
    MAD,
    compare,
    enough,
    frame,
    quantity,
    set_axis,
)
from ._registry import value_names, view
from ._values import COLUMN, read_values

METHODS = {
    "neighbours": "Against the neighbours",
    "median": "Far from the median",
    "box": "Outside of the box plot",
    "together": "Several values together",
}
_LIMIT = Option(
    "limit",
    "Limit",
    LIMIT,
    low=2,
    high=50,
    tip="How many times larger than the usual difference from the "
    "neighbours. Less finds more, also good ones.",
)

# -- outliers -------------------------------------------------------


def find_outliers(
    work: Work, column: str, limit: float
) -> dict[str, np.ndarray]:
    """Return what each method finds. It has True for each outlier."""
    read_values(work, column)
    values = work.table[column].to_numpy(dtype=float)
    use = work.use & np.isfinite(values)
    out = {}
    wrong = np.zeros(len(values), dtype=bool)
    shown = values
    if column in ("resistivity", "resistance"):
        wrong = use & (values <= 0)
        shown = np.log(np.where(values > 0, values, np.nan))
        use = use & ~wrong
    if enough(work, column):
        out["neighbours"] = compare(work, column).suspects(limit)
    some = shown[use]
    if some.size:
        middle = np.median(some)
        spread = MAD * np.median(np.abs(some - middle))
        low, high = np.percentile(some, [25, 75])
        size = high - low
        with np.errstate(invalid="ignore"):
            far = np.abs(shown - middle) > 3.5 * max(spread, 1e-12)
            wide = (shown < low - 1.5 * size - 1e-12) | (
                shown > high + 1.5 * size + 1e-12
            )
        out["median"] = use & far & (spread > 0) | wrong
        out["box"] = use & wide & (size > 0) | wrong
    together = _find_together(work)
    if together is not None:
        out["together"] = together
    return out


def _find_together(work: Work) -> np.ndarray | None:
    """Find rows whose values do not fit each other.

    It uses the distance of the minimum covariance determinant
    (Rousseeuw and Van Driessen, 1999).
    """
    from sklearn.covariance import MinCovDet

    columns = []
    for name in value_names(work):
        if name == "resistance":
            continue
        values = work.table[name].to_numpy(dtype=float)
        if name in ("resistivity", "error", "phase_error"):
            values = np.log(np.where(values > 0, values, np.nan))
        some = values[work.use & np.isfinite(values)]
        if some.size and np.ptp(np.percentile(some, [25, 75])) > 1e-9:
            columns.append(values)
    if len(columns) < 2:
        return None
    data = np.column_stack(columns)
    good = work.use & np.isfinite(data).all(axis=1)
    if good.sum() < 10 * len(columns):
        return None
    with warnings.catch_warnings():
        # Two values that are almost the same give such a warning.
        warnings.simplefilter("ignore")
        found = MinCovDet(random_state=0).fit(data[good])
        away = found.mahalanobis(data[good])
    out = np.zeros(len(data), dtype=bool)
    out[good] = away > stats.chi2.ppf(0.999, len(columns))
    return out


def _where(work: Work) -> pd.DataFrame:
    names = {"sounding": ["ab2", "mn2"], "profile": ["station"]}
    return work.table[names.get(work.kind, list("abmn"))]


@view(
    "outliers",
    "Suspicious measurements",
    group="Quality",
    makes="table",
    options=(
        COLUMN,
        Option(
            "method",
            "Found",
            "neighbours",
            "choice",
            choices={
                **METHODS,
                "two": "By two methods or more",
                "any": "By any method",
            },
            tip="Only the neighbours know where the ground changes. "
            "The other methods can take a good conductive body for "
            "an error.",
        ),
        _LIMIT,
    ),
)
def outliers(
    work: Work, *, column: str, method: str, limit: float
) -> pd.DataFrame:
    """Measurements that do not fit the others, with their numbers in
    the data. Look at each one before you reject it.
    """
    found = find_outliers(work, column, limit)
    votes = np.sum(list(found.values()), axis=0)
    if method in ("two", "any"):
        rows = votes >= (2 if method == "two" else 1)
    elif method in found:
        rows = found[method]
    else:
        raise ValidationError(
            f"There are too few values for {method!r}. Use one of "
            f"{', '.join(map(repr, [*found, 'any']))}."
        )
    table = _where(work).assign(value=work.table[column])
    if enough(work, column):
        near = compare(work, column)
        table["expected"] = near.expected
        table["difference_percent"] = near.percent
    for name, one in found.items():
        table[name] = one
    table["methods"] = votes
    order = "difference_percent" if "expected" in table else "methods"
    table = table[rows].sort_values(order, ascending=False)
    return table.rename_axis("row")


@view(
    "outlier_methods",
    "Methods for outliers",
    group="Quality",
    makes="table",
    options=(COLUMN, _LIMIT),
)
def outlier_methods(
    work: Work, *, column: str, limit: float
) -> pd.DataFrame:
    """How many measurements each method finds, and how many of them
    another method finds too.
    """
    found = find_outliers(work, column, limit)
    votes = np.sum(list(found.values()), axis=0)
    count = max(int(work.use.sum()), 1)
    return frame(
        [
            {
                "method": name,
                "how": METHODS[name],
                "found": int(one.sum()),
                "percent": 100 * one.sum() / count,
                "also_another": int((one & (votes > 1)).sum()),
            }
            for name, one in found.items()
        ],
        "method",
    )


@view(
    "suspects",
    "Suspicious measurements",
    group="Quality",
    makes="figure",
    options=(COLUMN, _LIMIT),
)
def suspects(
    work: Work, ax: Any, *, column: str, limit: float
) -> None:
    """Where the suspicious measurements are. Several on one diagonal
    of a line come from one bad electrode.
    """
    look = read_look({})
    found = find_outliers(work, column, limit)
    votes = np.sum(list(found.values()), axis=0)
    first = found.get("neighbours", np.zeros(len(votes), bool))
    other = ~first & (votes > 1)
    use = work.use
    if work.is_line:
        x, y = quantity(work, "position"), quantity(work, "depth")
        x_name = "Distance (m)"
        line = "none"
        ax.set_ylim(1.06 * y.max(), 0)
        ax.set_ylabel(look.say("Pseudo-depth (m)"))
    else:
        name = "ab2" if work.kind == "sounding" else "station"
        x_name = "AB/2 (m)" if name == "ab2" else "Distance (m)"
        x = work.table[name].to_numpy(dtype=float)
        y = work.table[column].to_numpy(dtype=float)
        line = "-"
    order = np.argsort(x[use], kind="stable")
    ax.plot(
        x[use][order],
        y[use][order],
        linestyle=line,
        marker="o",
        markersize=3.5 if work.is_line else 5,
        color=look.color("none") if work.is_line else data_color(),
        label=look.say("Measurements in use"),
    )
    if not work.is_line:
        if enough(work, column):
            ax.plot(
                x[use][order],
                compare(work, column).expected[use][order],
                color=look.color("none"),
                linestyle="--",
                label=look.say("Expected from the neighbours"),
            )
        set_axis(ax.yaxis, column, y[use], look)
        if work.kind == "sounding" and (y[use] > 0).all():
            # The usual axes of a sounding.
            fit_log_axis(ax.yaxis, y[use])
    for rows, text, color in (
        (other, "Found by two other methods", "#f2a600"),
        (first, "Far from its neighbours", MARK),
    ):
        if rows.any():
            ax.plot(
                x[rows],
                y[rows],
                linestyle="none",
                marker="o",
                markersize=10,
                markerfacecolor="none",
                markeredgewidth=2,
                color=color,
                label=look.say(text),
            )
    ax.set_xlabel(look.say(x_name))
    title = look.say(
        "{n} of {m} measurements are suspicious",
        n=int(first.sum()),
        m=int(use.sum()),
    )
    look.finish(ax, look.heading(title), columns=3)
