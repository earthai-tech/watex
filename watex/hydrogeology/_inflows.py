from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, POSITIVE, StrOptions
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_boreholes

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_BELOW = ("ground", "weathered")


@register(
    "boreholes.inflows",
    summary="How deep to drill, from the inflows of older boreholes",
    status="experimental",
    assumptions=(
        "The older boreholes were placed like the new one, in the "
        "same rock. A borehole that stops without water could have "
        "found it deeper."
    ),
)
@with_docs(SHARED_DOCS)
class InflowDepth(BaseSurveyModel):
    """Find how deep to drill, from the inflows of older boreholes.

    Few boreholes go very deep, so counting the inflows at each depth
    makes the deep ones look rare. WATex divides them by the metres
    that were really drilled. A dry borehole counts down to its end.

    Parameters
    ----------
    share : float, default=0.8
        Part of the boreholes that must have met water at the depth
        that is returned.
    step : float, default=10
        Thickness of the slices of the table, in metres.
    below : {"ground", "weathered"}, default="ground"
        Where depths start: at the ground, or at the bottom of the
        weathered zone, which needs a column ``weathered``.
    %(verbose)s

    Attributes
    ----------
    depth_ : float
        Depth at which ``share`` of the boreholes have met their first
        inflow (m). ``nan`` if the boreholes never reach this share.
    median_depth_ : float
        The same depth for half of the boreholes (m).
    n_boreholes_, n_dry_, n_inflows_ : int
        Boreholes used, those without any inflow, and all inflows.
    table_ : DataFrame
        One row for each slice: ``top``, ``bottom``, ``n_reached``,
        ``drilled`` (m), ``n_inflows``, ``inflows_per_100m`` and
        ``met``, the part of the boreholes with water at its bottom.
    curve_ : tuple of arrays
        Depths of the first inflows, and the part of the boreholes
        with water at each one.
    data_ : DataFrame
        The boreholes that were used, with their ``first_inflow``.
    fit_log_ : list of str
        What WATex decided, such as a borehole left out.

    See Also
    --------
    watex.io.read_boreholes : Read the table of a campaign.

    Notes
    -----
    ``met`` is the estimator of Kaplan and Meier (1958). A borehole
    without water leaves the count at its depth, and is not taken as a
    place without water below.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> table = pd.DataFrame(
    ...     {
    ...         "site": ["A", "B", "C", "D", "E"],
    ...         "depth": [60, 70, 80, 65, 50],
    ...         "flow": [2.0, 1.5, 4.0, 0.8, None],
    ...         "inflow_top": [42, 55, 61, 48, None],
    ...     }
    ... )
    >>> model = wx.InflowDepth(share=0.8).fit(table)
    >>> model.depth_, model.n_dry_
    (61.0, 1)
    """

    _kind = "Depth of the inflows"
    _reader = staticmethod(read_boreholes)
    _results = {
        "depth": "m",
        "median_depth": "m",
        "n_boreholes": "",
        "n_dry": "",
        "n_inflows": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "share": FRACTION,
        "step": POSITIVE,
        "below": [StrOptions(_BELOW)],
    }

    def __init__(
        self,
        *,
        share: float = 0.8,
        step: float = 10.0,
        below: str = "ground",
        verbose: int | bool | None = None,
    ) -> None:
        self.share = share
        self.step = step
        self.below = below
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> InflowDepth:
        """Count the inflows at each depth.

        Parameters
        ----------
        %(data_survey)s
            It needs ``site``, ``depth`` and ``inflow_top``, and can
            have ``inflow_bottom``, ``flow`` and ``weathered``.
        %(columns)s
        %(sheet)s

        Returns
        -------
        InflowDepth
            The fitted object.
        """
        frame = read_boreholes(data, columns=columns, sheet=sheet)
        log = list(frame.attrs["log"])
        needed = ["depth", "inflow_top"]
        if self.below == "weathered":
            needed.append("weathered")
        missing = [n for n in needed if n not in frame]
        if missing:
            raise SurveyError(
                f"The boreholes need the columns {', '.join(missing)}."
                f" Columns are: {', '.join(map(str, frame))}."
            )
        frame = _keep_known(frame, needed, log)
        start = (
            frame["weathered"].to_numpy(float)
            if self.below == "weathered"
            else np.zeros(len(frame))
        )
        end = frame["depth"].to_numpy(float) - start
        inflows = [frame["inflow_top"].to_numpy(float) - start]
        if "inflow_bottom" in frame:
            second = frame["inflow_bottom"].to_numpy(float) - start
            second[second == inflows[0]] = np.nan
            inflows.append(second)
        every = np.stack(inflows, axis=1)
        dry = np.isnan(every).all(axis=1)
        if dry.all():
            raise SurveyError(
                "No borehole of this table has an inflow."
            )
        first = np.full(len(frame), np.nan)
        first[~dry] = np.nanmin(every[~dry], axis=1)
        if self.below == "weathered" and (first < 0).any():
            log.append(
                f"{(first < 0).sum()} borehole(s) met water inside "
                "the weathered zone: their depth is negative."
            )
        # Some tables round the inflow and not the total depth.
        end = np.fmax(end, np.nanmax(np.c_[every, end], axis=1))

        depth, met = _share_with_water(first, end)
        self.data_ = frame.assign(first_inflow=first)
        self.n_boreholes_ = len(frame)
        self.n_dry_ = int(dry.sum())
        self.n_inflows_ = int(np.isfinite(every).sum())
        self.depth_ = _depth_of(self.share, depth, met)
        self.median_depth_ = _depth_of(0.5, depth, met)
        self.curve_ = (depth, met)
        self.table_ = self._count(every, end, depth, met)
        if np.isnan(self.depth_):
            log.append(
                f"Only {met[-1]:.0%} of the boreholes have met water "
                f"at {depth[-1]:g} m, less than the {self.share:.0%} "
                "of `share`."
            )
        if self.n_boreholes_ - self.n_dry_ < 10:
            log.append(
                "Fewer than 10 boreholes have an inflow, so these "
                "depths can change much with the next ones."
            )
        return self._finish(log)

    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the inflows and the part of boreholes with water.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_inflows

        self._check_fitted()
        return plot_inflows(self, ax)

    def _count(self, every, end, depth, met) -> pd.DataFrame:
        low = min(0.0, np.nanmin(every))
        low = np.floor(low / self.step) * self.step
        edges = np.arange(low, end.max() + self.step, self.step)
        rows = []
        for top, bottom in zip(edges[:-1], edges[1:], strict=True):
            drilled = np.clip(end - top, 0, self.step).sum()
            n = int(((every > top) & (every <= bottom)).sum())
            reached = depth <= bottom
            rows.append(
                {
                    "top": top,
                    "bottom": bottom,
                    "n_reached": int((end > top).sum()),
                    "drilled": float(drilled),
                    "n_inflows": n,
                    "inflows_per_100m": 100 * n / drilled
                    if drilled
                    else np.nan,
                    "met": float(met[reached][-1])
                    if reached.any()
                    else 0.0,
                }
            )
        return pd.DataFrame(rows)


def _keep_known(
    frame: pd.DataFrame, needed: list[str], log: list[str]
) -> pd.DataFrame:
    """Leave out the boreholes that say nothing about inflows."""
    known = frame["depth"].notna()
    if "weathered" in needed:
        known &= frame["weathered"].notna()
    if "flow" in frame:
        # With water, but nobody wrote where it came from.
        known &= frame["inflow_top"].notna() | ~(frame["flow"] > 0)
    if not known.all():
        log.append(
            f"{(~known).sum()} borehole(s) without a depth or the "
            "place of their inflow were left out."
        )
    if not known.any():
        raise SurveyError("No borehole has a depth and an inflow.")
    return frame[known].reset_index(drop=True)


def _share_with_water(
    first: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the depths of first inflows and the share with water."""
    depth = np.unique(first[np.isfinite(first)])
    last = np.where(np.isfinite(first), first, end)
    without = 1.0
    met = []
    for d in depth:
        without *= 1 - (first == d).sum() / (last >= d).sum()
        met.append(1 - without)
    return depth, np.array(met)


def _depth_of(
    share: float, depth: np.ndarray, met: np.ndarray
) -> float:
    enough = np.flatnonzero(met >= share - 1e-9)
    return float(depth[enough[0]]) if enough.size else float("nan")
