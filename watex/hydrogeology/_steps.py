from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import NUMBER, StrOptions, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_pumping
from ..utils.units import FLOW_UNITS, to_si
from ._line import fit_line

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@register(
    "pumping.steps",
    summary="Aquifer loss and well loss from a step test",
    status="experimental",
    assumptions=(
        "Drawdown s = B Q + C Q**2, with steps of the same duration."
    ),
    reference=Reference(
        authors=("Jacob, C. E.",),
        year=1947,
        title=(
            "Drawdown Test to Determine Effective Radius of Artesian "
            "Well"
        ),
        journal=(
            "Transactions of the American Society of Civil Engineers"
        ),
        volume="112",
        pages="1047-1064",
        doi="10.1061/TACEAT.0006033",
    ),
)
@with_docs(SHARED_DOCS)
class StepDrawdownTest(BaseSurveyModel):
    """Separate the losses of the aquifer from those of the borehole.

    The drawdown is ``B * Q + C * Q**2``. The first part comes from the
    aquifer. The second one comes from the borehole: its screen, its
    size and its age.

    Parameters
    ----------
    %(flow_unit)s
    %(verbose)s

    Attributes
    ----------
    aquifer_loss_ : float
        ``B`` (s/m2).
    well_loss_ : float
        ``C`` (s2/m5).
    misfit_ : float
        Usual difference between the data and the model (m).
    data_ : DataFrame
        The steps, as WATex read them.
    fit_log_ : list of str
        What WATex decided, and what the test shows.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> steps = pd.DataFrame(
    ...     {"flow": [2, 4, 6], "drawdown": [2.4, 5.6, 9.6]}
    ... )
    >>> test = wx.StepDrawdownTest().fit(steps)
    >>> float(test.efficiency(4).round(1))  # percent
    71.4
    """

    _kind = "Step-drawdown test"
    _reader = staticmethod(partial(read_pumping, by="flow"))
    _results = {
        "aquifer_loss": "s/m2",
        "well_loss": "s2/m5",
        "misfit": "m",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "flow_unit": [StrOptions(FLOW_UNITS)],
    }

    def __init__(
        self,
        *,
        flow_unit: str = "m3/h",
        verbose: int | bool | None = None,
    ) -> None:
        self.flow_unit = flow_unit
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    @validate_params(
        {
            "static_level": [*NUMBER, None],
        }
    )
    def fit(
        self,
        data: SurveyLike,
        *,
        static_level: float | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> StepDrawdownTest:
        """Find the two losses.

        Parameters
        ----------
        %(data_survey)s
            One row for each step: the flow, and the drawdown or the
            depth of the water at the end of the step.
        static_level : float, optional
            Depth of the water before pumping (m), when the file gives
            the depth of the water.
        %(columns)s
        %(sheet)s

        Returns
        -------
        StepDrawdownTest
            The fitted object.
        """
        frame = read_pumping(
            data,
            by="flow",
            static_level=static_level,
            columns=columns,
            sheet=sheet,
        )
        log = list(frame.attrs["log"])
        if len(frame) < 3:
            raise SurveyError(
                f"A step test needs at least 3 flows, got "
                f"{len(frame)}."
            )
        flow = to_si(frame["flow"].to_numpy(), self.flow_unit)
        depth = frame["drawdown"].to_numpy()
        line = fit_line(flow, depth / flow)
        aquifer, well = line.level, line.slope
        if well < 0:
            log.append(
                "The specific drawdown falls when the flow rises, so "
                "no well loss was found. The borehole may have been "
                "cleaned by the test, or the steps are not stable."
            )
            aquifer, well = float(np.mean(depth / flow)), 0.0
        elif aquifer < 0:
            log.append(
                "All the drawdown comes from the borehole, which is "
                "not usual. Check the steps."
            )
            aquifer = 0.0
            well = float(np.mean(depth / flow**2))
        self.data_ = frame
        self.aquifer_loss_ = aquifer
        self.well_loss_ = well
        residual = depth - flow * (aquifer + well * flow)
        self.misfit_ = float(np.sqrt(np.mean(residual**2)))
        return self._finish(log)

    def predict(self, flow: ArrayLike) -> NDArray[np.float64]:
        """Return the drawdown at the end of a step (m)."""
        self._check_fitted()
        q = np.asarray(to_si(flow, self.flow_unit))
        return q * (self.aquifer_loss_ + self.well_loss_ * q)

    def efficiency(self, flow: ArrayLike) -> NDArray[np.float64]:
        """Return the part of the drawdown due to the aquifer.

        In percent. A low value means that the borehole itself wastes
        energy at this flow.
        """
        self._check_fitted()
        q = np.asarray(to_si(flow, self.flow_unit))
        total = self.aquifer_loss_ + self.well_loss_ * q
        return 100 * self.aquifer_loss_ / total

    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the drawdown of each step and its two parts.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_steps

        self._check_fitted()
        return plot_steps(self, ax)
