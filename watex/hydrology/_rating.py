from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import StrOptions, whole_from
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_river
from ._power import PowerLaw, fit_limit, fit_power

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@register(
    "river.rating",
    summary="Suspended matter from the flow of a river",
    status="experimental",
    assumptions=(
        "C = a Q**b, with one or two parts. The same flow always "
        "carries the same matter, on average."
    ),
    reference=Reference(
        authors=("Asselman, N. E. M.",),
        year=2000,
        title="Fitting and interpretation of sediment rating curves",
        journal="Journal of Hydrology",
        volume="234",
        pages="228-248",
        doi="10.1016/S0022-1694(00)00253-5",
    ),
)
@with_docs(SHARED_DOCS)
class SedimentRating(BaseSurveyModel):
    """Relate the suspended matter to the flow: ``C = a * Q**b``.

    It is the usual way to replace a missing concentration. It is
    simple, but the same flow can carry ten times more matter at the
    start of a flood than at its end. :class:`~watex.GapFiller`
    compares it with a better model.

    Parameters
    ----------
    parts : {"auto", 1, 2}, default="auto"
        Number of power laws. With two, the second one starts at a
        flow that WATex finds. ``"auto"`` keeps two if they predict
        hidden periods clearly better.
    %(verbose)s

    Attributes
    ----------
    factor_ : float
        ``a`` of the first part, for the mean of the concentration.
    power_ : ndarray
        ``b`` of each part.
    limit_ : float
        Flow where the second part starts (m3/s), infinite if there is
        only one.
    r2_ : float
        Part of the variations of the logarithm that it explains.
    error_factor_ : float
        Usual error, as a factor: 3 means three times more or less.
    data_ : DataFrame
        The values that were used.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> river = pd.DataFrame(
    ...     {
    ...         "date": pd.date_range("2024-01-01", periods=5),
    ...         "flow": [10, 20, 40, 80, 160],
    ...         "concentration": [5, 14, 40, 113, 320],
    ...     }
    ... )
    >>> rating = wx.SedimentRating(parts=1).fit(river)
    >>> rating.power_.round(2).tolist()
    [1.5]
    """

    _kind = "Sediment rating curve"
    _reader = staticmethod(read_river)
    _results = {
        "factor": "",
        "power": "",
        "limit": "m3/s",
        "r2": "",
        "error_factor": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "parts": [StrOptions(("auto",)), whole_from(1, 2)],
    }

    def __init__(
        self,
        *,
        parts: int | str = "auto",
        verbose: int | bool | None = None,
    ) -> None:
        self.parts = parts
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SedimentRating:
        """Find the relation between flow and concentration.

        Parameters
        ----------
        %(data_survey)s
            Table with ``date``, ``flow`` (m3/s) and
            ``concentration`` (mg/L). See :func:`~watex.read_river`
            for other units.
        %(columns)s
        %(sheet)s

        Returns
        -------
        SedimentRating
            The fitted object.
        """
        frame = read_river(data, columns=columns, sheet=sheet)
        log = list(frame.attrs["log"])
        for name in ("flow", "concentration"):
            if name not in frame:
                raise SurveyError(
                    f"The table needs the column {name!r}."
                )
        good = (frame[["flow", "concentration"]] > 0).all(axis=1)
        frame = frame[good].reset_index(drop=True)
        if len(frame) < 5:
            raise SurveyError(
                "A rating curve needs at least 5 dates with a flow "
                f"and a concentration, got {len(frame)}."
            )
        x, y = (frame[n].to_numpy() for n in ("flow", "concentration"))
        law = fit_rating(x, y, self.parts, log)
        self._law = law
        self.factor_ = float(np.exp(law.level) * law.smearing)
        self.power_ = np.array(law.slopes)
        self.limit_ = float(law.limit)
        # A single law has no limit to show.
        self._results = {
            name: unit
            for name, unit in type(self)._results.items()
            if name != "limit" or len(law.slopes) > 1
        }
        self.error_factor_ = law.error_factor
        self.r2_ = float(
            1 - np.var(law.residuals) / max(np.var(np.log(y)), 1e-12)
        )
        self.data_ = frame
        if self.r2_ < 0.5:
            log.append(
                f"The flow explains only {100 * self.r2_:.0f} percent "
                "of the variations of the concentration. Other data, "
                "such as the rain or another station, can help: see "
                "GapFiller."
            )
        return self._finish(log)

    def predict(
        self, flow: ArrayLike, *, return_interval: bool = False
    ) -> Any:
        """Return the concentration for these flows (mg/L).

        Parameters
        ----------
        flow : array-like
            Flow of the river (m3/s).
        return_interval : bool, default=False
            Also return the limits of the 90 percent interval.

        Returns
        -------
        ndarray, or three of them
            The concentration, then its low and high limits.
        """
        self._check_fitted()
        x = np.asarray(flow, dtype=float)
        x = np.where(x > 0, x, np.nan)
        if not return_interval:
            return self._law.predict(x)
        return (self._law.predict(x), *self._law.interval(x))

    @with_docs(SHARED_DOCS)
    def plot(self, ax: Axes | None = None, **style: Any) -> Axes:
        """Draw the measurements, the curve and its interval.

        Parameters
        ----------
        %(ax)s
        **style : optional
            Look of the figure, such as ``title="Jons"``,
            ``language="fr"``, ``size=(12, 6)``,
            ``colors={"matter": "navy"}``, ``legend="right"`` or
            ``frame="box"``. :func:`watex.set_plot_style` lists all of
            them, and can choose them once for all the figures.

        Returns
        -------
        matplotlib Axes
            The main axes. Its figure holds the other panels.
        """
        from ..plotting._look import read_look
        from ._plot import plot_rating

        self._check_fitted()
        with read_look(style).drawing() as look:
            return plot_rating(self, ax, look)


def fit_rating(
    x: NDArray, y: NDArray, parts: int | str, log: list[str]
) -> PowerLaw:
    """Fit one or two parts, and say why."""
    if parts == 1 or (parts == "auto" and len(x) < 30):
        return fit_power(x, y)
    two = fit_limit(x, y)
    if parts == 2:
        return two
    # Values that follow each other are alike, so hide long periods.
    errors = np.zeros(2)
    for hidden in np.array_split(np.arange(len(x)), 6):
        rest = np.setdiff1d(np.arange(len(x)), hidden)
        for k, fit in enumerate((fit_power, fit_limit)):
            law = fit(x[rest], y[rest])
            miss = np.log(y[hidden]) - law.log_predict(x[hidden])
            errors[k] += np.sum(miss**2)
    if errors[1] < 0.97 * errors[0]:
        log.append(
            "Two power laws predict hidden periods better than one. "
            f"The second one starts at {two.limit:.3g} m3/s."
        )
        return two
    return fit_power(x, y)
