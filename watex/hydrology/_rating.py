from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import Interval, StrOptions, whole_from
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_river
from ._power import (
    PowerLaw,
    fit_limit,
    fit_power,
    fit_shift,
    gain,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Smallest gain of a second part, then of a shift. On simulated rivers
# with one straight law, 2 to 6 percent of them get a second part.
_TWO_PARTS = 7.0
_SHIFT = 4.0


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
        flow that WATex finds. ``"auto"`` keeps two if they fit
        clearly better, knowing that close dates are alike.
    shift : {"auto", "find"} or float, default="auto"
        Flow ``Q0`` taken off in the last part, which becomes
        ``a * (Q - Q0)**b`` and bends on logarithmic axes.
        ``"find"`` looks for it, ``"auto"`` keeps it only if it fits
        clearly better, and a number (m3/s) imposes it, such as a
        published one. With 0 the last part is straight.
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
    shift_ : float
        ``Q0`` of the last part (m3/s), 0 for a straight one.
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
        "shift": "m3/s",
        "r2": "",
        "error_factor": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "parts": [StrOptions(("auto",)), whole_from(1, 2)],
        "shift": [
            StrOptions(("auto", "find")),
            Interval(Real, 0, None, closed="left"),
        ],
    }

    def __init__(
        self,
        *,
        parts: int | str = "auto",
        shift: float | str = "auto",
        verbose: int | bool | None = None,
    ) -> None:
        self.parts = parts
        self.shift = shift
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
        law = bend_rating(x, y, law, self.shift, log)
        self._law = law
        self.factor_ = float(np.exp(law.level) * law.smearing)
        self.power_ = np.array(law.slopes)
        self.limit_ = float(law.limit)
        self.shift_ = float(law.shift)
        # Show only what the law has.
        hidden = set()
        if len(law.slopes) == 1:
            hidden.add("limit")
        if not law.shift:
            hidden.add("shift")
        self._results = {
            name: unit
            for name, unit in type(self)._results.items()
            if name not in hidden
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
    one = fit_power(x, y)
    if gain(one, two, x) < _TWO_PARTS:
        return one
    log.append(
        "Two power laws fit clearly better than one. The second one "
        f"starts at {two.limit:.3g} m3/s."
    )
    return two


def bend_rating(
    x: NDArray,
    y: NDArray,
    law: PowerLaw,
    shift: float | str,
    log: list[str],
) -> PowerLaw:
    """Take a flow off in the last part, if asked or useful."""
    if shift == 0 or (shift == "auto" and len(x) < 30):
        return law
    two = len(law.slopes) > 1
    if not isinstance(shift, str):
        # The limit was found without the shift, so keep it.
        end = law.limit if two else float(np.min(x))
        if shift >= end:
            raise SurveyError(
                f"The shift ({shift:g} m3/s) must be smaller than "
                + ("the change of slope" if two else "every flow")
                + f" ({end:.3g} m3/s)."
            )
        limit = law.limit if two else None
        return fit_power(x, y, limit=limit, shift=float(shift))
    bent = fit_shift(x, y, law)
    if shift == "auto" and gain(law, bent, x) < _SHIFT:
        return law
    if bent.shift:
        log.append(
            "The last part is bent: its flow counts from "
            f"{bent.shift:.3g} m3/s."
            + (f" It starts at {bent.limit:.3g} m3/s." if two else "")
        )
    return bent
