from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import ArrayLike, NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import StrOptions
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_river
from ..io._river import to_dates
from ..io._table import read_table
from ..utils.validation import match_columns
from ._power import fit_power
from ._series import as_river

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@register(
    "river.turbidity",
    summary="Suspended matter from the turbidity of a river",
    status="experimental",
    assumptions=(
        "One relation for all the samples: same sensor, same kind of "
        "particles. Errors grow with the concentration."
    ),
    reference=Reference(
        authors=("Duan, N.",),
        year=1983,
        title="Smearing Estimate: A Nonparametric Retransformation "
        "Method",
        journal="Journal of the American Statistical Association",
        volume="78",
        pages="605-610",
        doi="10.1080/01621459.1983.10478017",
    ),
)
@with_docs(SHARED_DOCS)
class TurbidityCurve(BaseSurveyModel):
    """Turn the turbidity into a concentration of suspended matter.

    A sensor gives the turbidity all the time. Some samples of water,
    weighed in a laboratory, say what this turbidity means.

    Parameters
    ----------
    method : {"auto", "linear", "power"}, default="auto"
        ``"linear"`` is ``C = a * T``, ``"power"`` is
        ``C = a * T**b``. ``"auto"`` keeps the straight line, unless
        the power predicts samples that it has not seen clearly
        better.
    %(verbose)s

    Attributes
    ----------
    method_ : str
        The relation that was used.
    factor_ : float
        ``a``, for the mean of the concentration (mg/L).
    power_ : float
        ``b``. It is 1 for a straight line.
    r2_ : float
        Part of the variations of the concentration that the curve
        explains, from 0 to 1.
    error_factor_ : float
        Usual error, as a factor: 1.3 is 30 percent more or less.
    range_ : ndarray
        Lowest and highest turbidity of the samples.
    data_ : DataFrame
        The samples, as WATex used them.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    The errors are proportional to the concentration, so the curve is
    fitted on logarithms and the small values count as much as the
    large ones. The factor is corrected (Duan, 1983), because the
    mean of the concentration is what a flux needs.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> samples = pd.DataFrame(
    ...     {
    ...         "turbidity": [20, 60, 150, 400, 900],
    ...         "concentration": [15, 44, 108, 290, 655],
    ...     }
    ... )
    >>> curve = wx.TurbidityCurve().fit(samples)
    >>> curve.predict([100]).round().tolist()
    [73.0]
    """

    _kind = "Turbidity curve"
    _reader = staticmethod(read_river)
    _results = {
        "method": "",
        "factor": "",
        "power": "",
        "r2": "",
        "error_factor": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "method": [StrOptions(("auto", "linear", "power"))],
    }

    def __init__(
        self,
        *,
        method: str = "auto",
        verbose: int | bool | None = None,
    ) -> None:
        self.method = method
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> TurbidityCurve:
        """Find the relation between turbidity and concentration.

        Parameters
        ----------
        %(data_survey)s
            One row for each sample: ``turbidity`` and
            ``concentration`` (mg/L). With a ``date``, WATex also
            looks for a drift of the sensor.
        %(columns)s
        %(sheet)s

        Returns
        -------
        TurbidityCurve
            The fitted object.
        """
        frame, log = _read_samples(data, columns, sheet)
        x = frame["turbidity"].to_numpy(dtype=float)
        y = frame["concentration"].to_numpy(dtype=float)
        if len(frame) < 3 or np.ptp(x) == 0:
            raise SurveyError(
                "The curve needs at least 3 samples with different "
                f"turbidities, got {len(frame)} sample(s)."
            )
        method = self.method
        if method == "auto":
            errors = {
                name: _hidden_error(x, y, slope)
                for name, slope in (("linear", 1.0), ("power", None))
            }
            better = errors["power"] < 0.9 * errors["linear"]
            method = "power" if better else "linear"
            log.append(
                "Error on samples that the curve has not seen: "
                f"x{np.exp(errors['linear']):.2f} for a straight "
                f"line, x{np.exp(errors['power']):.2f} for a power. "
                f"The {'power' if better else 'straight line'} is "
                "used."
            )
        slope = 1.0 if method == "linear" else None
        law = fit_power(x, y, slope=slope)
        self._law = law
        self.method_ = method
        self.factor_ = float(np.exp(law.level) * law.smearing)
        self.power_ = law.slopes[0]
        self.error_factor_ = law.error_factor
        left = np.sum((y - law.predict(x)) ** 2)
        self.r2_ = float(1 - left / np.sum((y - y.mean()) ** 2))
        self.range_ = np.array([x.min(), x.max()])
        self.data_ = frame
        if len(frame) < 10:
            log.append(
                f"Only {len(frame)} samples: add some, above all "
                "during floods."
            )
        self._look_for_drift(frame, log)
        return self._finish(log)

    def predict(
        self, turbidity: ArrayLike, *, return_interval: bool = False
    ) -> Any:
        """Return the concentration of suspended matter (mg/L).

        Parameters
        ----------
        turbidity : array-like
            Values of the sensor, in the unit of the samples.
        return_interval : bool, default=False
            Also return the limits of the 90 percent interval.

        Returns
        -------
        ndarray, or three of them
            The concentration, then its low and high limits.
        """
        self._check_fitted()
        x = np.asarray(turbidity, dtype=float)
        known = np.where(x > 0, x, np.nan)
        # No turbidity means no suspended matter.
        clear = x == 0
        out = np.where(clear, 0.0, self._law.predict(known))
        if not return_interval:
            return out
        low, high = self._law.interval(known)
        return (
            out,
            np.where(clear, 0.0, low),
            np.where(clear, 0.0, high),
        )

    @with_docs(SHARED_DOCS)
    def transform(self, river: SurveyLike) -> pd.DataFrame:
        """Add the concentration to the table of a station.

        Parameters
        ----------
        river : str, path-like or DataFrame
            Table with ``date`` and ``turbidity``. A concentration
            that is already there is kept.

        Returns
        -------
        DataFrame
            The table, with the column ``concentration`` (mg/L).
        """
        self._check_fitted()
        frame = as_river(river)
        if "turbidity" not in frame:
            raise SurveyError("The table has no column 'turbidity'.")
        values = self.predict(frame["turbidity"])
        log = list(frame.attrs.get("log", []))
        above = (frame["turbidity"] > self.range_[1]).sum()
        if above:
            log.append(
                f"{above} value(s) of turbidity are above the highest "
                f"sample ({self.range_[1]:g}), so their concentration "
                "is less sure."
            )
        out = frame.copy()
        if "concentration" in out:
            values = out["concentration"].fillna(
                pd.Series(values, index=out.index)
            )
        out["concentration"] = values
        out.attrs["log"] = log
        return out

    @with_docs(SHARED_DOCS)
    def plot(self, ax: Axes | None = None, **style: Any) -> Axes:
        """Draw the samples, the curve and its interval.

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
        from ._plot import plot_turbidity

        self._check_fitted()
        with read_look(style).drawing() as look:
            return plot_turbidity(self, ax, look)

    def _look_for_drift(
        self, frame: pd.DataFrame, log: list[str]
    ) -> None:
        if "date" not in frame or len(frame) < 8:
            return
        days = (frame["date"] - frame["date"].min()).dt.days.to_numpy()
        if np.ptp(days) < 30 or np.ptp(self._law.residuals) == 0:
            return
        from scipy.stats import kendalltau

        test = kendalltau(days, self._law.residuals)
        if test.pvalue < 0.01:
            side = "rises" if test.statistic > 0 else "falls"
            log.append(
                "The concentration for the same turbidity "
                f"{side} with time. The sensor may drift: fit one "
                "curve for each period."
            )


def _hidden_error(
    x: NDArray, y: NDArray, slope: float | None
) -> float:
    """Usual error on each sample, with a curve from the others."""
    errors = []
    for i in range(len(x)):
        rest = np.arange(len(x)) != i
        law = fit_power(x[rest], y[rest], slope=slope)
        errors.append(np.log(y[i]) - law.log_predict(x[[i]])[0])
    return float(np.sqrt(np.mean(np.square(errors))))


def _read_samples(
    data: SurveyLike,
    columns: Mapping[str, str] | None,
    sheet: str | int | None,
) -> tuple[pd.DataFrame, list[str]]:
    """Read the samples, which can have no date."""
    table, log = read_table(data, sheet=sheet)
    names = ["turbidity", "concentration"]
    frame, renamed = match_columns(
        table, names, ["date"], columns=columns
    )
    log += renamed
    if "date" in frame:
        frame["date"] = to_dates(frame["date"], None, log)
    good = (frame[names] > 0).all(axis=1)
    if not good.all():
        log.append(
            f"{(~good).sum()} sample(s) without a value above 0 were "
            "left out."
        )
    return frame[good].reset_index(drop=True), log
