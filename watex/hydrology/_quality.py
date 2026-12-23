from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import SurveyLike
from ..base import BaseSurveyModel
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..io import read_contaminants
from ..utils.validation import check_option
from ._limits import limits_of
from ._trend import QUARTERS, quarter_of, season_test, seasonal_trend

UNLIKELY = "below the first limit"
POSSIBLE = "between the limits"
LIKELY = "above the second limit"
UNKNOWN = "no limit"


@register(
    "river.sediment_quality",
    summary="Contaminants of suspended matter: limits, trend, season",
    status="experimental",
    assumptions=(
        "The limits are for whole sediment of fresh water. They sort "
        "the substances, and do not replace a test on animals."
    ),
    reference=Reference(
        authors=(
            "MacDonald, D. D.",
            "Ingersoll, C. G.",
            "Berger, T. A.",
        ),
        year=2000,
        title=(
            "Development and evaluation of consensus-based sediment "
            "quality guidelines for freshwater ecosystems"
        ),
        journal=(
            "Archives of Environmental Contamination and Toxicology"
        ),
        volume="39",
        pages="20-31",
        doi="10.1007/s002440010075",
    ),
)
@with_docs(SHARED_DOCS)
class SedimentQuality(BaseSurveyModel):
    """Compare the contaminants of a river with toxicity limits.

    For each substance on the suspended matter, WATex counts the
    samples above two limits, and looks for a trend over the years
    and for a season.

    Parameters
    ----------
    limits : dict, optional
        Your own limits in mg/kg, two for each substance:
        ``{"lead": (30, 100)}``. They replace those of WATex.
    %(verbose)s

    Attributes
    ----------
    substances_ : ndarray of str
        The substances of the file.
    status_ : ndarray of str
        Place of the median: ``"below the first limit"`` (harmful
        effects are not expected), ``"between the limits"`` (they are
        possible), ``"above the second limit"`` (they are frequent)
        or ``"no limit"``.
    table_ : DataFrame
        One row for each substance: ``samples``, ``below``, those
        under the detection limit (percent), ``median``, ``low`` and
        ``high``, which hold 80 percent of the samples (mg/kg), the
        limits ``tec`` and ``pec``, ``above_tec`` and ``above_pec``
        (percent of the samples), and ``status``.
    trends_ : DataFrame
        For each substance: ``trend`` with its 90 percent interval
        ``low`` and ``high`` (percent of the median, each year),
        ``p_value``, the ``season`` with the highest median,
        ``season_ratio``, that median divided by the lowest one, and
        ``season_p_value``. NaN with too few samples.
    seasons_ : DataFrame
        Median of each season (mg/kg), without the trend.
    data_ : DataFrame
        The analyses in mg/kg.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    The limits are the consensus values of MacDonald et al. (2000):
    the threshold effect concentration (TEC) and the probable effect
    concentration (PEC).

    The trend compares only samples of the same season, so that a
    year with more samples in summer does not make a false trend
    (Hirsch et al., 1982). Each season of each year counts once,
    because samples of the same weeks look like each other. A change
    of a few percent each year needs about six years to be seen.

    References
    ----------
    Hirsch, R. M., Slack, J. R., Smith, R. A. (1982). Techniques of
    trend analysis for monthly water quality data. Water Resources
    Research, 18, 107-121. https://doi.org/10.1029/WR018i001p00107

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> lab = pd.DataFrame(
    ...     {
    ...         "date": pd.date_range("2016-01-15", periods=4),
    ...         "Pb": [30.0, 28.0, 33.0, 29.0],
    ...         "Ni": [38.0, 41.0, 36.0, 52.0],
    ...     }
    ... )
    >>> quality = wx.SedimentQuality().fit(lab)
    >>> quality.table_[["median", "above_tec", "above_pec"]]
               median  above_tec  above_pec
    substance
    lead         29.5        0.0        0.0
    nickel       39.5      100.0       25.0
    """

    _kind = "Contaminants of the suspended matter"
    _reader = staticmethod(read_contaminants)
    _results = {"substances": "", "status": ""}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "limits": [Mapping, None],
    }

    def __init__(
        self,
        *,
        limits: Mapping[str, tuple[float, float]] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.limits = limits
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SedimentQuality:
        """Compare the samples with the limits.

        Parameters
        ----------
        %(data_survey)s
            One row for each sample, as for
            :func:`~watex.read_contaminants`.
        %(columns)s
        %(sheet)s

        Returns
        -------
        SedimentQuality
            The fitted object.
        """
        frame = as_contaminants(data, columns, sheet)
        log = list(frame.attrs["log"])
        self.data_ = frame
        names = substances_of(frame)
        given = self._own_limits(names)
        rows, trends, seasons = {}, {}, {}
        for name in names:
            found = given.get(name) or limits_of(name)
            rows[name] = self._compare(frame, name, found)
            trends[name], seasons[name] = _follow(frame, name)
        self.substances_ = np.array(names, dtype=object)
        self.table_ = _as_table(rows)
        self.trends_ = _as_table(trends)
        self.seasons_ = _as_table(seasons)
        self.status_ = self.table_["status"].to_numpy(dtype=object)
        self._warn(log)
        return self._finish(log)

    def _own_limits(
        self, names: list[str]
    ) -> dict[str, tuple[float, float]]:
        out = {}
        for name, pair in dict(self.limits or {}).items():
            check_option(name, names, "limits")
            try:
                low, high = (float(v) for v in pair)
            except (TypeError, ValueError):
                low, high = np.nan, np.nan
            if not 0 < low <= high:
                raise ValidationError(
                    f"The limits of {name!r} must be two numbers in "
                    "mg/kg, the smaller one first, such as (30, 100)."
                    f" Got {pair!r}."
                )
            out[name] = (low, high)
        return out

    @staticmethod
    def _compare(
        frame: pd.DataFrame,
        name: str,
        limits: tuple[float, float] | None,
    ) -> dict[str, Any]:
        values = frame[name].dropna().to_numpy()
        tec, pec = limits or (np.nan, np.nan)
        median = float(np.median(values))
        low, high = np.quantile(values, [0.1, 0.9])
        status = (
            UNKNOWN
            if limits is None
            else UNLIKELY
            if median < tec
            else POSSIBLE
            if median <= pec
            else LIKELY
        )
        known = limits is not None
        under = len(frame.attrs["below"][name])
        return {
            "samples": len(values),
            "below": 100 * under / len(values),
            "median": median,
            "low": float(low),
            "high": float(high),
            "tec": tec,
            "pec": pec,
            "above_tec": 100 * np.mean(values > tec)
            if known
            else np.nan,
            "above_pec": 100 * np.mean(values > pec)
            if known
            else np.nan,
            "status": status,
        }

    def _warn(self, log: list[str]) -> None:
        table = self.table_
        unknown = table.index[table["status"] == UNKNOWN]
        if len(unknown):
            log.append(
                f"No limit is known for {', '.join(unknown)}. Give "
                "yours with `limits`."
            )
        high = table[(table["above_pec"] > 0)]
        for name, row in high.iterrows():
            log.append(
                f"{row['above_pec']:.0f} percent of the samples of "
                f"{name!r} are above the limit where harmful effects "
                "are frequent."
            )
        few = self.trends_.index[self.trends_["trend"].isna()]
        if len(few):
            log.append(
                f"No trend was calculated for {', '.join(few)}: it "
                "needs samples of the same season in several years, "
                "most of them above the detection limit."
            )

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "limits",
        *,
        substances: Sequence[str] | None = None,
        ax: Any = None,
        **style: Any,
    ) -> Any:
        """Draw the limits, the trends or the seasons.

        Parameters
        ----------
        kind : {"limits", "boxes", "trend", "season"}
            ``"limits"`` draws the samples of all the substances,
            divided by their first limit. The others draw one panel
            for each substance: ``"boxes"`` its samples beside the
            two limits, ``"trend"`` its change with time, and
            ``"season"`` its four seasons.
        substances : list of str, optional
            Substances to draw. By default, all of them for
            ``"limits"``, or the first six.
        ax : matplotlib Axes, optional
            Axes to draw on, one for each substance except for
            ``"limits"``.
        **style : optional
            Look of the figure, such as ``title="Jons"``,
            ``language="fr"``, ``size=(12, 6)``,
            ``colors={"matter": "navy"}``, ``legend="right"`` or
            ``frame="box"``. :func:`watex.set_plot_style` lists all of
            them, and can choose them once for all the figures.

        Returns
        -------
        matplotlib Axes, or an array of them
        """
        from ..plotting._look import read_look
        from . import _plot_quality as figures

        self._check_fitted()
        kinds = ("limits", "boxes", "trend", "season")
        check_option(kind, kinds, "kind")
        names = choose(self.substances_, substances)
        if substances is None and kind != "limits":
            names = names[:8] if kind == "boxes" else names[:6]
        draw = {
            "limits": figures.plot_limits,
            "boxes": figures.plot_boxes,
            "trend": figures.plot_trend,
            "season": figures.plot_season,
        }[kind]
        with read_look(style).drawing() as look:
            return draw(self, names, ax, look)


def as_contaminants(
    data: SurveyLike,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> pd.DataFrame:
    """Return a table of `read_contaminants`."""
    if (
        isinstance(data, pd.DataFrame)
        and {"log", "below"} <= set(data.attrs)
        and columns is None
        and sheet is None
        and "date" in data
    ):
        return data
    return read_contaminants(data, columns=columns, sheet=sheet)


def substances_of(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame if c not in ("date", "end")]


def middle_of(frame: pd.DataFrame) -> pd.Series:
    """Return the middle of each sampling period."""
    if "end" not in frame:
        return frame["date"]
    end = frame["end"].fillna(frame["date"])
    return frame["date"] + (end - frame["date"]) / 2


def choose(known: Any, wanted: Sequence[str] | None) -> list[str]:
    """Return the substances to draw."""
    if wanted is None:
        return list(known)
    names = [wanted] if isinstance(wanted, str) else list(wanted)
    for name in names:
        check_option(name, list(known), "substances")
    return names


def _as_table(rows: dict[str, dict[str, Any]]) -> pd.DataFrame:
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "substance"
    return table


def _follow(
    frame: pd.DataFrame, name: str
) -> tuple[dict[str, Any], dict[str, float]]:
    """Return the trend and the medians of the seasons."""
    good = frame[name].notna()
    dates = middle_of(frame)[good]
    values = frame.loc[good, name].to_numpy()
    median = float(np.median(values))
    trend = dict.fromkeys(
        ("trend", "low", "high", "p_value"), float("nan")
    ) | {
        "season": "",
        "season_ratio": np.nan,
        "season_p_value": np.nan,
    }
    seasons = dict.fromkeys(QUARTERS, float("nan"))
    if len(frame.attrs["below"][name]) > 0.5 * len(values):
        return trend, seasons
    years = (dates - dates.min()).dt.total_seconds().to_numpy()
    years = years / (365.25 * 86400)
    quarter = quarter_of(dates)
    found = seasonal_trend(years, values, quarter)
    if found is not None:
        for key, value in (
            ("trend", found.slope),
            ("low", found.low),
            ("high", found.high),
        ):
            trend[key] = 100 * value / median
        trend["p_value"] = found.p_value
        middle = years - np.median(years)
        values = np.maximum(values - found.slope * middle, 0)
    season = quarter % 4
    for k, label in enumerate(QUARTERS):
        if (season == k).sum() >= 3:
            seasons[label] = float(np.median(values[season == k]))
    known = {k: v for k, v in seasons.items() if v == v}
    if len(known) > 1 and min(known.values()) > 0:
        trend["season"] = max(known, key=known.get)
        trend["season_ratio"] = max(known.values()) / min(
            known.values()
        )
        trend["season_p_value"] = season_test(values, quarter)
    return trend, seasons
