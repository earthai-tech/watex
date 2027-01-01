from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, nct, norm

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, StrOptions
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..io import read_water
from ..io._river import to_dates
from ..io._table import read_table
from ..utils.validation import check_option, find_columns
from ._limits import (
    ACCEPTABILITY,
    HEALTH,
    IRRIGATION,
    LIVESTOCK,
    PH_RANGE,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

LIMITS = {
    "drinking": {**ACCEPTABILITY, **HEALTH},
    "irrigation": IRRIGATION,
    "livestock": LIVESTOCK,
}
#: Fewest samples for a level, and for one season alone.
_FEW, _SEASON = 3, 4
#: Chance that two seasons differ by luck only.
_LUCK = 0.05
#: Most samples that WATex proposes.
_MOST = 200
_COLUMNS = (
    "substance",
    "samples",
    "below",
    "median",
    "highest",
    "design",
    "limit",
    "status",
    "samples_needed",
)


class _Law(NamedTuple):
    """Logarithmic normal law of a substance."""

    mean: float
    spread: float
    #: Samples that carry information: the measured ones.
    size: int


@register(
    "water.source",
    summary="Quality to plan for, from samples of a changing water",
    status="experimental",
    assumptions=(
        "The samples are independent and come from ordinary days. "
        "In one season, the logarithm of each substance follows a "
        "normal law."
    ),
    reference=Reference(
        authors=("Owen, D. B.",),
        year=1958,
        title=(
            "Tables of factors for one-sided tolerance limits for a "
            "normal distribution"
        ),
        journal="Sandia Corporation",
        doi="10.2172/4303062",
    ),
)
@with_docs(SHARED_DOCS)
class WaterSource(BaseSurveyModel):
    """Find the quality to plan for, from several samples.

    A water changes: with the rain, with the depth of a mine, with the
    season. The highest value of some samples hides the bad days. This
    method estimates, for each substance, the level that the water
    passes only on a small part of the days, and adds a margin because
    the samples are few.

    Parameters
    ----------
    level : float, default=0.95
        Part of the days that must stay under the value to plan for.
    confidence : float, default=0.9
        Chance that the value is high enough. More gives a higher
        value.
    use : {"drinking", "irrigation", "livestock"}, default="drinking"
        Limits to compare with.
    limits : dict, optional
        Your own limits, in mg/L. They replace those of WATex for the
        substances you name.
    wet_months : sequence of int, optional
        Months of the wet season, such as ``[5, 6, 7, 10, 11]``. The
        two seasons are then compared.
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each substance, the most worrying first:
        ``samples``; ``below``, those under the detection limit;
        ``median``; ``highest``; ``design``, the value to plan for;
        ``limit``; ``status``; and ``samples_needed``, how many
        samples in all could prove that the water stays under its
        limit, if the next ones look like these. NaN means that more
        samples will not help.
    seasons_ : DataFrame
        Median of each season, their ``ratio`` (wet over dry) and
        ``differ``, True when it is more than luck. Empty without
        dates.
    design_ : DataFrame
        The values to plan for, as one sample. Give it to
        :class:`~watex.TreatmentTrain`.
    missing_ : list of str
        Substances with a limit that were never measured.
    data_ : DataFrame
        The samples, as WATex read them.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    The status is ``"under the limit"`` when the value to plan for is
    under it, ``"above the limit"`` when a sample passed it, and
    ``"not proved"`` between the two. Below three measured values,
    there is no law, and ``design`` is NaN. For the germs, it is the
    highest count. A substance that no sample
    shows is ``"never detected"``, and ``design`` is then the highest
    detection limit.

    Where the two seasons differ, each one has its own law and the
    worst is kept. Values under a detection limit count as such, they
    are not replaced.

    Examples
    --------
    >>> import watex as wx
    >>> mine = wx.simulate_mine_water()
    >>> source = wx.WaterSource(wet_months=[5, 6, 7, 10, 11])
    >>> source = source.fit(mine.samples)
    >>> table = source.table_.set_index("substance")
    >>> table.loc["arsenic", "status"]
    'above the limit'
    """

    _kind = "Water source"
    _reader = staticmethod(read_water)
    _results = {"samples": "", "above": "", "not_proved": ""}
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "level": FRACTION,
        "confidence": FRACTION,
        "use": [StrOptions(LIMITS)],
        "limits": [Mapping, None],
        "wet_months": ["array-like", None],
    }

    def __init__(
        self,
        *,
        level: float = 0.95,
        confidence: float = 0.9,
        use: str = "drinking",
        limits: Mapping[str, float] | None = None,
        wet_months: Sequence[int] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.level = level
        self.confidence = confidence
        self.use = use
        self.limits = limits
        self.wet_months = wet_months
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
        day_first: bool | None = None,
    ) -> WaterSource:
        """Learn how the water changes.

        Parameters
        ----------
        %(data_survey)s
            One row for each sample of the same water, with a column
            ``date`` if you have it.
        %(columns)s
        %(sheet)s
        day_first : bool, optional
            True if 03/04 means 3 April. By default, WATex finds it
            from the order of the dates.

        Returns
        -------
        WaterSource
            The fitted object.
        """
        limits = self._read_limits()
        wet = self._read_months()
        table, log = read_table(data, sheet=sheet)
        found, _ = find_columns(table, [], ["date"])
        given = {
            c: n for c, n in (columns or {}).items() if n != "date"
        }
        for column, name in (columns or {}).items():
            if name == "date":
                found["date"] = column
        rest = table.drop(columns=list(found.values()))
        frame = read_water(rest, columns=given)
        log += [
            # Here, they count as unknown values under the limit.
            m
            for m in frame.attrs["log"]
            if "half the limit" not in m
        ]
        below = frame.attrs["below"]
        date = None
        if "date" in found:
            date = to_dates(table[found["date"]], day_first, log)
            frame.insert(1, "date", date.to_numpy())
        if frame["site"].nunique() not in (1, len(frame)):
            log.append(
                "The samples have several sites, taken here as one "
                "water. Fit each site alone if they differ."
            )
        self.data_ = frame
        season = self._seasons(date, wet, len(frame), log)
        rows, seasons, laws = [], [], {}
        names = [n for n in frame if n not in ("site", "date")]
        for name in names:
            values = frame[name].to_numpy(dtype=float, copy=True)
            under = np.zeros(len(values), dtype=bool)
            under[list(below.get(name, {}))] = True
            values[under] *= 2  # the detection limit itself
            known = np.isfinite(values)
            if not known.any():
                continue
            row, laws[name] = self._row(
                name, values, under, known, season, limits, seasons
            )
            rows.append(row)
        self.table_ = _sort(pd.DataFrame(rows, columns=_COLUMNS))
        self.seasons_ = pd.DataFrame(
            seasons,
            columns=["substance", "dry", "wet", "ratio", "differ"],
        )
        self._laws = laws
        known = self.table_.dropna(subset="design")
        self.design_ = pd.DataFrame(
            [dict(zip(known.substance, known.design, strict=True))]
        )
        self.design_.insert(0, "site", "value to plan for")
        measured = set(self.table_["substance"])
        self.missing_ = [n for n in limits if n not in measured]
        if self.use == "drinking" and "e_coli" not in measured:
            self.missing_.append("e_coli")
        status = self.table_["status"]
        self.samples_ = len(frame)
        self.above_ = int((status == "above the limit").sum())
        self.not_proved_ = int((status == "not proved").sum())
        if self.missing_:
            log.append(
                "Never measured, so nobody knows: "
                f"{', '.join(self.missing_)}."
            )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each substance.
        """
        self._check_fitted()
        return self.table_.copy()

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        substance: str | None = None,
        *,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the samples and the values to plan for.

        Parameters
        ----------
        substance : str, optional
            Substance to draw in time. By default, all of them,
            divided by their limit.
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot_source import plot_source, plot_substance

        self._check_fitted()
        if substance is None:
            return plot_source(self, ax)
        check_option(
            substance, list(self.table_["substance"]), "substance"
        )
        return plot_substance(self, substance, ax)

    def _read_limits(self) -> dict[str, float]:
        for name, value in (self.limits or {}).items():
            if not value > 0:
                raise ValidationError(
                    f"The limit of {name!r} must be greater than "
                    f"zero, got {value!r}."
                )
        return {**LIMITS[self.use], **(self.limits or {})}

    def _read_months(self) -> list[int]:
        months = list(self.wet_months or [])
        if not all(m in range(1, 13) for m in months):
            raise ValidationError(
                "`wet_months` takes numbers from 1 to 12, got "
                f"{months}."
            )
        return months

    def _seasons(
        self,
        date: pd.Series | None,
        wet: list[int],
        size: int,
        log: list[str],
    ) -> NDArray[np.bool_] | None:
        """Return True for each sample of the wet season."""
        if date is None:
            log.append(
                "Without dates, nobody can see if the samples cover "
                "the two seasons."
            )
            return None
        if not wet:
            log.append("Give `wet_months` to compare the two seasons.")
            return None
        season = date.dt.month.isin(wet).to_numpy()
        for name, count in (
            ("wet", int(season.sum())),
            ("dry", int((~season).sum())),
        ):
            if count < _SEASON:
                log.append(
                    f"The {name} season has {count} sample(s). Take "
                    f"at least {_SEASON} in each season."
                )
        return season

    def _row(
        self, name, values, under, known, season, limits, seasons
    ) -> tuple[dict[str, Any], dict[str, _Law]]:
        """Return the line of one substance, and its laws."""
        groups = {"all": known}
        if season is not None:
            parts = {"dry": known & ~season, "wet": known & season}
            if all(p.sum() > 0 for p in parts.values()):
                # Under a detection limit, the order is not known.
                shown = np.where(under, values / 2, values)
                dry, wet = (
                    float(np.median(shown[p])) for p in parts.values()
                )
                differ = False
                if all(p.sum() >= _SEASON for p in parts.values()):
                    test = mannwhitneyu(
                        *(shown[p] for p in parts.values())
                    )
                    differ = bool(test.pvalue < _LUCK)
                seasons.append(
                    {
                        "substance": name,
                        "dry": dry,
                        "wet": wet,
                        "ratio": wet / dry if dry else np.nan,
                        "differ": differ,
                    }
                )
                if differ:
                    groups = parts
        limit = PH_RANGE[1] if name == "ph" else limits.get(name)
        laws = {}
        if name not in ("ph", "e_coli"):
            laws = {
                g: _learn(values[p], under[p])
                for g, p in groups.items()
            }
        measured = values[known & ~under]
        half = np.where(under, values / 2, values)[known]
        design, needed = np.nan, np.nan
        if name == "ph":
            design, limit = self._acid(values[known])
        elif name == "e_coli":
            design, limit = float(values[known].max()), 0.0
        else:
            found = [
                self._reach(law, law.size)
                for law in laws.values()
                if law is not None
            ]
            if found and all(laws.values()):
                design = max(found)
            elif not len(measured):
                design = float(values[known].max())
        highest = float(measured.max()) if len(measured) else np.nan
        status = self._judge(name, values[known], under[known], design)
        if limit is None:
            limit, status = np.nan, "no limit"
        elif name not in ("ph", "e_coli"):
            passed = highest > limit
            status = "not proved"
            if passed:
                status = "above the limit"
            elif not len(measured) and design <= limit:
                status = "never detected"
            elif design <= limit:
                status = "under the limit"
            if status == "not proved" and all(laws.values()):
                needed = self._needed(laws, limit)
                # Some of the next ones will also show nothing.
                seen = sum(law.size for law in laws.values())
                needed = np.ceil(needed * known.sum() / seen)
        return {
            "substance": name,
            "samples": int(known.sum()),
            "below": int(under[known].sum()),
            "median": float(np.median(half)),
            "highest": highest,
            "design": design,
            "limit": limit,
            "status": status,
            "samples_needed": needed,
        }, laws

    def _acid(self, values: NDArray) -> tuple[float, float]:
        """Return the pH to plan for, on its worst side."""
        low, high = PH_RANGE
        acid = np.median(values) <= (low + high) / 2
        limit = low if acid else high
        if len(values) < _FEW:
            return np.nan, limit
        margin = self._factor(len(values)) * values.std(ddof=1)
        sign = -1 if acid else 1
        design = np.clip(values.mean() + sign * margin, 0, 14)
        return float(design), limit

    def _judge(self, name, values, under, design) -> str:
        """Return the status of the pH and of the germs."""
        if name == "e_coli":
            found = (values[~under] > 0).any()
            return "above the limit" if found else "not proved"
        low, high = PH_RANGE
        if name == "ph" and not low <= design <= high:
            out = (values < low) | (values > high)
            return "above the limit" if out.any() else "not proved"
        return "under the limit"

    def _factor(self, size: int) -> float:
        """Return the spreads to add to the mean (Owen, 1958)."""
        shift = norm.ppf(self.level) * np.sqrt(size)
        # SciPy 1.12 warns while it searches, and its answer is good.
        with np.errstate(divide="ignore"):
            factor = nct.ppf(self.confidence, size - 1, shift)
        return float(factor / np.sqrt(size))

    def _reach(self, law: _Law, size: int) -> float:
        return float(
            np.exp(law.mean + self._factor(size) * law.spread)
        )

    def _needed(self, laws: Mapping, limit: float) -> float:
        """Return the samples that could prove the limit is held."""
        total = 0
        for law in laws.values():
            for size in range(max(law.size, _FEW) + 1, _MOST + 1):
                if self._reach(law, size) <= limit:
                    break
            else:
                return np.nan
            total += size
        return float(total)


def _learn(values: NDArray, under: NDArray) -> _Law | None:
    """Return the law of the logarithms, or None."""
    logs = np.log(np.maximum(values, 1e-9))
    measured = logs[~under]
    if len(measured) < _FEW:
        return None
    mean, spread = measured.mean(), measured.std(ddof=1)
    if not under.any():
        return _Law(float(mean), float(spread), len(measured))

    def unlikely(p):
        size = np.exp(p[1])
        seen = norm.logpdf(measured, p[0], size).sum()
        return -seen - norm.logcdf(logs[under], p[0], size).sum()

    best = minimize(
        unlikely,
        [logs.mean(), np.log(max(spread, 0.05))],
        method="Nelder-Mead",
    ).x
    return _Law(float(best[0]), float(np.exp(best[1])), len(measured))


def _sort(table: pd.DataFrame) -> pd.DataFrame:
    """Put the substances above their limit first."""
    ranks = [
        "above the limit",
        "not proved",
        "never detected",
        "under the limit",
        "no limit",
    ]
    order = pd.DataFrame(
        {
            "rank": table["status"].map(ranks.index),
            "ratio": -(table["design"] / table["limit"]).fillna(0),
        }
    )
    order = order.sort_values(["rank", "ratio"], kind="stable")
    return table.loc[order.index].reset_index(drop=True)


def names_of(substances: Iterable[str]) -> list[str]:
    """Return the names as a figure writes them."""
    known = {
        "tds": "dissolved solids",
        "ph": "pH",
        "e_coli": "E. coli",
    }
    return [known.get(n, n.replace("_", " ")) for n in substances]
