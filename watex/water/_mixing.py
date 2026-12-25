from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy import stats

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, NOT_NEGATIVE, StrOptions
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..io import read_water
from ..io._table import read_table
from ..utils.chemistry import EQUIVALENT
from ..utils.validation import check_option, find_column
from ._quality import _balance_error
from ._sea import SEA, SEA_SALINITY, salinity

if TYPE_CHECKING:
    from matplotlib.axes import Axes

ABOVE = "above the mixing"
BELOW = "below the mixing"
ON_LINE = "follows the mixing"
HIDDEN = "under the detection limit"
FRESH = "fresh reference"
_SEA_WATER = "sea water"
_BOTH = "sea water and basin"
_BASIN = "not the sea water"
UNKNOWN = "not known"
_NOT_MIXED = {"site", "ph", "turbidity", "e_coli", "alkalinity"}
# Fresh water with more chloride than this may hold sea water (mg/L).
_SUSPECT = 100.0


@register(
    "water.sea_mixing",
    summary="Share of sea water, and what does not come from it",
    reference=Reference(
        authors=("Hutton, P. H.", "Roy, S. B."),
        year=2023,
        title=(
            "Extension of the Practical Salinity Scale to Estimate "
            "Major Ion Concentrations: Application to the San "
            "Francisco Estuary"
        ),
        journal="Estuaries and Coasts",
        volume="46",
        pages="1375-1386",
        doi="10.1007/s12237-023-01211-z",
    ),
    status="experimental",
    assumptions=(
        "The salt comes from one sea water and one fresh water. The "
        "chloride is neither added nor removed on the way."
    ),
)
@with_docs(SHARED_DOCS)
class SeawaterMixing(BaseSurveyModel):
    """Find the share of sea water, and the origin of substances.

    In an estuary or a coastal aquifer, fresh water mixes with the
    sea. The chloride gives the share of sea water in each sample.
    WATex then compares each other substance with what this mixing
    alone would give: more was added on the way, less was removed.

    Parameters
    ----------
    tracer : {"chloride", "conductivity"}, default="chloride"
        What gives the share of sea water. The conductivity must be
        at 25 °C, and is turned into a salinity.
    fresh : list of str or dict, optional
        Fresh water before any sea water: the names of its samples in
        your file, or its contents in mg/L, such as ``{"chloride": 8,
        "iron": 0.4}``. By default, the sample of each group with the
        least chloride or conductivity.
    sea : dict, optional
        Contents of your sea water in mg/L. They replace those of the
        standard sea water for the substances you name.
    group : str, optional
        Column that names the river or the aquifer. Each one then has
        its own fresh water.
    error : float, default=0.1
        Usual error of an analysis: 0.1 is 10 percent.
    fresh_error : float, default=0.3
        How much the fresh water changes from place to place. It is
        measured instead when ``fresh`` names three samples or more.
    %(verbose)s

    Attributes
    ----------
    site_ : ndarray of str
        Name of each sample.
    sea_share_ : ndarray
        Share of sea water in each sample (percent).
    samples_ : DataFrame
        For each sample: ``site``, ``group``, ``sea_share`` and its
        ``error`` (percent of the water).
    substances_ : DataFrame
        For each substance: its content in the fresh and the sea
        water (mg/L), ``from_sea``, the percent of the measured
        content that the sea water brings (median of the samples),
        ``origin``, the number of samples ``above`` and ``below`` the
        mixing, and ``trend``, what it does when the sea water grows,
        with its ``p_value``.
    deviations_ : DataFrame
        One row for each sample and substance: ``measured`` and
        ``expected`` (mg/L), ``excess``, the difference,
        ``excess_meq`` for an ion (meq/L), ``ratio``, measured
        divided by expected, and ``result``.
    data_ : DataFrame
        The analyses, as WATex read them (mg/L).
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    A sample is above or below the mixing when it is farther than two
    standard errors. The error counts that of the analysis, of the
    share and of the fresh water. About one sample in twenty is
    wrongly named.

    ``origin`` is ``"sea water"`` when the sea brings 80 percent or
    more, ``"not the sea water"`` under 20 percent, and ``"sea water
    and basin"`` between. A metal can rise with the sea water without
    coming from it: the salt frees metals from the mud, and a town or
    a harbour is often close to the sea.

    The contents of the sea come from the standard sea water (Millero
    et al., 2008) and, for the metals, from the open ocean. Near a
    coast they are often higher: measure yours and give ``sea``.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> estuary = pd.DataFrame(
    ...     {
    ...         "site": ["E1", "E2", "E3", "E4"],
    ...         "Cl": [10, 210, 420, 1000],
    ...         "Na": [8, 118, 238, 556],
    ...         "Fe": [0.40, 0.42, 0.38, 1.9],
    ...     }
    ... )
    >>> mixing = wx.SeawaterMixing().fit(estuary)
    >>> mixing.sea_share_.round(1).tolist()
    [0.0, 1.0, 2.1, 5.0]
    >>> names = ["substance", "from_sea", "origin", "above", "below"]
    >>> mixing.substances_[names].round(0)
      substance  from_sea             origin  above  below
    0    sodium      96.0          sea water      0      0
    1      iron       0.0  not the sea water      1      0
    """

    _kind = "Mixing with sea water"
    _results = {"site": "", "sea_share": "%"}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "tracer": [StrOptions(["chloride", "conductivity"])],
        "fresh": [Mapping, "array-like", None],
        "sea": [Mapping, None],
        "group": [str, None],
        "error": FRACTION,
        "fresh_error": NOT_NEGATIVE,
    }

    def __init__(
        self,
        *,
        tracer: str = "chloride",
        fresh: Sequence[str] | Mapping[str, float] | None = None,
        sea: Mapping[str, float] | None = None,
        group: str | None = None,
        error: float = 0.1,
        fresh_error: float = 0.3,
        verbose: int | bool | None = None,
    ) -> None:
        self.tracer = tracer
        self.fresh = fresh
        self.sea = sea
        self.group = group
        self.error = error
        self.fresh_error = fresh_error
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> SeawaterMixing:
        """Compare the analyses with the mixing.

        Parameters
        ----------
        %(data_survey)s
            One row for each sample, as for
            :class:`~watex.WaterQuality`.
        %(columns)s
        %(sheet)s

        Returns
        -------
        SeawaterMixing
            The fitted object.
        """
        frame, limits, log = self._read(data, columns, sheet)
        self.data_ = frame
        self.site_ = frame["site"].to_numpy(dtype=object)
        names = [
            n
            for n in frame
            if n not in {*_NOT_MIXED, "group", "tds", "conductivity"}
            and n != self.tracer
        ]
        sea = self._sea_water(names)
        tracer = self._tracer_of(frame)
        shares = np.zeros(len(frame))
        errors = np.zeros(len(frame))
        parts, ends = [], []
        for group, rows in self._rows().items():
            chosen, given = self._fresh_rows(group, rows, tracer, log)
            fresh, spread = self._fresh_water(
                names, chosen, given, limits
            )
            first = self._fresh_tracer(tracer, chosen, given)
            last = self._sea_tracer(sea)
            if first >= last:
                raise SurveyError(
                    "The fresh water has as much salt as the sea "
                    "water. Check the units, and `fresh`."
                )
            share = (tracer[rows] - first) / (last - first)
            shares[rows] = np.maximum(share, 0.0)
            errors[rows] = (
                self.error
                * np.hypot(tracer[rows], first)
                / (last - first)
            )
            ends.append(pd.Series(fresh, name=group))
            for name in names:
                parts.append(
                    self._compare(
                        name,
                        rows,
                        shares[rows],
                        errors[rows],
                        (fresh[name], spread[name], sea.get(name)),
                        limits.get(name, {}),
                        chosen,
                    )
                )
        self.sea_share_ = 100 * shares
        self.samples_ = pd.DataFrame(
            {
                "site": self.site_,
                "group": frame["group"],
                "sea_share": self.sea_share_,
                "error": 100 * errors,
            }
        )
        order = {n: i for i, n in enumerate(names)}
        self.deviations_ = (
            pd.concat(parts, ignore_index=True)
            if parts
            else self._compare("", np.arange(0), *[np.zeros(0)] * 2)
        )
        self.deviations_ = self.deviations_.sort_values(
            "substance", key=lambda c: c.map(order), kind="stable"
        ).reset_index(drop=True)
        self._fresh_values = pd.DataFrame(ends)
        self.substances_ = pd.DataFrame(
            [self._describe(n, sea.get(n)) for n in names]
        )
        self._explain(names, log)
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return the share of sea water, one row for each sample."""
        self._check_fitted()
        return self.samples_.copy()

    def plot(
        self,
        kind: str = "deviations",
        *,
        substance: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the mixing.

        Parameters
        ----------
        kind : {"deviations", "mixing", "shares"}
            ``"deviations"`` draws each substance divided by what the
            mixing gives. ``"mixing"`` draws one substance against
            the share of sea water. ``"shares"`` draws the share of
            sea water in each sample.
        substance : str, optional
            For ``"mixing"``, such as ``"iron"``. The first one by
            default.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._mixing_plot import (
            plot_deviations,
            plot_mixing,
            plot_shares,
        )

        self._check_fitted()
        check_option(kind, ["deviations", "mixing", "shares"], "kind")
        if kind == "shares":
            return plot_shares(self, ax)
        names = list(self.deviations_["substance"].unique())
        if not names:
            raise SurveyError(
                "No substance has a known content in the sea water. "
                "Give it with `sea`."
            )
        if kind == "deviations":
            return plot_deviations(self, ax)
        name = substance or names[0]
        check_option(name, names, "substance")
        return plot_mixing(self, name, ax)

    def _read(
        self,
        data: SurveyLike,
        columns: Mapping[str, str] | None,
        sheet: str | int | None,
    ) -> tuple[pd.DataFrame, dict[str, dict[int, float]], list[str]]:
        table, first = read_table(data, sheet=sheet)
        groups = pd.Series("all", index=table.index)
        if self.group is not None:
            column = find_column(table, self.group, "group")
            if table[column].isna().any():
                raise SurveyError(
                    f"Column {column!r} has an empty cell. Name the "
                    "group of each sample."
                )
            groups = table[column].astype(str).str.strip()
            table = table.drop(columns=column)
        frame = read_water(table, columns=columns)
        log = [*first, *frame.attrs["log"]]
        below = frame.attrs["below"]
        frame.insert(1, "group", groups.to_numpy())
        if self.tracer not in frame:
            other = {"chloride", "conductivity"} - {self.tracer}
            hint = (
                f" Use tracer={other.pop()!r}."
                if other <= set(frame)
                else ""
            )
            raise SurveyError(
                f"No column of {self.tracer} was found.{hint}"
            )
        known = frame[self.tracer].notna()
        if not known.all():
            log.append(
                f"{int((~known).sum())} sample(s) without "
                f"{self.tracer} were left out."
            )
            if not known.any():
                raise SurveyError(f"No sample has its {self.tracer}.")
        # The rows change, and so do those of the hidden values.
        place = np.cumsum(known) - 1
        limits = {
            name: {
                int(place[row]): limit
                for row, limit in rows.items()
                if known[row]
            }
            for name, rows in below.items()
        }
        frame = frame[known].reset_index(drop=True)
        frame.attrs = {}
        return frame, limits, log

    def _rows(self) -> dict[str, NDArray]:
        groups = self.data_["group"]
        return {
            g: np.flatnonzero(groups == g) for g in groups.unique()
        }

    def _tracer_of(self, frame: pd.DataFrame) -> NDArray:
        values = frame[self.tracer].to_numpy(dtype=float)
        if self.tracer == "conductivity":
            return salinity(values)
        return values

    def _sea_tracer(self, sea: Mapping[str, float]) -> float:
        if self.tracer == "chloride":
            return sea["chloride"]
        given = (self.sea or {}).get("conductivity")
        if given is None:
            return SEA_SALINITY
        return float(salinity(given))

    def _sea_water(self, names: list[str]) -> dict[str, float]:
        given = dict(self.sea or {})
        known = sorted({*SEA, *names, "conductivity"})
        for name, value in given.items():
            check_option(name, known, "sea")
            _check_content(name, value, "sea")
        return {**SEA, **given}

    def _fresh_rows(
        self, group: str, rows: NDArray, tracer: NDArray, log: list
    ) -> tuple[NDArray, dict[str, float]]:
        """Return the fresh samples, or the contents that are given."""
        if isinstance(self.fresh, Mapping):
            given = dict(self.fresh)
            if self.tracer not in given:
                raise ValidationError(
                    f"`fresh` must give the {self.tracer}, which is "
                    "the tracer."
                )
            for name, value in given.items():
                check_option(
                    name, sorted({*SEA, *self.data_.columns}), "fresh"
                )
                _check_content(name, value, "fresh")
            return np.arange(0), given
        if self.fresh is not None:
            wanted = [str(n) for n in self.fresh]
            for name in wanted:
                check_option(name, list(self.site_), "fresh")
            every = np.flatnonzero(np.isin(self.site_, wanted))
            # A river uses its own fresh samples when it has some.
            own = np.intersect1d(every, rows)
            return (own if len(own) else every), {}
        chosen = rows[[int(np.argmin(tracer[rows]))]]
        where = "" if self.group is None else f" of {group!r}"
        log.append(
            f"The fresh water{where} is sample "
            f"{self.site_[chosen[0]]!r}, which has the least "
            f"{self.tracer}. Give a better one with `fresh`."
        )
        suspect = (
            tracer[chosen[0]] > _SUSPECT
            if self.tracer == "chloride"
            else tracer[chosen[0]] > 0.3
        )
        if suspect:
            log.append(
                f"This sample{where} is already salty "
                f"({self.data_[self.tracer][chosen[0]]:g}"
                + (" mg/L" if self.tracer == "chloride" else " µS/cm")
                + "). If it holds sea water, all the shares are too "
                "low. Take a sample farther from the sea."
            )
        return chosen, {}

    def _fresh_tracer(self, tracer, chosen, given) -> float:
        if not given:
            return float(np.median(tracer[chosen]))
        value = given[self.tracer]
        if self.tracer == "conductivity":
            return float(salinity(value))
        return float(value)

    def _fresh_water(
        self,
        names: list[str],
        chosen: NDArray,
        given: Mapping[str, float],
        limits: Mapping[str, Mapping[int, float]],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Return the contents of the fresh water and their error."""
        if given:
            fresh = {n: float(given.get(n, np.nan)) for n in names}
        else:
            part = self.data_.loc[chosen, names]
            fresh = part.median().to_dict()
        spread = {n: self.fresh_error * v for n, v in fresh.items()}
        if len(chosen) >= 3:
            counts = part.notna().sum()
            measured = part.std(ddof=1)
            for name in names:
                if counts[name] >= 3:
                    spread[name] = float(measured[name])
        for name in names:
            # A hidden content is between zero and its limit.
            seen = [
                limits.get(name, {}).get(int(r), 0) for r in chosen
            ]
            spread[name] = max([spread[name], *np.divide(seen, 2)])
        return fresh, spread

    def _compare(
        self,
        name: str,
        rows: NDArray,
        share: NDArray,
        share_error: NDArray,
        ends: tuple[float, float, float | None] = (0.0, 0.0, None),
        limits: Mapping[int, float] | None = None,
        chosen: Sequence[int] = (),
    ) -> pd.DataFrame:
        fresh, spread, sea = ends
        sea = np.nan if sea is None else sea
        measured = (
            self.data_[name].to_numpy(dtype=float)[rows]
            if len(rows)
            else np.zeros(0)
        )
        expected = share * sea + (1 - share) * fresh
        error = np.sqrt(
            (self.error * measured) ** 2
            + (share_error * (sea - fresh)) ** 2
            + ((1 - share) * spread) ** 2
        )
        limit = np.array([(limits or {}).get(int(r), 0) for r in rows])
        hidden = limit > 0
        excess = np.where(hidden, np.nan, measured - expected)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(hidden, np.nan, measured / expected)
        result = np.full(len(rows), ON_LINE, dtype=object)
        result[excess > 2 * error] = ABOVE
        result[excess < -2 * error] = BELOW
        # Even the limit is under what the mixing brings.
        result[hidden] = HIDDEN
        result[hidden & (expected - 2 * error > limit)] = BELOW
        result[np.isin(rows, chosen)] = FRESH
        result[np.isnan(measured) | np.isnan(expected)] = UNKNOWN
        with np.errstate(divide="ignore", invalid="ignore"):
            brought = np.where(
                hidden, np.nan, 100 * share * sea / measured
            )
        return pd.DataFrame(
            {
                "site": self.site_[rows],
                "group": self.data_["group"].to_numpy()[rows],
                "substance": name,
                "sea_share": 100 * share,
                "measured": measured,
                "expected": expected,
                "excess": excess,
                "excess_meq": excess / EQUIVALENT.get(name, np.nan),
                "ratio": ratio,
                "from_sea": np.minimum(brought, 100),
                "result": result,
            }
        )

    def _describe(
        self, name: str, sea: float | None
    ) -> dict[str, Any]:
        table = self.deviations_
        table = table[table["substance"] == name]
        mixed = table[~table["result"].isin([FRESH, UNKNOWN])]
        # This does not need the content of the fresh water.
        brought = table.loc[table["result"] != FRESH, "from_sea"]
        brought = brought.median()
        origin = (
            UNKNOWN
            if np.isnan(brought)
            else _SEA_WATER
            if brought >= 80
            else _BASIN
            if brought < 20
            else _BOTH
        )
        trend, p_value = _trend(table)
        fresh = self._fresh_values[name]
        return {
            "substance": name,
            "fresh": float(fresh.mean()),
            "sea": np.nan if sea is None else sea,
            "from_sea": float(brought),
            "origin": origin,
            "samples": len(mixed),
            "above": int((mixed["result"] == ABOVE).sum()),
            "below": int((mixed["result"] == BELOW).sum()),
            "trend": trend,
            "p_value": p_value,
        }

    def _explain(self, names: list[str], log: list[str]) -> None:
        shares = self.sea_share_
        if shares.max() < 1:
            log.append(
                "No sample has 1% of sea water, so the mixing says "
                "little here."
            )
        if shares.max() > 105:
            log.append(
                "Some samples are saltier than the sea water. "
                "Evaporation, or another source of salt, is likely."
            )
        lost = [n for n in names if n not in {*SEA, *(self.sea or {})}]
        if lost:
            log.append(
                "The sea water content is not known for "
                f"{', '.join(lost)}. Give it with `sea`."
            )
        if len(self.site_) < 5:
            log.append("Fewer than 5 samples cannot show a trend.")
        self._check_sodium(log)

    def _check_sodium(self, log: list[str]) -> None:
        """A wrong sodium looks like an exchange of ions."""
        table = self.deviations_
        table = table[
            (table["substance"] == "sodium")
            & (table["sea_share"] >= 1)
            & table["ratio"].notna()
        ]
        if len(table) < 2 or table["ratio"].median() > 0.7:
            return
        ions = [n for n in EQUIVALENT if n in self.data_]
        meq = self.data_[ions] / pd.Series(EQUIVALENT)[ions]
        balance = _balance_error(meq)
        text = (
            f"Sodium is only {table['ratio'].median():.0%} of what "
            "the mixing brings. A coastal aquifer can hold a part of "
            "it, but a wrong analysis looks the same."
        )
        if np.nanmedian(np.append(balance, 0)) < -5:
            text += (
                " The cations are also too few for the anions, so "
                "ask the laboratory to check the sodium."
            )
        log.append(text)


def _check_content(name: str, value: Any, option: str) -> None:
    try:
        good = 0 <= float(value) < np.inf
    except (TypeError, ValueError):
        good = False
    if not good:
        raise ValidationError(
            f"`{option}` needs a number from zero for {name!r}, got "
            f"{value!r}."
        )


def _trend(table: pd.DataFrame) -> tuple[str, float]:
    """Say what a substance does when the sea water grows.

    The groups are not joined: two rivers may differ for another
    reason. Kendall counts the pairs of samples in the same order.
    """
    score = variance = 0.0
    alone = None
    for _, part in table.groupby("group", sort=False):
        part = part[part["measured"].notna()]
        n = len(part)
        if n < 4:
            continue
        x = part["sea_share"].to_numpy()
        # Hidden values are equal, whatever their limit.
        hidden = part["result"].eq(HIDDEN)
        y = part["measured"].mask(hidden, -np.inf).to_numpy()
        signs = np.sign(np.subtract.outer(x, x))
        higher = np.greater.outer(y, y).astype(float)
        order = higher - np.less.outer(y, y)
        score += (signs * order).sum() / 2
        ties = 0.0
        for values in (x, y):
            count = np.unique(values, return_counts=True)[1]
            ties += (count * (count - 1) * (2 * count + 5)).sum()
        variance += (n * (n - 1) * (2 * n + 5) - ties) / 18
        alone = (x, stats.rankdata(y)) if alone is None else ()
    if variance <= 0:
        return UNKNOWN, float("nan")
    if alone:
        p_value = float(stats.kendalltau(*alone).pvalue)
    else:
        z = max(abs(score) - 1, 0) / np.sqrt(variance)
        p_value = float(2 * stats.norm.sf(z))
    if np.isnan(p_value) or p_value > 0.05:
        return "no clear trend", p_value
    return ("rises" if score > 0 else "falls"), p_value
