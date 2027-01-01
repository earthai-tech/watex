from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    FRACTION,
    POSITIVE,
    SEED,
    Interval,
    Real,
    StrOptions,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..io._table import read_table

if TYPE_CHECKING:
    from matplotlib.axes import Axes

KINDS = ("income", "cost", "investment")
UNITS = ("m3", "station")


@register(
    "supply.service_cost",
    summary="Price of a cubic metre, and flow to cover the costs",
    status="stable",
    assumptions=(
        "Each year is the same. The lines vary without a link "
        "between them."
    ),
)
@with_docs(SHARED_DOCS)
class ServiceCost(BaseSurveyModel):
    """Find if a water service covers its costs, and from which flow.

    The plan of a service often supposes that it always works at full
    capacity. This method also shows what happens when the flow and
    the costs change.

    Parameters
    ----------
    capacity : float
        Water that the plant can treat (m3/day).
    load : float or (low, usual, high), default=1.0
        Part of the capacity that is really used, from 0 to 1.
    rate : float, optional
        Interest of the loan for the investments, such as 0.08. By
        default, there is none.
    draws : int, default=10000
        Number of random years.
    unit : {"m3", "station"}, default="m3"
        What the service sells or runs. With ``"station"``,
        ``capacity`` is the number of stations, and an amount with the
        basis ``station`` is for one station and one month.
    random_state : int or None, default=0
        Fix it to get the same result at each run.
    %(verbose)s

    Attributes
    ----------
    result_ : float
        Income less the costs in a usual year, in your currency.
    low_, high_ : float
        Range that holds 90 percent of the draws.
    loss_chance_ : float
        Part of the draws that lose money. NaN if no line and no
        ``load`` has a range.
    cost_ : float
        Cost of a cubic metre in a usual year, or of a station for a
        month.
    break_even_ : float
        Flow that covers the costs (m3/day). Infinite if each cubic
        metre loses money.
    table_ : DataFrame
        The lines, with what each one makes in a usual year
        (``yearly``).
    effects_ : DataFrame
        For each line with a range, the result at its ``low`` and at
        its ``high``, the others being usual. The largest effect is
        first.
    draws_ : ndarray
        The result of each random year.

    Notes
    -----
    A value with a range is drawn from a triangle between ``low`` and
    ``high``, with its top at the usual value. The ranges are yours:
    the chance of a loss is worth what they are worth.

    An investment is divided by its life, or paid in equal parts with
    ``rate``.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> lines = pd.DataFrame(
    ...     [
    ...         ("sales", "income", "m3", 500, None, None, None),
    ...         ("chemicals", "cost", "m3", 200, 150, 260, None),
    ...         ("staff", "cost", "year", 30e6, None, None, None),
    ...         ("plant", "investment", "", 100e6, 90e6, 130e6, 10),
    ...     ],
    ...     columns=["name", "kind", "basis", "amount", "low",
    ...              "high", "life"],
    ... )
    >>> cost = wx.ServiceCost(500, load=(0.6, 0.8, 1)).fit(lines)
    >>> round(cost.break_even_, 1), round(cost.cost_)
    (365.3, 474)
    """

    _kind = "Cost of a water service"
    _results = {
        "result": "per year",
        "low": "per year",
        "high": "per year",
        "loss_chance": "",
        "cost": "per m3",
        "break_even": "m3/day",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "capacity": POSITIVE,
        "load": ["array-like", Interval(Real, 0, 1, closed="right")],
        "rate": [*FRACTION, None],
        "draws": [whole_from(100)],
        "unit": [StrOptions(UNITS)],
        "random_state": SEED,
    }

    def __init__(
        self,
        capacity: float,
        *,
        load: float | Sequence[float] = 1.0,
        rate: float | None = None,
        draws: int = 10_000,
        unit: str = "m3",
        random_state: int | None = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.capacity = capacity
        self.load = load
        self.rate = rate
        self.draws = draws
        self.unit = unit
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        lines: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> ServiceCost:
        """Calculate the cost of the service.

        Parameters
        ----------
        lines : DataFrame, dict or path
            One row for each income or cost, with these columns:

            - ``name``, such as ``chemicals``;
            - ``kind``: ``income``, ``cost`` or ``investment``;
            - ``basis``: ``m3`` if the amount is for a cubic metre,
              ``station`` for a station and a month, ``year`` if it
              is for a year. An investment needs none;
            - ``amount``, the usual value;
            - ``low`` and ``high``, its range, if you have one;
            - ``share``, the part of the water that the line is
              about, such as 0.1 for the water that is sold in
              bottles. It is 1 if empty;
            - ``life`` of an investment, in years.
        %(columns)s
        %(sheet)s

        Returns
        -------
        ServiceCost
            The fitted object.
        """
        raw, log = read_table(lines, sheet=sheet)
        if columns:
            raw = raw.rename(
                columns={
                    theirs: ours for ours, theirs in columns.items()
                }
            )
        table = self._read_lines(raw)
        load = self._read_load()
        # What one unit of each line adds to a year, for a cubic
        # metre and for a fixed amount.
        sign = np.where(table["kind"] == "income", 1.0, -1.0)
        by_m3 = (table["basis"] == self.unit).to_numpy()
        per_m3 = sign * table["share"] * by_m3
        fixed = sign * ~by_m3 * self._yearly(table)
        self._weights = (per_m3.to_numpy(), np.asarray(fixed))
        usual = table["amount"].to_numpy()
        volume = self._times * self.capacity * load[1]

        self.result_ = float(self._result(usual, load[1]))
        table["yearly"] = usual * (
            self._weights[0] * volume + self._weights[1]
        )
        self.table_ = table
        costs = -table["yearly"][table["kind"] != "income"].sum()
        self.cost_ = float(costs / volume)
        margin = float(usual @ self._weights[0])
        needed = -float(usual @ self._weights[1])
        self.break_even_ = (
            max(needed, 0.0) / margin / self._times
            if margin > 0
            else np.inf
        )
        self._vary(table, load)
        if margin <= 0:
            log.append(
                "Each cubic metre costs more than it brings, so no "
                "flow covers the costs."
                if self.unit == "m3"
                else "Each station costs more than it brings, so no "
                "number of them covers the costs."
            )
        elif self.break_even_ > self.capacity:
            log.append(
                "The flow that covers the costs is above the "
                "capacity of the plant."
                if self.unit == "m3"
                else "More stations are needed to cover the costs."
            )
        if np.isnan(self.loss_chance_):
            log.append(
                "No value has a range, so the chance of a loss is "
                "not known. Add `low` and `high`, or a range of "
                "`load`."
            )
        if self.unit == "station":
            self._results = self._results | {
                "cost": "per station and month",
                "break_even": "stations",
            }
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each line.
        """
        self._check_fitted()
        return self.table_.copy()

    def price(self, name: str, *, chance: float = 0.1) -> float:
        """Return the amount of an income that avoids a loss.

        Parameters
        ----------
        name : str
            Name of the income to change, such as ``"sales"``.
        chance : float, default=0.1
            Chance of a loss that you accept.

        Returns
        -------
        float
            The amount, for a cubic metre or for a year as in its
            line.

        Examples
        --------
        >>> import pandas as pd
        >>> import watex as wx
        >>> lines = {
        ...     "name": ["sales", "all costs"],
        ...     "kind": ["income", "cost"],
        ...     "basis": ["m3", "year"],
        ...     "amount": [400, 36.5e6],
        ... }
        >>> cost = wx.ServiceCost(200, load=(0.5, 0.75, 1))
        >>> cost = cost.fit(pd.DataFrame(lines))
        >>> round(cost.price("sales"))
        820
        """
        self._check_fitted()
        income = self.table_[self.table_["kind"] == "income"]
        if name not in set(income["name"]):
            raise ValidationError(
                f"{name!r} is not an income of your table. It has "
                f"{', '.join(income['name'])}."
            )
        if not 0 < chance < 1:
            raise ValidationError(
                f"`chance` is between 0 and 1, got {chance!r}."
            )
        row = int(np.flatnonzero(self.table_["name"] == name)[0])
        amounts, loads = self._years
        others = amounts.copy()
        others[:, row] = 0.0
        volume = self._times * self.capacity * loads
        weight = self._weights[0][row] * volume + self._weights[1][row]
        needed = -self._result(others, loads) / weight
        return float(max(np.quantile(needed, 1 - chance), 0.0))

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the result against the flow, with its range.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot_cost import plot_cost

        self._check_fitted()
        return plot_cost(self, ax)

    @with_docs(SHARED_DOCS)
    def plot_effects(self, *, ax: Axes | None = None) -> Axes:
        """Draw what changes the result the most.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot_cost import plot_effects

        self._check_fitted()
        return plot_effects(self, ax)

    @property
    def _times(self) -> int:
        """Days or months of a year."""
        return 365 if self.unit == "m3" else 12

    def _result(self, amounts: NDArray, load: Any) -> Any:
        per_m3, fixed = self._weights
        volume = self._times * self.capacity * load
        return (amounts @ per_m3) * volume + amounts @ fixed

    def _vary(self, table: pd.DataFrame, load: list[float]) -> None:
        """Draw the years, and change each value alone."""
        usual = table["amount"].to_numpy()
        random = np.random.default_rng(self.random_state)
        amounts = np.column_stack(
            [
                _triangle(random, low, top, high, self.draws)
                for low, top, high in zip(
                    table["low"], usual, table["high"], strict=True
                )
            ]
        )
        loads = _triangle(random, *load, self.draws)
        self._years = amounts, loads
        self.draws_ = self._result(amounts, loads)
        self.low_, self.high_ = (
            float(q) for q in np.quantile(self.draws_, [0.05, 0.95])
        )
        rows = []
        for i, line in enumerate(table.itertuples()):
            if line.low < line.high:
                ends = []
                for value in (line.low, line.high):
                    changed = usual.copy()
                    changed[i] = value
                    ends.append(float(self._result(changed, load[1])))
                rows.append((line.name, *ends))
        if load[0] < load[2]:
            ends = [
                float(self._result(usual, load[i])) for i in (0, 2)
            ]
            rows.append(("load of the plant", *ends))
        effects = pd.DataFrame(rows, columns=["name", "low", "high"])
        size = (effects["high"] - effects["low"]).abs()
        self.effects_ = effects.loc[
            size.sort_values(ascending=False, kind="stable").index
        ].reset_index(drop=True)
        self.loss_chance_ = (
            float((self.draws_ < 0).mean()) if rows else np.nan
        )

    def _yearly(self, table: pd.DataFrame) -> NDArray:
        """Return the part of each amount that is paid in a year."""
        life = table["life"].to_numpy(dtype=float)
        part = np.ones(len(table))
        bought = (table["kind"] == "investment").to_numpy()
        if self.rate is None:
            part[bought] = 1 / life[bought]
        else:
            grown = (1 + self.rate) ** -life[bought]
            part[bought] = self.rate / (1 - grown)
        return part

    def _read_load(self) -> list[float]:
        ends = np.atleast_1d(np.asarray(self.load, dtype=float))
        if len(ends) == 1:
            ends = np.repeat(ends, 3)
        good = len(ends) == 3 and (np.diff(ends) >= 0).all()
        if not good or not (0 < ends[0] and ends[-1] <= 1):
            raise ValidationError(
                "`load` is a part from 0 to 1, or (low, usual, "
                f"high). Got {self.load!r}."
            )
        return [float(v) for v in ends]

    def _read_lines(self, raw: pd.DataFrame) -> pd.DataFrame:
        raw = raw.rename(columns=lambda c: str(c).strip().lower())
        absent = [
            n for n in ("name", "kind", "amount") if n not in raw
        ]
        if absent:
            raise SurveyError(
                f"Your table has no column {', '.join(absent)}. "
                "Name them with `columns`."
            )
        out = pd.DataFrame({"name": raw["name"].astype(str)})
        for name, known in (
            ("kind", KINDS),
            ("basis", (self.unit, "year")),
        ):
            words = raw.get(name, pd.Series("", index=raw.index))
            words = (
                words.fillna("").astype(str).str.strip().str.lower()
            )
            if name == "basis":
                words = words.replace("m³", "m3")
                words = words.mask(out["kind"] == "investment", "year")
            wrong = ~words.isin(known)
            if wrong.any():
                line = out["name"][wrong].iloc[0]
                raise SurveyError(
                    f"The {name} of {line!r} is "
                    f"{words[wrong].iloc[0]!r}. It can be "
                    f"{' or '.join(known)}."
                )
            out[name] = words
        for name in ("amount", "low", "high", "share", "life"):
            values = raw.get(name, pd.Series(np.nan, index=raw.index))
            out[name] = pd.to_numeric(values, errors="coerce")
        out["low"] = out["low"].fillna(out["amount"])
        out["high"] = out["high"].fillna(out["amount"])
        out["share"] = out["share"].fillna(1.0)
        for wrong, why in (
            (~(out["amount"] >= 0), "needs an amount, from 0 up"),
            (
                ~(
                    (out["low"] <= out["amount"])
                    & (out["amount"] <= out["high"])
                    & (out["low"] >= 0)
                ),
                "needs low, amount and high in this order",
            ),
            (~out["share"].between(0, 1), "needs a share from 0 to 1"),
            (
                (out["kind"] == "investment") & ~(out["life"] > 0),
                "needs a life, in years",
            ),
        ):
            if wrong.any():
                line = out["name"][wrong].iloc[0]
                raise SurveyError(f"The line {line!r} {why}.")
        return out.reset_index(drop=True)


def _triangle(
    random: np.random.Generator,
    low: float,
    top: float,
    high: float,
    size: int,
) -> NDArray:
    if low == high:
        return np.full(size, float(top))
    return random.triangular(low, top, high, size)
