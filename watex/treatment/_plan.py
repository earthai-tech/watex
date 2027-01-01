from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import ArrayLike
from ..base import BaseSurveyModel
from ..compat.sklearn import NOT_NEGATIVE, POSITIVE, StrOptions
from ..decorators import with_docs
from ..exceptions import ValidationError

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Alkalinity used by 1 mg of product (mg CaCO3), from the equations:
# three HCO3- for each Al or Fe, and 50 mg of CaCO3 for each meq.
PRODUCTS = {
    "alum": 300 / 594.4,  # Al2(SO4)3, 14 H2O
    "ferric chloride": 150 / 162.2,  # FeCl3
    "ferric sulfate": 300 / 399.9,  # Fe2(SO4)3
    "other": np.nan,
}
#: Hydrated lime that gives back 1 mg/L of alkalinity (mg/L).
_LIME = 74.1 / 100.1


@register(
    "treatment.dose_plan",
    summary="Product, pump, stock and cost of a dose",
    status="stable",
    assumptions=(
        "The dose and the product have the same meaning: both as the "
        "pure salt, or both as it is sold. The coagulant is the only "
        "product that uses the alkalinity."
    ),
)
@with_docs(SHARED_DOCS)
class DosePlan(BaseSurveyModel):
    """Turn a dose into kilograms, a pump setting and a cost.

    It also checks that the water has enough alkalinity. Without it,
    the pH falls and the flocs do not form.

    Parameters
    ----------
    product : {"alum", "ferric chloride", "ferric sulfate", "other"}, \
default="alum"
        Pure product that the dose counts. Alum is the salt with 14
        molecules of water. With ``"other"``, such as polyaluminium
        chloride, the alkalinity is not checked.
    solution : float, optional
        Product in the tank of the pump (g/L), to set the pump.
    stock : float, optional
        Product in the store (kg), to know how long it lasts.
    price : float, optional
        Price of 1 kg of product, in your money.
    keep_alkalinity : float, default=20.0
        Alkalinity that must stay in the water (mg/L CaCO3).
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each dose: ``kg_per_hour``, and if they can be
        known ``pump`` (L/h), ``cost_per_m3``, ``alkalinity_left``
        and ``lime`` (mg/L of hydrated lime to add).
    per_day_ : float
        Usual use of product (kg/day).
    stock_days_ : float
        Days that the stock lasts at the usual use, or NaN.
    stock_days_worst_ : float
        The same at the highest use of the table, as in a long flood.
    cost_per_m3_ : float
        Mean cost of the product for 1 m3 of water, or NaN.

    Examples
    --------
    >>> import watex as wx
    >>> plan = wx.DosePlan(solution=100, stock=2000)
    >>> plan = plan.fit([20, 60], flow=200, alkalinity=[50, 35])
    >>> table = plan.to_frame().drop(columns="flow")
    >>> print(table.round(1).to_string())
       dose  kg_per_hour   pump  alkalinity_left  lime
    0  20.0          4.0   40.0             39.9   0.0
    1  60.0         12.0  120.0              4.7  11.3
    """

    _kind = "Dose plan"
    _results = {
        "per_day": "kg/day",
        "stock_days": "days",
        "stock_days_worst": "days",
        "cost_per_m3": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "product": [StrOptions(set(PRODUCTS))],
        "solution": [*POSITIVE, None],
        "stock": [*NOT_NEGATIVE, None],
        "price": [*NOT_NEGATIVE, None],
        "keep_alkalinity": NOT_NEGATIVE,
    }

    def __init__(
        self,
        product: str = "alum",
        *,
        solution: float | None = None,
        stock: float | None = None,
        price: float | None = None,
        keep_alkalinity: float = 20.0,
        verbose: int | bool | None = None,
    ) -> None:
        self.product = product
        self.solution = solution
        self.stock = stock
        self.price = price
        self.keep_alkalinity = keep_alkalinity
        self.verbose = verbose

    def fit(
        self,
        dose: Any,
        *,
        flow: ArrayLike,
        alkalinity: ArrayLike | None = None,
    ) -> DosePlan:
        """Calculate the plan.

        Parameters
        ----------
        dose : array-like or DataFrame
            Doses (mg/L), or the table of :meth:`DoseAdvisor.advise`.
        flow : float or array-like
            Raw water that enters the plant (m3/h).
        alkalinity : float or array-like, optional
            Alkalinity of the raw water (mg/L CaCO3).

        Returns
        -------
        DosePlan
            The fitted object.
        """
        log: list[str] = []
        date = None
        if isinstance(dose, pd.DataFrame):
            if "dose" not in dose:
                raise ValidationError(
                    "The table has no column `dose`."
                )
            date, dose = dose.get("date"), dose["dose"]
        index = dose.index if isinstance(dose, pd.Series) else None
        dose = np.atleast_1d(np.asarray(dose, dtype=float))
        flow = _same(flow, dose, "flow")
        if (dose < 0).any() or (flow < 0).any():
            raise ValidationError(
                "The doses and the flows cannot be negative."
            )
        # mg/L is g/m3, so the product with m3/h is in g/h.
        use = dose * flow / 1000
        table = pd.DataFrame(
            {"dose": dose, "flow": flow, "kg_per_hour": use},
            index=index,
        )
        if date is not None:
            table.insert(0, "date", date)
        if self.solution is not None:
            table["pump"] = 1000 * use / self.solution
        if self.price is not None:
            table["cost_per_m3"] = dose * self.price / 1000
        if alkalinity is not None:
            water = _same(alkalinity, dose, "alkalinity")
            self._check_water(table, water, log)
        missing = int(np.isnan(use).sum())
        if missing == len(use):
            raise ValidationError("There is no dose with its flow.")
        if missing:
            log.append(
                f"{missing} row(s) without a dose or a flow count "
                "for nothing in the totals."
            )
        self.table_ = table
        self.per_day_ = float(24 * np.nanmean(use))
        worst = float(24 * np.nanmax(use))
        self.stock_days_ = self._last(self.per_day_)
        self.stock_days_worst_ = self._last(worst)
        self.cost_per_m3_ = np.nan
        treated = np.nansum(np.where(np.isnan(use), np.nan, flow))
        if self.price is not None and treated > 0:
            self.cost_per_m3_ = float(
                np.nansum(use) * self.price / treated
            )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each dose.
        """
        self._check_fitted()
        return self.table_.copy()

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw what is left of the stock, at both uses.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_stock

        self._check_fitted()
        if self.stock is None or not np.isfinite(self.stock_days_):
            raise ValidationError(
                "Give the `stock` in kg to draw how long it lasts."
            )
        return plot_stock(self, ax)

    def _last(self, use: float) -> float:
        if self.stock is None or use <= 0:
            return np.nan
        return self.stock / use

    def _check_water(
        self, table: pd.DataFrame, water: Any, log: list[str]
    ) -> None:
        factor = PRODUCTS[self.product]
        if np.isnan(factor):
            log.append(
                "The alkalinity was not checked: ask the seller how "
                "much this product uses."
            )
            return
        left = water - factor * table["dose"].to_numpy()
        table["alkalinity_left"] = left
        lack = np.maximum(self.keep_alkalinity - left, 0)
        table["lime"] = _LIME * lack
        short = int((lack > 0).sum())
        if short:
            log.append(
                f"In {short} row(s), less than "
                f"{self.keep_alkalinity:g} mg/L of alkalinity stays, "
                "so the pH can fall. Measure it in a jar test with "
                f"up to {np.nanmax(table['lime']):.0f} mg/L of "
                "hydrated lime."
            )


def _same(values: Any, dose: Any, name: str) -> Any:
    """Return one value for each dose."""
    values = np.asarray(values, dtype=float)
    if values.ndim and values.shape != dose.shape:
        raise ValidationError(
            f"`{name}` has {values.size} value(s) for {dose.size} "
            "dose(s). Give one value, or one for each dose."
        )
    return np.broadcast_to(values, dose.shape).copy()
