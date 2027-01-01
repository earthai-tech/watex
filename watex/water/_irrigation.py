from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    POSITIVE,
    Interval,
    Real,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..utils.validation import check_option
from ._limits import IRRIGATION, IRRIGATION_DEPTH

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: Salt in the soil that does not reduce the harvest (dS/m), table 4
#: of Ayers and Westcot (1985).
CROPS = {
    "bean": 1.0,
    "cabbage": 1.8,
    "carrot": 1.0,
    "cotton": 7.7,
    "cowpea": 4.9,
    "cucumber": 2.5,
    "groundnut": 3.2,
    "lettuce": 1.3,
    "maize": 1.7,
    "onion": 1.2,
    "pepper": 1.5,
    "potato": 1.7,
    "rice": 3.0,
    "sorghum": 6.8,
    "soybean": 5.0,
    "spinach": 2.0,
    "sugarcane": 1.7,
    "sweet potato": 1.5,
    "tomato": 2.5,
}
#: Soil that keeps the metals: 0.2 m at 1300 kg/m3 (kg in 1 ha).
_SOIL = 0.2 * 1300 * 10_000


@register(
    "water.irrigation_plan",
    summary="Area that a water can irrigate, and what the soil keeps",
    status="stable",
    assumptions=(
        "All the metals of the water stay in the first 20 cm of the "
        "soil. The rain washes no salt."
    ),
    reference=Reference(
        authors=("Ayers, R. S.", "Westcot, D. W."),
        year=1985,
        title="Water quality for agriculture",
        journal="FAO Irrigation and Drainage Paper",
        volume="29",
        doi="",
    ),
)
@with_docs(SHARED_DOCS)
class IrrigationPlan(BaseSurveyModel):
    """Plan an irrigation: water, area, salt and metals.

    Parameters
    ----------
    flow : float
        Water for the field (m3/day).
    need : float, default=5
        Water that the crop takes, without the rain (mm/day).
    days : int, default=365
        Days of irrigation in a year.
    area : float, optional
        Area of the field (ha). By default, the largest one that the
        flow can irrigate.
    crop : str, optional
        Crop, to know the salt that it accepts: ``"maize"``,
        ``"rice"``, ``"tomato"``... See ``IrrigationPlan.crops()``.
    salt_limit : float, optional
        Your own limit for the salt in the soil (dS/m), for a crop
        that is not in the list.
    efficiency : float, default=0.7
        Part of the water that reaches the roots: about 0.6 for
        furrows, 0.75 for sprinklers and 0.9 for drips.
    soil_limits : dict, optional
        Metals that the soil can hold (mg/kg):
        ``{"arsenic": 20}``. Ask your authority. WATex then
        calculates the years to reach them.
    limits : dict, optional
        Your own limits for the water (mg/L).
    %(verbose)s

    Attributes
    ----------
    area_ : float
        Area irrigated (ha).
    enough_ : float
        Area that the flow can irrigate (ha).
    depth_ : float
        Water brought in a year (mm), losses included.
    leaching_ : float
        Part of the water that must go through the soil to wash the
        salt. 0 if the crop or the conductivity is not known.
    status_ : str
        ``"within the limits"``, ``"above a limit"`` or
        ``"too salty"`` for this crop.
    table_ : DataFrame
        One row for each metal: ``value`` in the water, usual
        ``limit``, the ``adjusted`` limit for the water you bring,
        ``status``, and ``gain``, what the soil receives in a year
        (mg/kg). With ``soil_limits``, ``years`` to reach them from a
        clean soil.

    Notes
    -----
    The leaching is ``ECw / (5 ECe - ECw)``, where ``ECw`` is the salt
    of the water and ``ECe`` the one that the crop accepts (dS/m).

    The FAO limits suppose 1000 mm of water in a year. If you bring
    more, WATex lowers them in the same proportion, as the FAO asks.
    The FAO also asks to measure the soil first.

    Examples
    --------
    >>> import watex as wx
    >>> water = {"manganese": [0.15], "EC (µS/cm)": [560]}
    >>> import pandas as pd
    >>> water = pd.DataFrame(water)
    >>> plan = wx.IrrigationPlan(100, area=2, crop="maize")
    >>> plan = plan.fit(water)
    >>> round(plan.depth_), plan.status_
    (1825, 'above a limit')
    >>> dry = wx.IrrigationPlan(100, area=2, days=150, crop="maize")
    >>> dry.fit(water).status_
    'within the limits'
    """

    _kind = "Irrigation plan"
    _results = {
        "area": "ha",
        "enough": "ha",
        "depth": "mm/year",
        "leaching": "",
        "status": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "flow": POSITIVE,
        "need": POSITIVE,
        "days": [whole_from(1, 366)],
        "area": [*POSITIVE, None],
        "crop": [str, None],
        "salt_limit": [*POSITIVE, None],
        "efficiency": [Interval(Real, 0, 1, closed="right")],
        "soil_limits": [Mapping, None],
        "limits": [Mapping, None],
    }

    def __init__(
        self,
        flow: float,
        *,
        need: float = 5.0,
        days: int = 365,
        area: float | None = None,
        crop: str | None = None,
        salt_limit: float | None = None,
        efficiency: float = 0.7,
        soil_limits: Mapping[str, float] | None = None,
        limits: Mapping[str, float] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.flow = flow
        self.need = need
        self.days = days
        self.area = area
        self.crop = crop
        self.salt_limit = salt_limit
        self.efficiency = efficiency
        self.soil_limits = soil_limits
        self.limits = limits
        self.verbose = verbose

    @staticmethod
    def crops() -> pd.Series:
        """Return the salt that each crop accepts (dS/m).

        Returns
        -------
        Series
            Salt in the soil under which the harvest is complete.

        Examples
        --------
        >>> import watex as wx
        >>> float(wx.IrrigationPlan.crops()["maize"])
        1.7
        """
        return pd.Series(CROPS, name="salt_limit")

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> IrrigationPlan:
        """Plan the irrigation with this water.

        Parameters
        ----------
        data : WaterSource, WaterQuality, DataFrame or path
            The water. With several samples, the highest value of each
            substance is taken. From a :class:`~watex.WaterSource`,
            the values to plan for are taken.
        %(columns)s
        %(sheet)s

        Returns
        -------
        IrrigationPlan
            The fitted object.
        """
        log: list[str] = []
        water = self._read(data, columns, sheet, log)
        limit = self._salt_limit(log)
        salt = water.get("conductivity", np.nan) / 1000
        self.leaching_, salty = 0.0, False
        if np.isnan(salt):
            log.append(
                "Without a conductivity, the salt is not checked."
            )
        elif limit is not None:
            least = 5 * limit - salt
            salty = least <= salt
            self.leaching_ = 1.0 if salty else float(salt / least)
        daily = self.need / self.efficiency
        if not salty:
            daily /= 1 - self.leaching_
        # 1 mm on 1 ha is 10 m3.
        self.enough_ = float(self.flow / daily / 10)
        self.area_ = float(self.area or self.enough_)
        self.depth_ = float(self.flow * self.days / (10 * self.area_))
        if self.area_ > self.enough_ * 1.001:
            log.append(
                f"The flow is enough for {self.enough_:.2g} ha, not "
                f"for {self.area_:g} ha."
            )
        self.table_ = self._metals(water)
        over = (self.table_["status"] == "above the limit").any()
        self.status_ = (
            "too salty"
            if salty
            else "above a limit"
            if over
            else "within the limits"
        )
        if self.depth_ > IRRIGATION_DEPTH:
            log.append(
                f"You bring {self.depth_:.0f} mm in a year, more "
                "than the 1000 mm of the FAO, so the limits are "
                "lowered."
            )
        missing = [
            n
            for n in ("arsenic", "cadmium", "lead", "nickel")
            if n not in water
        ]
        if missing:
            log.append(
                f"Not measured: {', '.join(missing)}. Measure them "
                "before you irrigate with the water of a mine."
            )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each metal.
        """
        self._check_fitted()
        return self.table_.copy()

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw each metal against its usual and adjusted limits.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot_source import plot_irrigation

        self._check_fitted()
        return plot_irrigation(self, ax)

    def _read(
        self,
        data: Any,
        columns: Mapping[str, str] | None,
        sheet: str | int | None,
        log: list[str],
    ) -> dict[str, float]:
        from ..io import read_water

        if hasattr(data, "design_"):
            frame = data.design_
        elif hasattr(data, "irrigation_"):
            frame = data.data_
        else:
            frame = read_water(data, columns=columns, sheet=sheet)
            log += frame.attrs["log"]
        numbers = frame.select_dtypes("number").max()
        if len(frame) > 1:
            log.append(
                f"The highest of {len(frame)} samples is taken for "
                "each substance."
            )
        return numbers.dropna().to_dict()

    def _salt_limit(self, log: list[str]) -> float | None:
        if self.salt_limit is not None:
            return float(self.salt_limit)
        if self.crop is None:
            log.append(
                "Give `crop` or `salt_limit` to plan the washing of "
                "the salt."
            )
            return None
        check_option(self.crop, CROPS, "crop")
        return CROPS[self.crop]

    def _metals(self, water: Mapping[str, float]) -> pd.DataFrame:
        limits = {**IRRIGATION, **(self.limits or {})}
        soil = dict(self.soil_limits or {})
        if any(not v > 0 for v in [*limits.values(), *soil.values()]):
            raise ValidationError("Each limit must be above 0.")
        factor = min(1.0, IRRIGATION_DEPTH / self.depth_)
        rows = []
        for name, limit in limits.items():
            if name not in water:
                continue
            value = water[name]
            # mg/L times mm is mg/m2, and 100 mg/m2 is 1 kg/ha.
            gain = value * self.depth_ * 10_000 / _SOIL
            row = {
                "substance": name,
                "value": value,
                "limit": limit,
                "adjusted": limit * factor,
                "status": "above the limit"
                if value > limit * factor
                else "within the limit",
                "gain": gain,
            }
            if soil:
                most = soil.get(name, np.nan)
                row["years"] = most / gain if gain else np.inf
            rows.append(row)
        names = [
            "substance",
            "value",
            "limit",
            "adjusted",
            "status",
            "gain",
            *(["years"] if soil else []),
        ]
        return pd.DataFrame(rows, columns=names)
