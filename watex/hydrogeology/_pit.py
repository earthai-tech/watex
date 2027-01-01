from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    NOT_NEGATIVE,
    POSITIVE,
    SEED,
    SHARE,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import ValidationError

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_DAY = 86400.0
_YEAR = 365.25 * _DAY
_WAYS = ("array-like", *POSITIVE)


@register(
    "hydrogeology.pit_inflow",
    summary="Groundwater that enters an open pit",
    status="experimental",
    assumptions=(
        "The pit is round and has reached a steady state. The ground "
        "is the same on all sides, and no river feeds the pit."
    ),
    reference=Reference(
        authors=("Marinelli, Fred", "Niccoli, Walter L."),
        year=2000,
        title=(
            "Simple analytical equations for estimating ground water "
            "inflow to a mine pit"
        ),
        journal="Ground Water",
        volume="38",
        pages="311-314",
        doi="10.1111/j.1745-6584.2000.tb00342.x",
    ),
)
@with_docs(SHARED_DOCS)
class PitInflow(BaseSurveyModel):
    """Estimate the water that a mine must pump out of its pit.

    Water enters through the walls, fed by the rain that reaches the
    water table around the pit, and through the floor. The rain on the
    pit itself is added.

    Parameters
    ----------
    radius : float
        Radius of the pit, at its floor (m). For another shape of area
        ``A``, take ``sqrt(A / pi)``.
    depth : float
        Depth of the floor below the natural water table (m).
    conductivity : float or (low, high)
        Hydraulic conductivity of the ground (m/s). With a range, the
        result is a range too.
    recharge : float
        Rain that reaches the water table (mm/year).
    floor_conductivity : float, optional
        Conductivity of the rock under the floor (m/s). By default,
        the same as the walls. Use 0 for a tight rock.
    anisotropy : float, default=1
        Horizontal conductivity over the vertical one, under the
        floor.
    water_in_pit : float, default=0
        Depth of the water kept in the pit (m).
    rain : float, default=0
        Rain on the pit (mm/year).
    runoff : float, default=1
        Part of this rain that must be pumped, from 0 to 1.
    draws : int, default=2000
        Number of conductivities drawn in the range.
    random_state : int or None, default=0
        Fix it to get the same result at each run.
    %(verbose)s

    Attributes
    ----------
    flow_ : float
        Usual flow to pump (m3/day): the middle of the draws.
    low_, high_ : float
        Range that holds 90 percent of the draws (m3/day).
    walls_, floor_, rain_ : float
        Parts of the flow, for ``conductivity_`` (m3/day).
    reach_ : float
        Distance from the center at which the water table is not
        changed (m), for ``conductivity_``.
    conductivity_ : float
        Conductivity used: the value, the middle of the range, or the
        one found from the flow that you measured (m/s).
    draws_ : DataFrame
        ``conductivity``, ``flow`` and ``reach`` of each draw.

    Notes
    -----
    The distance :math:`r_0` solves

    .. math::

        h_0^2 = h_p^2 + \\frac{W}{K} \\left[ r_0^2
        \\ln \\frac{r_0}{r_p} - \\frac{r_0^2 - r_p^2}{2} \\right]

    and the walls give :math:`\\pi W (r_0^2 - r_p^2)`. The floor
    gives :math:`4 r_p K_2 (h_0 - d) / m`, with :math:`m` the square
    root of the anisotropy.

    Examples
    --------
    >>> import watex as wx
    >>> pit = wx.PitInflow(
    ...     radius=150, depth=50, conductivity=1e-6, recharge=100,
    ...     floor_conductivity=0,
    ... ).fit()
    >>> round(pit.flow_), round(pit.reach_)
    (545, 810)
    """

    _kind = "Water entering a pit"
    _results = {
        "flow": "m3/day",
        "low": "m3/day",
        "high": "m3/day",
        "walls": "m3/day",
        "floor": "m3/day",
        "rain": "m3/day",
        "reach": "m",
        "conductivity": "m/s",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "radius": POSITIVE,
        "depth": POSITIVE,
        "conductivity": [*_WAYS],
        "recharge": POSITIVE,
        "floor_conductivity": [*NOT_NEGATIVE, None],
        "anisotropy": POSITIVE,
        "water_in_pit": NOT_NEGATIVE,
        "rain": NOT_NEGATIVE,
        "runoff": SHARE,
        "draws": [whole_from(100)],
        "random_state": SEED,
    }

    def __init__(
        self,
        radius: float,
        depth: float,
        conductivity: float | Sequence[float],
        recharge: float,
        *,
        floor_conductivity: float | None = None,
        anisotropy: float = 1.0,
        water_in_pit: float = 0.0,
        rain: float = 0.0,
        runoff: float = 1.0,
        draws: int = 2000,
        random_state: int | None = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.radius = radius
        self.depth = depth
        self.conductivity = conductivity
        self.recharge = recharge
        self.floor_conductivity = floor_conductivity
        self.anisotropy = anisotropy
        self.water_in_pit = water_in_pit
        self.rain = rain
        self.runoff = runoff
        self.draws = draws
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, flow: float | None = None) -> PitInflow:
        """Calculate the flow, or find the conductivity from it.

        Parameters
        ----------
        flow : float, optional
            Mean flow that the mine pumps today (m3/day). WATex then
            finds the conductivity that gives it. Change ``depth``
            after that, with this conductivity, to predict a deeper
            pit.

        Returns
        -------
        PitInflow
            The fitted object.
        """
        if self.water_in_pit >= self.depth:
            raise ValidationError(
                "`water_in_pit` must be less than `depth`, else no "
                "groundwater enters."
            )
        ends = np.atleast_1d(np.asarray(self.conductivity, float))
        if len(ends) > 2 or not (ends > 0).all() or ends[0] > ends[-1]:
            raise ValidationError(
                "`conductivity` is a number above 0, or a range "
                f"(low, high). Got {self.conductivity!r}."
            )
        log: list[str] = []
        middle = float(np.sqrt(ends[0] * ends[-1]))
        area = np.pi * self.radius**2
        self.rain_ = float(
            self.rain / 1000 * area * self.runoff / 365.25
        )
        if flow is None:
            random = np.random.default_rng(self.random_state)
            all_k = np.exp(
                random.uniform(*np.log(ends[[0, -1]]), self.draws)
            )
            self.conductivity_ = middle
        else:
            self.conductivity_ = self._calibrate(flow)
            all_k = np.array([self.conductivity_])
            log.append(
                "The conductivity comes from your measured flow. One "
                "flow gives no range."
            )
            if not ends[0] / 3 <= self.conductivity_ <= ends[-1] * 3:
                log.append(
                    f"It is {self.conductivity_:.2g} m/s, far from "
                    "the one you gave. Check the flow, the depth and "
                    "the recharge."
                )
        walls, floor, reach = self._flows(all_k)
        total = walls + floor + self.rain_
        self.draws_ = pd.DataFrame(
            {"conductivity": all_k, "flow": total, "reach": reach}
        )
        self.low_, self.flow_, self.high_ = (
            float(q) for q in np.quantile(total, [0.05, 0.5, 0.95])
        )
        one = self._flows(np.array([self.conductivity_]))
        self.walls_, self.floor_, self.reach_ = (
            float(v[0]) for v in one
        )
        if len(ends) == 1 and flow is None:
            log.append(
                "With one conductivity there is no range. A "
                "conductivity is rarely known better than 3 times: "
                "give (low, high)."
            )
        return self._finish(log)

    def drawdown(self, distance: Any) -> Any:
        """Return how much the water table falls around the pit.

        Parameters
        ----------
        distance : float or array-like
            Distance from the center of the pit (m), such as that of
            the wells of a village.

        Returns
        -------
        float or ndarray
            Drawdown (m), for ``conductivity_``. It is 0 beyond
            ``reach_``.

        Examples
        --------
        >>> import watex as wx
        >>> pit = wx.PitInflow(150, 50, 1e-6, 100).fit()
        >>> pit.drawdown([150, 400, 900]).round(1).tolist()
        [50.0, 7.3, 0.0]
        """
        self._check_fitted()
        r = np.asarray(distance, dtype=float)
        if not (r >= self.radius).all():
            raise ValidationError(
                "`distance` starts from the center, so it is at "
                f"least the radius ({self.radius:g} m)."
            )
        r = np.minimum(r, self.reach_)
        ratio = self.recharge / 1000 / _YEAR / self.conductivity_
        rise = ratio * (
            self.reach_**2 * np.log(r / self.radius)
            - (r**2 - self.radius**2) / 2
        )
        height = np.sqrt(self.water_in_pit**2 + rise)
        out = np.maximum(self.depth - height, 0.0)
        return float(out) if out.ndim == 0 else out

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the water table around the pit.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot_pit import plot_pit

        self._check_fitted()
        return plot_pit(self, ax)

    def _flows(self, k: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """Return the walls, the floor (m3/day) and the reach (m)."""
        rate = self.recharge / 1000 / _YEAR
        rp = self.radius
        wanted = k * (self.depth**2 - self.water_in_pit**2)
        wanted = wanted / (rate * rp**2)
        # Halve the interval of log(r0 / rp), where the left side of
        # the equation always grows.
        low, high = np.zeros_like(k), np.full_like(k, 20.0)
        for _ in range(60):
            u = (low + high) / 2
            x2 = np.exp(2 * u)
            over = x2 * u - (x2 - 1) / 2 > wanted
            low, high = np.where(over, low, u), np.where(over, u, high)
        reach = rp * np.exp((low + high) / 2)
        walls = rate * np.pi * (reach**2 - rp**2) * _DAY
        ratio = 1.0
        if self.floor_conductivity is not None:
            ends = np.atleast_1d(np.asarray(self.conductivity, float))
            ratio = self.floor_conductivity / np.sqrt(
                ends[0] * ends[-1]
            )
        floor = (
            4
            * rp
            * k
            * ratio
            / np.sqrt(self.anisotropy)
            * (self.depth - self.water_in_pit)
            * _DAY
        )
        return walls, floor, reach

    def _calibrate(self, flow: float) -> float:
        """Return the conductivity that gives a flow (m3/day)."""
        if not (np.isfinite(flow) and flow > self.rain_):
            raise ValidationError(
                "`flow` must be more than the rain on the pit "
                f"({self.rain_:.0f} m3/day), got {flow!r}."
            )
        low, high = np.log(1e-12), np.log(1.0)
        for _ in range(80):
            middle = (low + high) / 2
            walls, floor, _ = self._flows(np.exp(np.array([middle])))
            if walls[0] + floor[0] + self.rain_ > flow:
                high = middle
            else:
                low = middle
        return float(np.exp((low + high) / 2))
