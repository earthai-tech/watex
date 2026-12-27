"""Where to put the crusher, the stocks and the camp of a quarry."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy import ndimage

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    NOT_NEGATIVE,
    POSITIVE,
    SEED,
    check_params,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ._around import _SURE, OTHERS, BlastSurroundings, write_marks
from ._relief import Ground, find_height, find_slope, read_ground
from ._shapes import measure_ground, read_corners
from ._zones import _PEOPLE_USUAL, BlastZones

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: What each part of the plant needs, in the order of the choice. The
#: distances are from its border (m), and the slope is in %.
NEEDS: dict[str, dict[str, float]] = {
    "crusher": {
        "surface": 10_000.0,
        "slope": 10.0,
        # Separation distance guideline of EPA Victoria, 2025, for a
        # quarry that crushes.
        "house_distance": 500.0,
    },
    "stocks": {
        "surface": 20_000.0,
        "slope": 8.0,
        "house_distance": 500.0,
    },
    "camp": {
        "surface": 5_000.0,
        "slope": 12.0,
        "house_distance": 0.0,
    },
}
#: How much each reason counts. ``haul`` is the way of the trucks,
#: from the quarry to the crusher or from the crusher to the stocks.
WEIGHTS: dict[str, dict[str, float]] = {
    "crusher": {"haul": 3, "road": 1, "slope": 2, "houses": 2},
    "stocks": {"haul": 3, "road": 2, "slope": 2, "houses": 1},
    "camp": {"haul": 1, "road": 2, "slope": 1, "dust": 2},
}
_WORDS = {
    "haul": "short way",
    "road": "near the road",
    "slope": "flat",
    "houses": "few houses near",
    "dust": "little dust",
}
_SMOOTH = 45.0  # m, the free relief has bumps that do not exist
_VALLEY = 250_000.0  # m2 that send their water to one place
_BRIDGE = 2000.0  # m of road that cost as much as a bridge
_CLEAR = 15.0  # m between the plant and a road, a line or a house
_BEST = 0.05  # part of the ground that is among the best
_STEADY = 20.0  # how little the weights change between the draws
_DUST = 1000.0  # m
_SITES = ["part", "place", "easting", "northing", "elevation"]
_SITES += ["side", "slope", "quarry_distance", "house_distance"]
_SITES += ["haul", "road_distance", "above_valley", "chance", "why"]
_ROAD = ["part", "easting", "northing", "elevation"]
_ROAD += ["distance", "grade"]


@register(
    "blasting.plant",
    summary="Places for the crusher, the stocks, the camp, the road",
    status="experimental",
    assumptions=(
        "The free relief and the map are close to the ground, and the "
        "owners of the land agree."
    ),
)
@with_docs(SHARED_DOCS)
class PlantSites(BaseSurveyModel):
    """Propose places for the plant of a quarry, and its road.

    WATex takes away the ground that is forbidden: close to the
    quarry, to the houses or to the water, too steep, or in a valley.
    It compares what stays, then changes the weights and the slopes
    many times. The good places are those that stay among the best.

    Parameters
    ----------
    needs : dict, optional
        What you change for ``"crusher"``, ``"stocks"`` or ``"camp"``:
        ``surface`` (m2), highest ``slope`` (%%) and ``house_distance``
        (m). For example ``{"stocks": {"surface": 40000}}``. A part
        set to None is not placed.
    weights : dict, optional
        How much each reason counts, in the same way. ``haul`` and
        ``road`` count for each km, ``slope`` for the highest slope,
        and ``houses``, or ``dust`` for the camp, for the worst place.
    wind_from : float or sequence of float, optional
        Where the main winds come from (degrees from the north, to the
        east). The dust then counts three times more on the other
        side.
    max_grade : float, default=10.0
        Highest slope of the road of the trucks (%%).
    flood_height : float, default=3.0
        Lowest height over the nearest valley (m).
    slope_error : float, default=2.0
        Usual error of a slope of the relief (%%). For a survey of the
        site, give less.
    draws : int, default=200
        How many times the weights and the slopes change.
    %(random_state)s
    %(verbose)s

    Attributes
    ----------
    sites_ : DataFrame
        The places, the best first for each ``part`` of the plant:
        its centre, ``elevation`` (m), ``side`` (m), ``slope`` (%%),
        ``quarry_distance`` and ``house_distance`` (m), ``haul`` (m),
        the length of the way of the trucks, ``road_distance`` (m),
        ``above_valley`` (m), ``chance``, the part of the draws where
        it is among the best, and ``why``.
    road_ : DataFrame
        The way from the quarry to the first crusher, then to the
        public road: ``part``, ``easting``, ``northing``,
        ``elevation``, ``distance`` (m) and ``grade`` (%%).
    allowed_ : dict
        For each part, the share of the ground that is allowed.
    distances_ : dict
        The distances from the quarry that were used (m).
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    load_relief : Read the elevation of the ground from a free map.
    BlastSurroundings : Houses, roads and water around the quarry.
    BlastZones : Zones to empty before a blast.

    Notes
    -----
    The surfaces, the slopes and the weights are usual choices, not
    rules. Write those of your company. The stocks and the camp are
    chosen for the first place of the crusher.

    This tool says where to go and look. The soil, the owners, the
    fields and the sacred places are not on the maps.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> quarry = [(0, 0), (200, 0), (200, 150), (0, 150)]
    >>> places = pd.DataFrame(
    ...     {
    ...         "kind": ["building", "road"],
    ...         "easting": [-900, 1000],
    ...         "northing": [0, 100],
    ...     }
    ... )
    >>> near = wx.BlastSurroundings().fit(quarry, places)
    >>> x, y = np.meshgrid(*[np.arange(-1500, 1501, 50.0)] * 2)
    >>> relief = pd.DataFrame(
    ...     {
    ...         "easting": x.ravel(),
    ...         "northing": y.ravel(),
    ...         "elevation": 100 + 0.02 * x.ravel(),
    ...     }
    ... )
    >>> plant = wx.PlantSites(random_state=0).fit(near, relief)
    >>> plant.sites_.groupby("part", sort=False).size().to_dict()
    {'crusher': 3, 'stocks': 3, 'camp': 3}
    """

    _kind = "Places for the plant"
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "needs": [dict, None],
        "weights": [dict, None],
        "wind_from": "no_validation",
        "max_grade": POSITIVE,
        "flood_height": NOT_NEGATIVE,
        "slope_error": NOT_NEGATIVE,
        "draws": [whole_from(10)],
        "random_state": SEED,
    }

    def __init__(
        self,
        needs: dict[str, Any] | None = None,
        *,
        weights: dict[str, Any] | None = None,
        wind_from: float | ArrayLike | None = None,
        max_grade: float = 10.0,
        flood_height: float = 3.0,
        slope_error: float = 2.0,
        draws: int = 200,
        random_state: int | np.random.Generator | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.needs = needs
        self.weights = weights
        self.wind_from = wind_from
        self.max_grade = max_grade
        self.flood_height = flood_height
        self.slope_error = slope_error
        self.draws = draws
        self.random_state = random_state
        self.verbose = verbose

    def fit(
        self,
        near: BlastSurroundings | BlastZones,
        relief: pd.DataFrame,
        *,
        land: ArrayLike | pd.DataFrame | None = None,
        avoid: list[ArrayLike] | None = None,
        count: int = 3,
    ) -> PlantSites:
        """Find the places.

        Parameters
        ----------
        near : BlastSurroundings or BlastZones
            The fitted places around the quarry. With the zones of a
            blast, their distances are used.
        relief : DataFrame
            The table of :func:`~watex.load_relief`, or the points of
            your survey: ``easting``, ``northing``, ``elevation``.
        land : array-like or DataFrame, optional
            The corners of the land where the plant must be, such as
            the permit (m).
        avoid : list of array-like, optional
            Other zones to avoid, each one with its corners (m): a
            field, a sacred forest, good rock to dig later.
        count : int, default=3
            Most places for each part.

        Returns
        -------
        PlantSites
            The fitted object.
        """
        check_params({"count": [whole_from(1)]}, {"count": count})
        zones = near if isinstance(near, BlastZones) else None
        if zones is not None:
            zones._check_fitted()
            near = zones.near_
        if not isinstance(near, BlastSurroundings):
            raise ValidationError(
                "`near` must be a BlastSurroundings or a BlastZones. "
                f"Got {type(near).__name__}."
            )
        near._check_fitted()
        needs = _merge("needs", NEEDS, self.needs)
        weights = _merge("weights", WEIGHTS, self.weights)
        winds = _read_winds(self.wind_from)
        random = np.random.default_rng(self.random_state)
        log: list[str] = []
        self.road_ = pd.DataFrame(columns=_ROAD)
        self.near_, self._winds = near, winds
        self.distances_ = self._find_distances(near, zones, log)
        self._ground = ground = read_ground(relief)
        self._credit = getattr(relief, "attrs", {}).get("credit")
        self._look(ground, land, avoid)
        self.allowed_, self._open = {}, {}
        found: list[pd.DataFrame] = []
        used = np.zeros(ground.z.shape, bool)
        self._way, self._crusher = self._from_quarry, None
        for part, need in needs.items():
            if need is None:
                continue
            table = self._place(
                part, need, weights[part], used, count, random, log
            )
            found.append(table)
            if len(table):
                first = table.iloc[0]
                used |= self._cover(first, first["side"] / 2)
                if part == "crusher":
                    self._crusher = first
                    self._way = self._find_ways(
                        self._cover(first, ground.step)
                    )
                    self.road_ = self._draw_road(log)
                    # The stocks and the camp leave the way free.
                    way = self.road_[["easting", "northing"]]
                    used |= (
                        measure_ground(
                            self._spots,
                            [[way.to_numpy(float)]],
                            ["line"],
                        ).reshape(used.shape)
                        < ground.step / 2
                    )
        if not found:
            raise ValidationError("`needs` leaves nothing to place.")
        some = [table for table in found if len(table)]
        self.sites_ = pd.concat(some or found, ignore_index=True)
        self._explain(needs, log)
        return self._finish(log)

    def _find_distances(
        self,
        near: BlastSurroundings,
        zones: BlastZones | None,
        log: list[str],
    ) -> dict[str, float]:
        """Return how far from the quarry each part must be."""
        if zones is not None:
            return {
                "people": zones.people_,
                "machines": zones.machines_,
            }
        people = near.rules_.people_distance
        if people is None:
            people = _PEOPLE_USUAL
        log.append(
            f"The camp is {people:g} m from the quarry or more, and "
            f"the machines {people / 2:g} m. Give a BlastZones in "
            "place of BlastSurroundings to use your blast."
        )
        return {"people": people, "machines": people / 2}

    def _look(self, ground: Ground, land: Any, avoid: Any) -> None:
        """Measure all that does not depend on a part of the plant."""
        near, step = self.near_, ground.step
        shape = ground.z.shape
        spots = np.column_stack(
            [v.ravel() for v in np.meshgrid(ground.x, ground.y)]
        )
        self._spots = spots
        inside = spots[np.isfinite(ground.z.ravel())]
        middle = near._corners[:-1]
        if (
            (middle < inside.min(axis=0))
            | (middle > inside.max(axis=0))
        ).any():
            raise SurveyError(
                "The quarry is not on the relief. Use the same "
                "coordinate system for both."
            )

        def away(outlines, shapes) -> NDArray:
            return measure_ground(spots, outlines, shapes).reshape(
                shape
            )

        def kinds(*names) -> NDArray:
            some = table[table["kind"].isin(names)]
            return away(list(some["outline"]), list(some["shape"]))

        table = near._table
        self._quarry = away([[near._corners]], ["area"])
        self._house = kinds("building")
        self._others = {
            name: kinds(name)
            for name in (*OTHERS, "path", "power line")
        }
        self._valid = np.isfinite(ground.z)
        self._valid &= kinds("protected area") > 0
        if land is not None:
            corners = read_corners("land", land)
            self._valid &= away([[corners]], ["area"]) <= 0
        self._avoid = away(
            [[read_corners("avoid", a)] for a in avoid or []],
            ["area"] * len(avoid or []),
        )
        filled = _fill(ground.z)
        self._slope = find_slope(filled, step, _SMOOTH)
        smooth = ndimage.gaussian_filter(
            filled, _SMOOTH / step, mode="nearest"
        )
        self._smooth = smooth
        self._height = find_height(filled, step, _VALLEY)
        houses = table[table["kind"] == "building"]
        middle = np.array(
            [np.vstack(o).mean(axis=0) for o in houses["outline"]]
        ).reshape(-1, 2)
        self._dust = _find_dust(spots, middle, self._winds).reshape(
            shape
        )
        self._graph = self._make_graph()
        self._from_quarry = self._find_ways(
            self._quarry <= self._quarry.min()
        )
        self._public = self._others["road"]

    def _make_graph(self) -> Any:
        """Link each square to its neighbours, with the cost of a way.

        One metre on a flat ground costs 1, and three on the steepest
        grade that the trucks accept.
        """
        from scipy.sparse import coo_matrix

        z, step = self._smooth, self._ground.step
        rows, columns = z.shape
        number = np.arange(z.size).reshape(z.shape)
        free = self._valid & (self._avoid > 0)
        free &= self._house > _CLEAR
        water = (self._others["water"] < step).astype(float)
        start, end, cost = [], [], []
        for a, b in ((0, 1), (1, 0), (1, 1), (1, -1)):
            one = (
                slice(0, rows - a),
                slice(max(-b, 0), columns - max(b, 0)),
            )
            two = (
                slice(a, rows),
                slice(max(b, 0), columns + min(b, 0)),
            )
            length = step * np.hypot(a, b)
            grade = 100 * np.abs(z[two] - z[one]) / length
            steep = grade / self.max_grade
            price = length * (1 + 2 * steep**2)
            # Earthworks can lower a grade, for a high price.
            price = np.where(steep > 1, 20 * price, price)
            price = price + _BRIDGE * (water[one] + water[two]) / 2
            keep = free[one] & free[two]
            start.append(number[one][keep])
            end.append(number[two][keep])
            cost.append(price[keep])
        start, end, cost = map(np.concatenate, (start, end, cost))
        return coo_matrix(
            (cost, (start, end)), shape=(z.size, z.size)
        ).tocsr()

    def _find_ways(self, start: NDArray) -> tuple[NDArray, NDArray]:
        """Return the cost from the nearest start, and the way back."""
        from scipy.sparse.csgraph import dijkstra

        cost, before, _ = dijkstra(
            self._graph,
            directed=False,
            indices=np.flatnonzero(start),
            return_predecessors=True,
            min_only=True,
        )
        return cost.reshape(start.shape), before

    def _follow(self, ways: tuple[NDArray, NDArray], at: int) -> list:
        way = [at]
        while ways[1][way[-1]] >= 0:
            way.append(int(ways[1][way[-1]]))
        return way[::-1]

    def _measure_way(self, way: list) -> float:
        spots = self._spots[way]
        return float(
            np.linalg.norm(np.diff(spots, axis=0), axis=1).sum()
        )

    def _cover(self, site: pd.Series, half: float) -> NDArray:
        away = np.abs(
            self._spots - [site["easting"], site["northing"]]
        )
        inside = (away <= half + 1e-6).all(axis=1)
        inside[away.max(axis=1).argmin()] = True
        return inside.reshape(self._ground.z.shape)

    def _find_open(
        self, part: str, need: dict[str, float], used: NDArray
    ) -> tuple[dict[str, NDArray], float]:
        """Say where each limit accepts the middle of the part."""
        side = float(np.sqrt(need["surface"]))
        # From the middle to the farthest corner.
        half = side / np.sqrt(2)
        rules = self.near_.rules_
        error = _SURE * float(
            np.hypot(self.near_.gps_error, self.near_.map_error)
        )
        whole = 2 * int(np.ceil(side / self._ground.step / 2)) + 1

        def all_of(good: NDArray) -> NDArray:
            return ndimage.minimum_filter(
                good, whole, mode="constant", cval=False
            )

        zone = "people" if part == "camp" else "machines"
        house = need["house_distance"]
        if part == "camp":
            # The camp is a house for the rules of the blasts.
            quarry = max(self.distances_[zone], rules.house_distance)
        else:
            quarry = self.distances_[zone]
        others = np.ones(used.shape, bool)
        for name, away in self._others.items():
            far = _CLEAR
            if name in OTHERS and part != "camp":
                far = max(far, rules.other_distance)
            others &= away - half - error >= far
        return {
            "the quarry": self._quarry - half >= quarry,
            "the houses": self._house - half - error
            >= max(house, _CLEAR),
            "the roads, the water and the lines": others,
            "the land and the zones to avoid": all_of(
                self._valid & (self._avoid > 0)
            ),
            "the other parts of the plant": all_of(~used),
            "the way of the trucks": np.isfinite(self._way[0]),
        }, side

    def _place(
        self,
        part: str,
        need: dict[str, float],
        weights: dict[str, float],
        used: NDArray,
        count: int,
        random: np.random.Generator,
        log: list[str],
    ) -> pd.DataFrame:
        limits, side = self._find_open(part, need, used)
        whole = 2 * int(np.ceil(side / self._ground.step / 2)) + 1
        # The slope of a platform is the mean of its squares.
        slope = ndimage.uniform_filter(self._slope, whole)
        height = ndimage.minimum_filter(self._height, whole)
        fixed = np.logical_and.reduce(list(limits.values()))
        limits["the slope"] = slope <= need["slope"]
        limits["the valleys"] = height >= self.flood_height
        allowed = np.logical_and.reduce(list(limits.values()))
        self._open[part] = allowed
        self.allowed_[part] = float(allowed.mean())
        if not allowed.any():
            alone = {
                name: np.logical_and.reduce(
                    [v for k, v in limits.items() if k != name]
                ).mean()
                for name in limits
            }
            worst = max(alone, key=alone.__getitem__)
            text = f"No place for the {part}. "
            text += (
                f"What forbids the most is {worst}."
                if alone[worst] > 0
                else "Several limits together forbid all the ground."
            )
            log.append(f"{text} Look farther, or change `needs`.")
            return pd.DataFrame(columns=_SITES)
        reasons = {
            "haul": self._way[0],
            "road": self._public,
            "slope": slope / need["slope"],
            "houses": self._dust,
        }
        if part == "camp":
            reasons["dust"] = self._dust_of_crusher()
        names = [n for n in weights if weights[n] > 0]
        parts = np.stack(
            [_to_unit(n, reasons[n], allowed)[fixed] for n in names]
        )
        at = names.index("slope") if "slope" in names else None
        usual = np.array([weights[n] for n in names], float)
        usual /= usual.sum()
        kept = np.zeros(fixed.sum())
        # The errors of the relief are alike over a platform.
        smooth = max(side / 2, _SMOOTH) / self._ground.step
        for _ in range(self.draws):
            noise = ndimage.gaussian_filter(
                random.normal(size=fixed.shape), smooth
            )
            noise = noise / noise.std() * self.slope_error
            now = np.abs(slope + noise)[fixed]
            good = now <= need["slope"]
            good &= height[fixed] >= self.flood_height
            if not good.any():
                continue
            score = random.dirichlet(usual * _STEADY) @ parts
            if at is not None:
                score = score + usual[at] * (
                    now / need["slope"] - parts[at]
                )
            limit = np.quantile(score[good], _BEST)
            kept += good & (score <= limit)
        chance = np.zeros(fixed.shape)
        chance[fixed] = kept / self.draws
        chance[~allowed] = 0
        score = np.full(fixed.shape, np.inf)
        score[fixed] = usual @ parts
        return self._choose(
            part, side, chance, score, count,
            dict(zip(names, parts, strict=True)),
            {"slope": slope, "above_valley": height},
            fixed,
        )  # fmt: skip

    def _choose(
        self,
        part: str,
        side: float,
        chance: NDArray,
        score: NDArray,
        count: int,
        parts: dict[str, NDArray],
        values: dict[str, NDArray],
        fixed: NDArray,
    ) -> pd.DataFrame:
        """Return the best places that are far from each other."""
        left, rows = chance.copy(), []
        place = np.full(chance.size, -1)
        place[np.flatnonzero(fixed)] = np.arange(fixed.sum())
        # Two proposals side by side would be the same one.
        apart = max(2 * side, 200.0)
        while len(rows) < count:
            best = left.max()
            if not rows:
                best = max(best, 0.0)
            elif best < 0.1:
                break
            some = np.where(left >= best - 1e-9, score, np.inf)
            some[~self._open[part]] = np.inf
            at = int(some.argmin())
            spot = self._spots[at]
            way = self._follow(self._way, at)
            units = {n: v[place[at]] for n, v in parts.items()}
            good = sorted(units, key=units.__getitem__)[:2]
            rows.append(
                {
                    "part": part,
                    "place": len(rows) + 1,
                    "easting": spot[0],
                    "northing": spot[1],
                    "elevation": self._ground.z.flat[at],
                    "side": side,
                    "slope": values["slope"].flat[at],
                    "quarry_distance": self._quarry.flat[at],
                    "house_distance": self._house.flat[at],
                    "haul": self._measure_way(way),
                    "road_distance": self._public.flat[at],
                    "above_valley": values["above_valley"].flat[at],
                    "chance": chance.flat[at],
                    "why": ", ".join(_WORDS[n] for n in good),
                }
            )
            away = np.linalg.norm(self._spots - spot, axis=1)
            left[away.reshape(left.shape) < apart] = -1
        return pd.DataFrame(rows)

    def _dust_of_crusher(self) -> NDArray:
        site, shape = self._crusher, self._ground.z.shape
        if site is None:
            return np.zeros(shape)
        middle = np.array([[site["easting"], site["northing"]]])
        # The dust goes from the crusher to the camp.
        winds = None if self._winds is None else self._winds + 180
        return _find_dust(self._spots, middle, winds).reshape(shape)

    def _draw_road(self, log: list[str]) -> pd.DataFrame:
        site = self._crusher
        middle = np.linalg.norm(
            self._spots - [site["easting"], site["northing"]], axis=1
        ).argmin()
        ways = {
            "quarry to crusher": self._follow(
                self._from_quarry, int(middle)
            )
        }
        cost = np.where(
            self._public <= self._ground.step, self._way[0], np.inf
        )
        if np.isfinite(cost).any():
            ways["crusher to road"] = self._follow(
                self._way, int(cost.argmin())
            )
        else:
            log.append(
                "The map has no public road that the trucks can reach."
            )
        tables = []
        for part, way in ways.items():
            spots, z = self._spots[way], self._smooth.flat[way]
            length = np.linalg.norm(np.diff(spots, axis=0), axis=1)
            table = pd.DataFrame(spots, columns=_ROAD[1:3])
            table.insert(0, "part", part)
            table["elevation"] = z
            table["distance"] = np.append(0, np.cumsum(length))
            table["grade"] = np.append(0, 100 * np.diff(z) / length)
            tables.append(table)
        road = pd.concat(tables, ignore_index=True)
        spots = road[["easting", "northing"]].to_numpy(float)
        water = self.near_._table
        water = water[water["kind"] == "water"]
        away = measure_ground(
            spots, list(water["outline"]), list(water["shape"])
        )
        if away.min() < self._ground.step:
            log.append(
                "The way of the trucks meets water: it needs a bridge "
                "or a pipe under the road."
            )
        steep = road["grade"].abs().max()
        if steep > self.max_grade:
            log.append(
                f"The road has a slope of {steep:.0f} %, over the "
                f"{self.max_grade:g} % that you accept. It needs "
                "earthworks or a longer way."
            )
        return road

    def _explain(self, needs: dict, log: list[str]) -> None:
        if len(self.sites_):
            weak = self.sites_.groupby("part", sort=False)[
                "chance"
            ].max()
            weak = list(weak.index[weak < 0.5])
            if weak:
                log.append(
                    "No place is clearly the best for the "
                    f"{' and the '.join(weak)}. Compare them on the "
                    "field."
                )
        if self._winds is None:
            log.append(
                "The wind is not known. Give `wind_from` to keep the "
                "dust away from the houses and the camp."
            )
        if self._crusher is not None and (
            self.distances_["machines"] < self.distances_["people"]
        ):
            log.append(
                "The crusher and the stocks can be in the zone of the "
                "people: everybody leaves them before a blast."
            )
        if not self.near_._table["visited"].any():
            log.append(
                "The map can miss houses, fields and sacred places, "
                "and it does not know the owners. Go and see each "
                "place first."
            )

    def write_gpx(self, path: str | Path) -> Path:
        """Write the places for a GPS or a phone.

        Parameters
        ----------
        path : str or Path
            The file to write, such as ``"plant.gpx"``.

        Returns
        -------
        Path
            The file.
        """
        self._check_fitted()
        table = self.sites_
        return write_marks(
            path,
            table[["easting", "northing"]].to_numpy(float),
            [f"{r.part} {r.place}" for r in table.itertuples()],
            [
                f"{r.side:.0f} m wide, {r.why}"
                for r in table.itertuples()
            ],
            self.near_._crs,
        )

    def plot(
        self,
        *,
        background: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the map of the places and of the road.

        Parameters
        ----------
        background : str, optional
            ``"satellite"`` puts the map on a satellite image. It
            needs the internet.
        ax : matplotlib Axes, optional
            Where to draw.

        Returns
        -------
        matplotlib Axes
            The figure.
        """
        from ._draw_plant import draw_plant

        self._check_fitted()
        return draw_plant(self, background, ax)


def _merge(name: str, usual: dict, given: dict | None) -> dict:
    """Return the usual values with those of the user."""
    out: dict[str, Any] = {k: dict(v) for k, v in usual.items()}
    for part, values in (given or {}).items():
        if part not in out:
            raise ValidationError(
                f"`{name}` knows {', '.join(usual)}. Got {part!r}."
            )
        if values is None and name == "needs":
            out[part] = None
            continue
        if not isinstance(values, dict):
            raise ValidationError(
                f"`{name}[{part!r}]` must be a dict."
            )
        for key, value in values.items():
            if key not in out[part]:
                raise ValidationError(
                    f"`{name}[{part!r}]` knows "
                    f"{', '.join(out[part])}. Got {key!r}."
                )
            least = key in ("surface", "slope") and name == "needs"
            check_params(
                {key: POSITIVE if least else NOT_NEGATIVE},
                {key: value},
            )
            out[part][key] = float(value)
        if name == "weights" and not sum(out[part].values()) > 0:
            raise ValidationError(
                f"`weights[{part!r}]` needs one value over 0."
            )
    return out


def _read_winds(given: Any) -> NDArray | None:
    if given is None:
        return None
    try:
        winds = np.atleast_1d(np.asarray(given, float))
    except (TypeError, ValueError):
        winds = np.array([np.nan])
    if (
        winds.ndim != 1
        or not len(winds)
        or not ((winds >= 0) & (winds <= 360)).all()
    ):
        raise ValidationError(
            "`wind_from` must be in degrees, from 0 to 360. "
            f"Got {given!r}."
        )
    return winds


def _fill(z: NDArray) -> NDArray:
    """Give the squares without elevation that of the nearest one."""
    empty = ~np.isfinite(z)
    if not empty.any():
        return z
    near = ndimage.distance_transform_edt(
        empty, return_distances=False, return_indices=True
    )
    return z[tuple(near)]


def _to_unit(name: str, values: NDArray, allowed: NDArray) -> NDArray:
    """Put a reason on a scale where 0 is the best allowed place.

    One is 1 km for a distance, the highest slope for a slope, and the
    worst allowed place for the dust.
    """
    if name == "slope":
        return values
    some = values[allowed & np.isfinite(values)]
    if not len(some):
        return np.zeros(values.shape)
    size = 1000.0 if name in ("haul", "road") else np.ptp(some) or 1.0
    # What is out of reach is far, for all the places alike.
    out = np.where(np.isfinite(values), values, some.max())
    return np.maximum(out - some.min(), 0) / size


def _find_dust(
    spots: NDArray, houses: NDArray, winds: NDArray | None
) -> NDArray:
    """Return how much the dust of each place reaches the houses.

    It falls with the square of the distance, and counts three times
    more where the wind goes.
    """
    total = np.zeros(len(spots))
    # The houses of the same 100 m count together.
    houses, many = np.unique(
        (houses / 100).round() * 100, axis=0, return_counts=True
    )
    for first in range(0, len(houses), 500):
        gap = houses[None, first : first + 500] - spots[:, None]
        away = np.maximum(np.linalg.norm(gap, axis=-1), 50.0)
        share = np.where(away < 3 * _DUST, (_DUST / away) ** 2, 0)
        if winds is not None:
            to = np.degrees(np.arctan2(gap[..., 0], gap[..., 1]))
            # `winds` say where the wind comes from.
            along = -np.cos(np.radians(to[..., None] - winds))
            along = np.maximum(along, 0) ** 2
            share = share * (1 + 2 * along.mean(axis=-1))
        total += share @ many[first : first + 500]
    return np.log1p(total)
