"""The zones to empty before a blast, and the report."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy import stats

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, POSITIVE
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ._around import _SURE, BlastSurroundings
from ._shapes import measure, read_corners
from ._throw import careful_throw, learn_throw, read_design

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PEOPLE, MACHINES = "people", "machines"
_NAMES = {
    PEOPLE: "Nobody stays outside a shelter",
    MACHINES: "No machine, no empty building",
    "vibration": "The ground can pass the limit at a house",
    "air": "The air can pass the limit at a house",
}
# Circular 2 of 2003 of the safety administration of the mines of
# India, after a rock that flew 412 m. For a country without a number.
_PEOPLE_USUAL = 500.0
# A corner of the blast can be this far outside of the quarry (m): more
# than the error of a GPS, and less than a wrong datum.
_OUTSIDE = 50.0
# Pressure of the air, AS 2187.2: from 10 to 100 for holes that are
# closed well, 90 times in 100, and a power of the scaled distance.
_AIR = np.log(10 * 100) / 2, np.log(100 / 10) / 2 / 1.645
_AIR_POWER = 1.45


@register(
    "blasting.zones",
    summary="Zones to empty before a blast, and the report",
    status="experimental",
    assumptions=(
        "The holes are made and charged as the plan says, in a rock "
        "without a cave or a weak layer."
    ),
)
@with_docs(SHARED_DOCS)
class BlastZones(BaseSurveyModel):
    """Find how far to take away the people before a blast.

    Four zones start from the edge of the blast: the people and the
    machines, for the rocks that fly, then the vibration and the
    pressure of the air. A zone is never smaller than the rules ask.

    Parameters
    ----------
    people_factor : float, default=4.0
        The people stay farther than this many times the throw of the
        careful formula.
    machine_factor : float, default=2.0
        The same for the machines and the empty buildings.
    chance : float, default=0.01
        Part of the blasts whose farthest rock can pass the zone of
        the people.
    %(verbose)s

    Attributes
    ----------
    zones_ : DataFrame
        One row for each zone: ``zone``, ``distance`` (m) from the
        edge of the blast, its ``meaning`` and its ``reason``.
    throw_ : DataFrame
        The holes, with the throw of the careful formula
        (``careful``), the ``middle`` of the farthest rock and its
        ``high`` end, passed by 5 blasts in 100 (m).
    places_ : DataFrame
        The places around, the nearest first, with their ``distance``
        (m) from the blast, what ``to_do`` before it, and the
        ``chance`` that a rock goes that far.
    people_, machines_ : float
        Distance of these two zones (m).
    rules_ : BlastRules
        The limits.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    BlastSurroundings : Distance of the houses, and their charge.
    BlastVibration : Charge for each distance.

    Notes
    -----
    The careful formula is the one of A. Moore (Terrock) for hard
    rock, with a constant of 27, and his factors 2 and 4. A cave, a
    weak layer, a burden smaller than planned or a hole with too much
    explosive can throw a rock farther than any formula says.

    This tool advises. The person who signs the blast decides, and
    can only make a zone larger.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> quarry = [(0, 0), (200, 0), (200, 150), (0, 150)]
    >>> places = pd.DataFrame(
    ...     {
    ...         "kind": ["building", "building"],
    ...         "easting": [650, 200],
    ...         "northing": [100, 900],
    ...     }
    ... )
    >>> near = wx.BlastSurroundings().fit(quarry, places)
    >>> holes = {
    ...     "diameter": 89,
    ...     "burden": 3,
    ...     "stemming": 2.5,
    ...     "charge": 60,
    ... }
    >>> zones = wx.BlastZones().fit(near, holes)
    >>> zones.zones_[["zone", "distance"]]
            zone  distance
    0     people     500.0
    1   machines     240.0
    2  vibration     310.0
    3        air     940.0
    """

    _kind = "Zones of a blast"
    _results: ClassVar[dict[str, str]] = {
        "people": "m",
        "machines": "m",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "people_factor": POSITIVE,
        "machine_factor": POSITIVE,
        "chance": FRACTION,
    }

    def __init__(
        self,
        *,
        people_factor: float = 4.0,
        machine_factor: float = 2.0,
        chance: float = 0.01,
        verbose: int | bool | None = None,
    ) -> None:
        self.people_factor = people_factor
        self.machine_factor = machine_factor
        self.chance = chance
        self.verbose = verbose

    def fit(
        self,
        near: BlastSurroundings,
        holes: pd.DataFrame | dict[str, Any],
        *,
        blast: ArrayLike | pd.DataFrame | None = None,
        throws: pd.DataFrame | None = None,
    ) -> BlastZones:
        """Find the zones.

        Parameters
        ----------
        near : BlastSurroundings
            The fitted places around the quarry, with the rules and
            the law of the vibrations.
        holes : DataFrame or dict
            The plan: the smallest ``burden`` (m), the ``stemming``
            (m) and the ``diameter`` (mm) of the holes, and the
            ``charge`` that explodes at the same time (kg). The
            ``density`` of the explosive is optional, or give
            ``charge_per_metre`` (kg/m). With several rows, the worst
            one counts.
        blast : array-like or DataFrame, optional
            The (easting, northing) of the corners of this blast (m).
            By default, all the quarry. A corner more than 50 m
            outside of the quarry is refused.
        throws : DataFrame, optional
            Recorded blasts of the site: the same columns, and the
            ``distance`` of the farthest rock (m).

        Returns
        -------
        BlastZones
            The fitted object.
        """
        if not isinstance(near, BlastSurroundings):
            raise ValidationError(
                "`near` must be a BlastSurroundings. Got "
                f"{type(near).__name__}."
            )
        near._check_fitted()
        if self.machine_factor > self.people_factor:
            raise ValidationError(
                "`machine_factor` must not be over `people_factor`."
            )
        log: list[str] = []
        self.near_, self.rules_ = near, near.rules_
        self._corners = (
            near._corners
            if blast is None
            else _read_blast(blast, near._corners, log)
        )
        holes = read_design("holes", holes, log, extra=[])
        if throws is not None:
            throws = read_design(
                "throws", throws, log, extra=["distance"]
            )
        self._throw = learn_throw(throws)
        holes["careful"] = careful_throw(holes)
        holes["middle"] = self._throw.reach(holes["careful"], 0.5)
        holes["high"] = self._throw.reach(holes["careful"], 0.05)
        self.throw_ = holes
        self._far = float(holes["careful"].max())
        self.zones_ = self._find_zones(holes)
        far = self.zones_.set_index("zone")["distance"]
        self.people_ = float(far[PEOPLE])
        self.machines_ = float(far[MACHINES])
        self.places_ = self._look_at_places()
        self._explain(holes, throws, log)
        return self._finish(log)

    def _find_zones(self, holes: pd.DataFrame) -> pd.DataFrame:
        far, rules, law = self._far, self.rules_, self.near_.law_
        found = {
            PEOPLE: {
                f"{self.people_factor:g} times the careful throw": (
                    self.people_factor * far
                ),
                f"{100 * self.chance:g} blasts in 100 throw farther": (
                    self._throw.reach(far, self.chance)
                ),
                **self._find_least(),
            },
            MACHINES: {
                f"{self.machine_factor:g} times the careful throw": (
                    self.machine_factor * far
                ),
                "5 blasts in 100 throw farther": (
                    self._throw.reach(far, 0.05)
                ),
            },
        }
        if "charge" in holes:
            charge = float(holes["charge"].max())
            # The charge grows with the square of the distance. Very
            # far, no rule forbids a blast.
            allowed = law.max_charge(1e6)["charge"].iloc[0]
            found["vibration"] = {
                f"{rules.speed:g} mm/s, passed by "
                f"{100 * law.chance:g} blasts in 100": 1e6
                * np.sqrt(charge / allowed)
            }
            if rules.air is not None:
                limit = 2e-8 * 10 ** (rules.air / 20)  # kPa
                times = stats.norm.isf(law.chance)
                level = _AIR[0] + times * _AIR[1] - np.log(limit)
                found["air"] = {
                    f"{rules.air:g} dB, passed by "
                    f"{100 * law.chance:g} blasts in 100": np.cbrt(
                        charge
                    )
                    * np.exp(level / _AIR_POWER)
                }
        rows = []
        for zone, reasons in found.items():
            reason = max(reasons, key=reasons.__getitem__)
            # To the next 10 m: more digits would not be true.
            distance = np.ceil(reasons[reason] / 10 - 1e-9) * 10
            rows.append((zone, distance, _NAMES[zone], reason))
        return pd.DataFrame(
            rows, columns=["zone", "distance", "meaning", "reason"]
        )

    def _find_least(self) -> dict[str, float]:
        """Return the distance of the regulation for the people."""
        given = self.rules_.people_distance
        if given is None:
            return {"usual distance, not your law": _PEOPLE_USUAL}
        return {"the rules": given}

    def _look_at_places(self) -> pd.DataFrame:
        table = self.near_._table
        distance, near = measure(
            self._corners, list(table["outline"]), list(table["shape"])
        )
        out = table[["place", "kind", "name", "error", "visited"]]
        out = out.assign(
            distance=distance, easting=near[:, 0], northing=near[:, 1]
        )
        # A place that may be in the zone counts as inside.
        least = distance - _SURE * out["error"]
        inside = least < self.people_
        way = out["kind"].isin(["road", "path", "railway"])
        out["to_do"] = np.select(
            [
                inside & way,
                inside & (out["kind"] == "building"),
                inside,
            ],
            ["close", "empty", "check"],
            "",
        )
        # In the order of the places, for the map.
        self._to_do = out["to_do"].to_numpy()
        out["chance"] = self._throw.chance(self._far, least)
        names = ["place", "kind", "name", "distance", "error"]
        names += ["to_do", "chance", "easting", "northing", "visited"]
        return (
            out[names]
            .sort_values("distance", kind="stable")
            .reset_index(drop=True)
        )

    def _explain(
        self,
        holes: pd.DataFrame,
        throws: pd.DataFrame | None,
        log: list[str],
    ) -> None:
        if throws is None:
            log.append(
                "No throw is recorded here, so the range comes from "
                "other sites. Film the blasts, measure the farthest "
                "rock, then fit again with `throws`."
            )
        else:
            log.append(
                f"{len(throws)} recorded throws. They tell of the "
                "usual blasts, not of a hole that goes wrong, so the "
                f"factor {self.people_factor:g} stays."
            )
        if "diameter" in holes:
            short = holes["stemming"] < 0.02 * holes["diameter"]
            if short.any():
                log.append(
                    "The stemming is under 20 diameters of the hole. "
                    "The rocks can go up and fall behind the blast."
                )
        if (holes["stemming"] < 0.7 * holes["burden"]).any():
            log.append(
                "The stemming is under 0.7 of the burden. Check the "
                "plan."
            )
        if self.rules_.people_distance is None:
            log.append(
                f"The rules have no distance for the people. "
                f"{_PEOPLE_USUAL:g} m is used, the number of India. "
                "Write the one of your national regulation in "
                "`people_distance`."
            )
        elif self.rules_.people_distance < 300:
            log.append(
                "The rules keep the people at only "
                f"{self.rules_.people_distance:g} m. Check that this "
                "is the number of your national regulation."
            )
        if "charge" not in holes:
            log.append(
                "Without `charge`, the zones of the vibration and of "
                "the air are not known."
            )
        elif self.rules_.air is not None:
            log.append(
                "The zone of the air comes from the usual range of a "
                "standard, which is very wide. Only a measurement can "
                "make it smaller."
            )
        self._look_at_houses(log)
        counts = self.places_["to_do"].value_counts()
        if counts.get("empty", 0):
            log.append(
                f"{counts['empty']} buildings are in the zone of the "
                "people: nobody can stay in them."
            )
        if counts.get("close", 0):
            log.append(
                f"{counts['close']} roads or paths cross this zone: "
                "guard them."
            )

    def _look_at_houses(self, log: list[str]) -> None:
        house = self.places_[self.places_["kind"] == "building"]
        least = house["distance"] - _SURE * house["error"]
        close = int((least < self.rules_.house_distance).sum())
        if close:
            log.append(
                f"Buildings that are or may be closer to this blast "
                f"than the {self.rules_.house_distance:g} m of the "
                f"rules: {close}."
            )
        far = self.zones_.set_index("zone")["distance"]
        for zone, what in (("vibration", "ground"), ("air", "air")):
            count = int((least < far.get(zone, 0)).sum())
            if count:
                log.append(
                    f"Buildings where the {what} can pass the limit: "
                    f"{count}. Use a smaller charge, or measure there."
                )

    def plot(
        self,
        kind: str = "map",
        *,
        background: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the zones on the map, or the range of the throws.

        Parameters
        ----------
        kind : {"map", "throw"}, default="map"
            ``"map"``: the zones and the places. ``"throw"``: the
            chance that the farthest rock passes each distance.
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
        from ._draw_zones import draw_throw, draw_zones

        self._check_fitted()
        if kind == "map":
            return draw_zones(self, background, ax)
        if kind == "throw":
            return draw_throw(self, ax)
        raise ValidationError(
            f"`kind` must be 'map' or 'throw'. Got {kind!r}."
        )

    def write_report(
        self,
        path: str | Path,
        *,
        title: str = "Blast",
        author: str = "",
        reviewer: str = "",
        background: str | None = None,
    ) -> Path:
        """Write the report that the company can check and sign.

        Parameters
        ----------
        path : str or Path
            The file to write, such as ``"blast.html"``. A browser
            opens it, and prints it to paper or PDF.
        title : str, default="Blast"
            Name of the quarry and of the blast.
        author : str, optional
            Who made the study.
        reviewer : str, optional
            The blaster who checked it. Without a name, the report
            says that nobody has.
        background : str, optional
            As in :meth:`plot`, for the map.

        Returns
        -------
        Path
            The file.
        """
        from ._report import write_report

        self._check_fitted()
        return write_report(
            self, Path(path), title, author, reviewer, background
        )


def _read_blast(
    blast: ArrayLike | pd.DataFrame, quarry: NDArray, log: list[str]
) -> NDArray:
    """Return the corners of the blast, which must be in the quarry.

    With corners in another coordinate system, the houses would look
    far away, and nobody would leave them.
    """
    corners = read_corners("blast", blast)
    spots = [[corner[None]] for corner in corners]
    away, _ = measure(quarry, spots, ["point"] * len(spots))
    far = float(away.max())
    if far > _OUTSIDE:
        raise SurveyError(
            f"A corner of the blast is {far:,.0f} m outside of the "
            "quarry. Check it, and use the same coordinate system."
        )
    if far > 1:
        log.append(
            f"The blast goes {far:.0f} m outside of the quarry. Check "
            "its corners."
        )
    return corners
