"""What stands around a quarry, and what it allows."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from matplotlib.path import Path as Outline

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    NOT_NEGATIVE,
    check_params,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ._rules import BlastRules
from ._shapes import measure, measure_ground, read_corners
from ._vibration import BlastVibration

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: The kinds of places that the law keeps far from the work. The
#: buildings have their own distance.
OTHERS = ("road", "railway", "water", "water point", "sacred place")
TOO_CLOSE, NOT_SURE, FAR = "too close", "not sure", "far enough"
_SURE = 1.645  # 95 times in 100, on one side
_CELLS = 2500


@register(
    "blasting.surroundings",
    summary="Houses, roads and water around a quarry",
    status="experimental",
    assumptions=(
        "The map shows all the places, except those that a visit "
        "adds, and the rocks that fly are not counted."
    ),
)
@with_docs(SHARED_DOCS)
class BlastSurroundings(BaseSurveyModel):
    """Compare a quarry with the houses, roads and water around it.

    Each place gets its distance, with the error of the GPS and of the
    map, the distance that the rules ask, and for a house the highest
    charge. Each part of the quarry gets the same.

    Parameters
    ----------
    law : BlastVibration, optional
        The fitted law of the vibrations, which has the rules. By
        default, the usual law without a recorded blast.
    rules : str, BlastRules or dict, optional
        The limits, when ``law`` is not given: a country of
        :func:`~watex.blast_rules`, or your own ones. By default,
        those of France.
    gps_error : float, default=5.0
        Usual error of the corners of the quarry (m).
    map_error : float, default=10.0
        Usual error of a place on the map (m). Compare the map with
        your GPS at a road corner to know it.
    %(verbose)s

    Attributes
    ----------
    places_ : DataFrame
        One row for each place, the nearest first: ``place`` (its
        number), ``kind``, ``name``, ``distance`` and its ``error``
        (m), ``required`` (m), ``status``, ``charge`` (kg, only for a
        building), ``easting`` and ``northing`` of its nearest point,
        ``visited`` and ``source``.
    ground_ : DataFrame
        The quarry in small squares: ``easting``, ``northing``,
        ``house_distance`` (m), ``status`` and ``charge`` (kg).
    charge_ : float
        Highest charge that is good everywhere in the quarry (kg). It
        is 0 when a building is too close to a part of it.
    open_part_ : float
        Part of the quarry that is far enough from every place.
    rules_ : BlastRules
        The limits.
    law_ : BlastVibration
        The law of the vibrations.
    fit_log_ : list of str
        What WATex decided, and what to check.

    See Also
    --------
    load_places : Read the places from a free map.
    BlastVibration : Charge for each distance.
    BlastZones : How far to take away the people before a blast.

    Notes
    -----
    ``status`` is ``"far enough"`` when the distance is over the
    required one 95 times in 100, with its error. It is ``"not sure"``
    when only a measurement on the field can tell.

    This tool advises, and the rocks that fly are not counted here:
    see :class:`~watex.BlastZones`.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> quarry = [(0, 0), (200, 0), (200, 150), (0, 150)]
    >>> places = pd.DataFrame(
    ...     {
    ...         "kind": ["building", "building", "road"],
    ...         "easting": [720, 200, 320],
    ...         "northing": [100, 900, 50],
    ...     }
    ... )
    >>> near = wx.BlastSurroundings(rules="cote d'ivoire")
    >>> near = near.fit(quarry, places)
    >>> near.places_[["kind", "distance", "required", "status"]]
           kind  distance  required      status
    0      road     120.0     100.0  far enough
    1  building     520.0     500.0  far enough
    2  building     750.0     500.0  far enough
    """

    _kind = "Places around a quarry"
    _results: ClassVar[dict[str, str]] = {
        "charge": "kg",
        "open_part": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "law": [BlastVibration, None],
        "rules": "no_validation",
        "gps_error": NOT_NEGATIVE,
        "map_error": NOT_NEGATIVE,
    }

    def __init__(
        self,
        law: BlastVibration | None = None,
        *,
        rules: str | BlastRules | dict[str, Any] | None = None,
        gps_error: float = 5.0,
        map_error: float = 10.0,
        verbose: int | bool | None = None,
    ) -> None:
        self.law = law
        self.rules = rules
        self.gps_error = gps_error
        self.map_error = map_error
        self.verbose = verbose

    def fit(
        self,
        quarry: ArrayLike | pd.DataFrame,
        places: pd.DataFrame,
        *,
        visited: pd.DataFrame | None = None,
    ) -> BlastSurroundings:
        """Measure the distances.

        Parameters
        ----------
        quarry : array-like or DataFrame
            The (easting, northing) of the corners of the part to
            blast (m).
        places : DataFrame
            The table of :func:`~watex.load_places`, or your own one
            with ``kind``, ``easting`` and ``northing``. The ``name``
            is optional.
        visited : DataFrame, optional
            What a person saw on the field. A row with the number of a
            ``place`` confirms it, or removes it if ``present`` is
            False. A row without a number adds a place that the map
            does not have: give its ``kind``, ``easting`` and
            ``northing``. WATex takes the error of a GPS. For a place
            read on an image, give its ``error`` (m).

        Returns
        -------
        BlastSurroundings
            The fitted object.
        """
        if self.law is not None and self.rules is not None:
            raise ValidationError(
                "Give `law` or `rules`. The law already has its rules."
            )
        law = self.law or BlastVibration(self.rules or "france").fit()
        law._check_fitted()
        self.law_, self.rules_ = law, law.rules_
        self._corners = read_corners("quarry", quarry)
        self._crs = (
            places.attrs.get("crs")
            if hasattr(places, "attrs")
            else None
        )
        self._credit = getattr(places, "attrs", {}).get("credit")
        log: list[str] = []
        table = _read_places("places", places)
        table = _apply_visit(table, visited, log)
        distance, near = measure(
            self._corners, list(table["outline"]), list(table["shape"])
        )
        # Two errors that do not know each other.
        seen = table["visited"].to_numpy(bool)
        table["distance"] = distance
        usual = np.where(seen, self.gps_error, self.map_error)
        own = table.pop("own_error").to_numpy(float)
        table["error"] = np.hypot(
            self.gps_error, np.where(np.isnan(own), usual, own)
        )
        table["required"] = _required(table["kind"], self.rules_)
        table["status"] = _judge(
            distance, table["error"], table["required"]
        )
        table["easting"], table["northing"] = near.T
        table["charge"] = np.nan
        house = (table["kind"] == "building").to_numpy()
        if house.any():
            table.loc[house, "charge"] = self._find_charge(
                distance[house], table.loc[house, "error"]
            )
        order = np.argsort(distance, kind="stable")
        table = table.iloc[order].reset_index(drop=True)
        self._table = table
        first = ["place", "kind", "name", "distance", "error"]
        first += ["required", "status", "charge", "easting"]
        self.places_ = table[[*first, "northing", "visited", "source"]]
        self.ground_ = self._look_at_ground(table)
        self.charge_ = (
            float(table["charge"].min()) if house.any() else np.inf
        )
        self.open_part_ = float(np.mean(self.ground_["status"] == FAR))
        self._explain(table, places, log)
        return self._finish(log)

    def _find_charge(self, distance: Any, error: Any) -> NDArray:
        """Return the charge, 0 where the rules forbid a blast."""
        far = np.maximum(np.asarray(distance, float), 1.0)
        error = np.asarray(error, float)
        # Equal distances and errors are frequent on the ground.
        pairs, back = np.unique(
            np.column_stack([far.round(1), error.round(2)]),
            axis=0,
            return_inverse=True,
        )
        charge = self.law_.max_charge(
            pairs[:, 0], distance_error=pairs[:, 1]
        )["charge"].to_numpy()[back.ravel()]
        status = _judge(distance, error, self.rules_.house_distance)
        return np.where(status == TOO_CLOSE, 0.0, charge)

    def _look_at_ground(self, table: pd.DataFrame) -> pd.DataFrame:
        low, high = (
            self._corners.min(axis=0),
            self._corners.max(axis=0),
        )
        step = np.sqrt(np.prod(high - low) / _CELLS)
        if not step > 0:
            raise ValidationError("`quarry` has no surface.")
        x, y = (
            np.arange(a + step / 2, b, step)
            for a, b in zip(low, high, strict=True)
        )
        ground = np.column_stack(
            [v.ravel() for v in np.meshgrid(x, y)]
        )
        ground = ground[Outline(self._corners).contains_points(ground)]
        if not len(ground):
            ground = self._corners[:-1].mean(axis=0, keepdims=True)
        self._step = step
        out = pd.DataFrame(ground, columns=["easting", "northing"])
        error = float(np.hypot(self.gps_error, self.map_error))
        worst = np.zeros(len(ground), int)
        for name, kinds, required in (
            ("house", ["building"], self.rules_.house_distance),
            ("other", OTHERS, self.rules_.other_distance),
        ):
            some = table[table["kind"].isin(kinds)]
            distance = measure_ground(
                ground, list(some["outline"]), list(some["shape"])
            )
            status = _judge(distance, error, required)
            worst = np.maximum(
                worst,
                np.select(
                    [status == TOO_CLOSE, status == NOT_SURE], [2, 1]
                ),
            )
            if name == "house":
                out["house_distance"] = distance
        out["status"] = np.array([FAR, NOT_SURE, TOO_CLOSE])[worst]
        out["charge"] = np.inf
        near = np.isfinite(out["house_distance"])
        if near.any():
            out.loc[near, "charge"] = self._find_charge(
                out.loc[near, "house_distance"],
                np.full(near.sum(), error),
            )
        out.loc[worst == 2, "charge"] = 0.0
        return out

    def _explain(
        self, table: pd.DataFrame, places: pd.DataFrame, log: list[str]
    ) -> None:
        house = table["kind"] == "building"
        if not house.any():
            log.append(
                "No building is in the table. This is not a proof: "
                "look on the field before a blast."
            )
        elif not table.loc[house, "visited"].any():
            log.append(
                "No building was checked on the field. The map can "
                "miss many houses, or show one that is not there. "
                "Compare it with plot(background='satellite'), then "
                "go and see the places of to_visit."
            )
        for status, text in (
            (TOO_CLOSE, "Closer than the rules ask"),
            (NOT_SURE, "To measure on the field, near the limit"),
        ):
            some = table.loc[table["status"] == status, "kind"]
            if len(some):
                counts = ", ".join(
                    f"{kind}: {n}"
                    for kind, n in some.value_counts().items()
                )
                log.append(f"{text}. {counts}.")
        protected = table[
            (table["kind"] == "protected area")
            & (table["distance"] <= 0)
        ]
        if len(protected):
            names = ", ".join(n for n in protected["name"] if n)
            log.append(
                "The quarry is in a protected area"
                f"{f' ({names})' if names else ''}. Ask the "
                "administration."
            )
        crossed = table["kind"].isin(["power line", "road", "railway"])
        crossed = table.loc[crossed & (table["distance"] <= 0), "kind"]
        if len(crossed):
            log.append(
                "In the quarry itself: "
                f"{', '.join(sorted(set(crossed)))}"
                ". Ask the owner before the work."
            )
        if "within" in getattr(places, "attrs", {}):
            log.append(
                "The free map rarely has the wells and never the "
                "sacred places. Ask the village, and add them with "
                "`visited`."
            )

    def to_visit(self, count: int = 10) -> pd.DataFrame:
        """Return the places to check first on the field.

        Parameters
        ----------
        count : int, default=10
            How many places.

        Returns
        -------
        DataFrame
            The places that were not visited. Those of the kinds that
            the rules protect come first, by how much closer they are
            than what is required. The columns are those of
            ``places_``, with ``latitude`` and ``longitude`` when the
            coordinate system is known, and an empty ``present`` to
            fill for :meth:`fit`.
        """
        self._check_fitted()
        check_params({"count": [whole_from(1)]}, {"count": count})
        table = self.places_[~self.places_["visited"]]
        table = table[table["kind"].isin(["building", *OTHERS])]
        spare = table["distance"] - table["required"]
        table = table.loc[
            spare.sort_values(kind="stable").index[:count]
        ]
        table = table.reset_index(drop=True)
        if self._crs is not None:
            from ..utils.geo import to_latlon

            table["latitude"], table["longitude"] = to_latlon(
                table["easting"], table["northing"], epsg=self._crs
            )
        table["present"] = pd.Series([None] * len(table), dtype=object)
        return table

    def write_gpx(self, path: str | Path, count: int = 10) -> Path:
        """Write the places to visit for a GPS or a phone.

        Parameters
        ----------
        path : str or Path
            The file to write, such as ``"visit.gpx"``.
        count : int, default=10
            How many places.

        Returns
        -------
        Path
            The file.
        """
        table = self.to_visit(count)
        return write_marks(
            path,
            table[["easting", "northing"]].to_numpy(float),
            [f"{r.place} {r.kind}" for r in table.itertuples()],
            [
                f"{name} {distance:.0f} m"
                for name, distance in zip(
                    table["name"], table["distance"], strict=True
                )
            ],
            self._crs,
        )

    def plot(
        self,
        kind: str = "map",
        *,
        background: str | None = None,
        around: float | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the map of the quarry and of what is around.

        Parameters
        ----------
        kind : {"map"}, default="map"
            The only figure for now.
        background : str, optional
            ``"satellite"`` puts the map on a satellite image, as
            :func:`~watex.plot_map`. It needs the internet.
        around : float, optional
            How far to draw around the quarry (m). By default, a
            little more than the distance that the rules ask.
        ax : matplotlib Axes, optional
            Where to draw.

        Returns
        -------
        matplotlib Axes
            The figure.
        """
        from ._draw_around import draw_around

        self._check_fitted()
        if kind != "map":
            raise ValidationError(
                f"`kind` must be 'map'. Got {kind!r}."
            )
        return draw_around(self, background, around, ax)


def write_marks(
    path: str | Path,
    spots: NDArray,
    names: list[str],
    notes: list[str],
    crs: int | None,
) -> Path:
    """Write places in a file for a GPS or a phone."""
    from ..utils.geo import to_latlon

    if crs is None:
        raise SurveyError(
            "The coordinate system is not known. Read the places with "
            "load_places, or set places.attrs['crs']."
        )
    latitude, longitude = to_latlon(*spots.T, epsg=crs)
    marks = "".join(
        f'<wpt lat="{a:.7f}" lon="{b:.7f}"><name>{escape(name)}</name>'
        f"<desc>{escape(note)}</desc></wpt>\n"
        for a, b, name, note in zip(
            latitude, longitude, names, notes, strict=True
        )
    )
    path = Path(path)
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="watex" '
        'xmlns="http://www.topografix.com/GPX/1/1">\n'
        f"{marks}</gpx>\n",
        encoding="utf-8",
    )
    return path


def _judge(distance: Any, error: Any, required: Any) -> NDArray:
    """Compare a distance with the required one, with its error."""
    distance = np.asarray(distance, float)
    required = np.broadcast_to(required, distance.shape)
    return np.select(
        [
            required <= 0,
            distance < required,
            distance - _SURE * np.asarray(error) < required,
        ],
        [FAR, TOO_CLOSE, NOT_SURE],
        FAR,
    )


def _required(kinds: pd.Series, rules: BlastRules) -> NDArray:
    return np.select(
        [kinds == "building", kinds.isin(OTHERS)],
        [rules.house_distance, rules.other_distance],
        0.0,
    ).astype(float)


def _read_places(name: str, places: Any) -> pd.DataFrame:
    if not isinstance(places, pd.DataFrame):
        raise ValidationError(
            f"`{name}` must be a table. Got {type(places).__name__}."
        )
    table = places.reset_index(drop=True).copy()
    table.attrs = {}
    if "kind" not in table:
        raise ValidationError(f"`{name}` needs the column `kind`.")
    if "outline" not in table:
        if not {"easting", "northing"} <= set(table.columns):
            raise ValidationError(
                f"`{name}` needs the columns easting and northing (m)."
            )
        spots = table[["easting", "northing"]].to_numpy(float)
        if not np.isfinite(spots).all():
            raise ValidationError(
                f"`{name}` has a place without coordinates."
            )
        table["outline"] = [[spot[None]] for spot in spots]
        table["shape"] = "point"
    table["kind"] = table["kind"].astype(str).str.strip().str.lower()
    table["kind"] = table["kind"].replace(
        {"house": "building", "well": "water point"}
    )
    for column, usual in (("name", ""), ("source", "you")):
        if column not in table:
            table[column] = usual
        table[column] = table[column].fillna(usual).astype(str)
    if "place" not in table:
        table["place"] = np.arange(1, len(table) + 1)
    table["visited"] = False
    table["own_error"] = pd.to_numeric(
        table.get("error", pd.Series(np.nan, table.index))
    )
    keep = ["place", "kind", "name", "source", "visited", "own_error"]
    return table[[*keep, "shape", "outline"]]


def _apply_visit(
    table: pd.DataFrame, visited: Any, log: list[str]
) -> pd.DataFrame:
    if visited is None:
        return table
    if not isinstance(visited, pd.DataFrame):
        raise ValidationError(
            f"`visited` must be a table. Got {type(visited).__name__}."
        )
    number = (
        visited["place"]
        if "place" in visited
        else pd.Series(np.nan, visited.index)
    )
    old = visited[number.notna()]
    unknown = set(old.get("place", [])) - set(table["place"])
    if unknown:
        raise ValidationError(
            f"`visited` has places that are not in the table: "
            f"{sorted(unknown)}."
        )
    present = _read_present(old)
    gone = set(old.loc[present == 0, "place"]) if len(old) else set()
    seen = set(old.loc[present == 1, "place"]) if len(old) else set()
    table = table[~table["place"].isin(gone)].copy()
    table["visited"] = table["place"].isin(seen)
    new = visited[number.isna()]
    if len(new):
        new = _read_places(
            "visited", new.drop(columns="outline", errors="ignore")
        )
        new["place"] = table["place"].max() + 1 + np.arange(len(new))
        if new["place"].isna().any():
            new["place"] = np.arange(1, len(new) + 1)
        new["place"] = new["place"].astype(int)
        new["visited"] = True
        table = pd.concat([table, new], ignore_index=True)
    log.append(
        f"Visit: {len(seen)} places confirmed, {len(gone)} removed, "
        f"{len(new)} added."
    )
    return table.reset_index(drop=True)


def _read_present(table: pd.DataFrame) -> pd.Series:
    """Return 1 if the place is there, 0 if not, -1 if not said."""
    if "present" not in table:
        return pd.Series(1, table.index)
    words = {"true": 1, "yes": 1, "oui": 1, "1": 1, "1.0": 1}
    words |= {"false": 0, "no": 0, "non": 0, "0": 0, "0.0": 0}
    words |= {"": -1, "nan": -1, "none": -1}
    text = table["present"].astype(str).str.strip().str.lower()
    wrong = sorted(set(text) - set(words))
    if wrong:
        raise ValidationError(
            f"`present` must be yes, no or empty. Got {wrong}."
        )
    return text.map(words)
