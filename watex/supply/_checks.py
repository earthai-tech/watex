"""Find the wrong and doubtful values of a list of water points."""

from __future__ import annotations

import unicodedata
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from ..api.typing import NDArray
from ._exchange import _CODES, _DATES, _NUMBERS, _ORDER, _TEXTS

EARTH = 6_371_000.0  # radius, m
NUMBERS = {f.name: (f.low, f.high) for f in _NUMBERS.values()}
DATES = tuple(_DATES.values())
TEXTS = tuple(_TEXTS.values())
CODES = {_TEXTS[name]: codes for name, codes in _CODES.items()}
ORDER = tuple(
    (_NUMBERS[above].name, _NUMBERS[under].name)
    for above, under in _ORDER
)
# Wrong: the value is emptied. Doubtful: it is kept.
WRONG, DOUBTFUL = "wrong", "to check"

_WORDS = {
    "status": {
        "fonctionnel": "functional",
        "fonctionnelle": "functional",
        "en service": "functional",
        "working": "functional",
        "partiellement fonctionnel": "partially_functional",
        "non fonctionnel": "non_functional",
        "non fonctionnelle": "non_functional",
        "en panne": "non_functional",
        "panne": "non_functional",
        "casse": "non_functional",
        "hors service": "non_functional",
        "broken": "non_functional",
        "not working": "non_functional",
        "saisonnier": "seasonal",
        "abandonne": "abandoned",
        "inconnu": "unknown",
    },
    "type": {
        "forage": "borehole",
        "well": "hand_dug_well",
        "puits": "hand_dug_well",
        "source": "spring",
        "robinet": "tap",
        "borne fontaine": "standpipe",
        "eau de surface": "surface_water",
        "marigot": "surface_water",
        "riviere": "surface_water",
        "eau de pluie": "rainwater",
        "autre": "other",
    },
}
# One of these far from all the others often has another unit.
_COMPARED = (
    "flow",
    "depth",
    "static_level",
    "conductivity",
    "transmissivity",
)
_FEWEST = 8


class Issues:
    """The problems found, one row for each."""

    def __init__(self, sites: NDArray) -> None:
        self.sites = sites
        self.rows: list[dict[str, Any]] = []

    def add(
        self,
        where: Any,
        column: str,
        problem: str,
        advice: str,
        *,
        values: Any = None,
        level: str = DOUBTFUL,
    ) -> None:
        """Note a problem for the rows where ``where`` is true."""
        for i in np.flatnonzero(np.asarray(where, dtype=bool)):
            value = None if values is None else np.asarray(values)[i]
            self.rows.append(
                {
                    "row": i,
                    "site": self.sites[i],
                    "column": column,
                    "problem": problem,
                    "value": value,
                    "level": level,
                    "advice": advice,
                }
            )

    def table(self) -> pd.DataFrame:
        """Return the problems, the wrong values first."""
        names = [
            "row",
            "site",
            "column",
            "problem",
            "value",
            "level",
            "advice",
        ]
        out = pd.DataFrame(self.rows, columns=names)
        first = out["level"].ne(WRONG)
        order = np.lexsort((out["row"], first))
        return out.iloc[order].reset_index(drop=True)


def plain(text: Any) -> str:
    """Return a word in lower case, without accents or signs."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    for sign in "_-'":
        text = text.replace(sign, " ")
    return " ".join(text.lower().split())


def to_radians(frame: pd.DataFrame) -> NDArray:
    """Return latitude and longitude, as the tree of places wants."""
    return np.radians(frame[["latitude", "longitude"]].to_numpy())


def distance_to(frame: pd.DataFrame, place: NDArray) -> NDArray:
    """Return the distance to one place, latitude first (m)."""
    a = to_radians(frame)
    b = np.radians(place)
    half = np.sin((a - b) / 2) ** 2
    part = half[:, 0] + np.cos(a[:, 0]) * np.cos(b[0]) * half[:, 1]
    return 2 * EARTH * np.arcsin(np.sqrt(np.clip(part, 0, 1)))


def check_numbers(frame: pd.DataFrame, issues: Issues) -> None:
    """Empty the texts and the impossible values."""
    for name, (low, high) in NUMBERS.items():
        if name not in frame:
            continue
        given = frame[name]
        values = pd.to_numeric(given, errors="coerce").astype(float)
        # "<0.1" is a result of a laboratory, read with the analyses.
        small = given.astype(str).str.match(r"\s*[<≤]")
        issues.add(
            given.notna() & values.isna() & ~small,
            name,
            "not a number",
            "Write the number only, without its unit.",
            values=given,
            level=WRONG,
        )
        bad = (values < low) | (values > high) | np.isinf(values)
        issues.add(
            bad,
            name,
            "impossible value",
            "Look at the field sheet and at the unit.",
            values=values,
            level=WRONG,
        )
        frame[name] = values.mask(bad)


def check_codes(
    frame: pd.DataFrame, issues: Issues, own: dict[str, str]
) -> None:
    """Write the kinds and the states with the usual words."""
    for name, codes in CODES.items():
        if name not in frame:
            continue
        words = {plain(c): c for c in codes} | _WORDS.get(name, {})
        words |= {plain(w): c for w, c in own.items() if c in codes}
        given = frame[name]
        known = given.map(
            lambda v, w=words: None if pd.isna(v) else w.get(plain(v))
        )
        issues.add(
            given.notna() & known.isna(),
            name,
            "unknown word",
            f"Use one of: {', '.join(codes)}.",
            values=given,
            level=WRONG,
        )
        frame[name] = known.astype(object)


def check_dates(
    frame: pd.DataFrame, issues: Issues, old_after: float
) -> None:
    """Read the dates, and find the future and the old ones."""
    now = pd.Timestamp.now(tz="UTC")
    for name in DATES:
        if name not in frame:
            continue
        given = frame[name]
        dates = pd.to_datetime(
            given.astype("string"),
            utc=True,
            format="ISO8601",
            errors="coerce",
        )
        issues.add(
            given.notna() & dates.isna(),
            name,
            "unclear date",
            "Write it with the year first, such as 2026-12-22.",
            values=given,
            level=WRONG,
        )
        future = (dates > now + pd.Timedelta(days=1)).fillna(False)
        issues.add(
            future,
            name,
            "date in the future",
            "Look at the field sheet.",
            values=given,
            level=WRONG,
        )
        frame[name] = dates.mask(future)
    if "observed" in frame:
        age = (now - frame["observed"]).dt.days / 365.25
        issues.add(
            age > old_after,
            "observed",
            "old visit",
            "The state of the point can be different now. Visit it "
            "again.",
            values=frame["observed"].dt.strftime("%Y-%m-%d"),
        )


def check_places(
    frame: pd.DataFrame,
    issues: Issues,
    *,
    near: float,
    area: tuple[float, float, float, float] | None,
    centers: pd.DataFrame | None,
) -> None:
    """Find the missing, exchanged, far, rounded and double places."""
    pair = ["longitude", "latitude"]
    for name in pair:
        if name not in frame:
            frame[name] = np.nan
    x, y = (frame[n].copy() for n in pair)
    absent = x.isna() | y.isna()
    issues.add(
        absent, "longitude", "no place", "Measure it with a GPS."
    )
    zero = (x == 0) & (y == 0)
    issues.add(
        zero,
        "longitude",
        "place at 0, 0",
        "The GPS had no position yet. Measure it again.",
        level=WRONG,
    )
    frame.loc[zero, pair] = np.nan
    known = ~absent & ~zero
    if not known.any():
        return

    inside, turned = _look_around(x, y, known, area, centers)
    turned &= known & ~inside
    issues.add(
        turned,
        "longitude",
        "longitude and latitude exchanged",
        "Exchange the two values.",
        values=x,
        level=WRONG,
    )
    frame.loc[turned, pair] = np.nan
    issues.add(
        known & ~inside & ~turned,
        "longitude",
        "far from the area" if area is None else "outside the area",
        "Look at the sign and at the figures of the place.",
        values=x,
    )
    rough = known & ~turned
    for values in (x, y):
        rough &= np.isclose(values, values.round(2), atol=1e-9)
    issues.add(
        rough,
        "longitude",
        "rounded place",
        "Two decimals are about 1 km. Give at least five.",
        values=x,
    )
    _find_doubles(frame, issues, near)


def _look_around(
    x: pd.Series,
    y: pd.Series,
    known: pd.Series,
    area: tuple[float, float, float, float] | None,
    centers: pd.DataFrame | None,
) -> tuple[pd.Series, pd.Series]:
    """Say which places are in the area, as given and exchanged."""
    if area is not None:
        west, south, east, north = area
        return (
            x.between(west, east) & y.between(south, north),
            y.between(west, east) & x.between(south, north),
        )
    places = pd.DataFrame({"latitude": y, "longitude": x})
    group = places[known] if centers is None else centers
    middle = group[["latitude", "longitude"]].median().to_numpy()
    usual = np.quantile(distance_to(group, middle), 0.75)
    limit = max(5 * usual, 50_000.0)
    other = pd.DataFrame({"latitude": x, "longitude": y})
    possible = other["latitude"].abs() <= 90
    return (
        pd.Series(distance_to(places, middle) <= limit, x.index),
        pd.Series(distance_to(other, middle) <= limit, x.index)
        & possible,
    )


def _find_doubles(
    frame: pd.DataFrame, issues: Issues, near: float
) -> None:
    rows = np.flatnonzero(frame["latitude"].notna())
    if len(rows) < 2:
        return
    places = to_radians(frame.iloc[rows])
    found = BallTree(places, metric="haversine").query_radius(
        places, near / EARTH
    )
    for i, others in enumerate(found):
        before = sorted(int(j) for j in others if j < i)
        if before:
            where = np.zeros(len(frame), dtype=bool)
            where[rows[i]] = True
            twin = issues.sites[rows[before[0]]]
            issues.add(
                where,
                "site",
                "same place as another point",
                f"Less than {near:g} m from {twin}. If it is the "
                "same point, keep one row, or its flow counts twice.",
            )


def check_coherence(frame: pd.DataFrame, issues: Issues) -> None:
    """Compare the values of one point with each other."""
    for above, under in ORDER:
        if above in frame and under in frame:
            issues.add(
                frame[above] > frame[under],
                above,
                f"deeper than {under}",
                "One of the two depths is wrong.",
                values=frame[above],
            )
    if {"static_level", "depth"} <= set(frame):
        issues.add(
            frame["static_level"] > frame["depth"],
            "static_level",
            "deeper than depth",
            "One of the two depths is wrong.",
            values=frame["static_level"],
        )
    if {"static_level", "dynamic_level", "drawdown"} <= set(frame):
        found = frame["dynamic_level"] - frame["static_level"]
        away = (found - frame["drawdown"]).abs()
        issues.add(
            away > np.maximum(0.1 * frame["drawdown"], 0.2),
            "drawdown",
            "not the difference of the levels",
            "It must be the dynamic level less the static level.",
            values=frame["drawdown"],
        )
    if "status" in frame and "flow" in frame:
        issues.add(
            frame["status"].isin(["non_functional", "abandoned"])
            & (frame["flow"] > 0),
            "flow",
            "flow of a point that does not work",
            "It is not counted. Correct the state if it works.",
            values=frame["flow"],
        )
    for name in _COMPARED:
        if name not in frame:
            continue
        values = frame[name].where(frame[name] > 0)
        if values.notna().sum() < _FEWEST:
            continue
        logs = np.log10(values)
        away = logs - logs.median()
        spread = 1.4826 * away.abs().median()
        issues.add(
            away.abs() > max(1.0, 5 * spread),
            name,
            "very different from the other points",
            f"The middle value is {values.median():.3g}. Look at the "
            "unit.",
            values=values,
        )
