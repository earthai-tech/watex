"""Checks on field data and parameters.

Generic array checks come from scikit-learn. This module adds what is
specific to surveys. Each message says how to fix the problem.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Hashable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike, NDArray
from ..compat.sklearn import closest
from ..exceptions import SurveyError, ValidationError

__all__ = [
    "check_option",
    "check_series",
    "find_column",
    "find_columns",
    "match_columns",
    "normalize_name",
    "short",
]

# WATex name: other spellings found in field files, already normalized.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "station": ("stations", "pk", "sta", "position", "pos"),
    "resistivity": (
        "rho",
        "rhoa",
        "roa",
        "resapprho",
        "res",
        "appres",
        "appresistivity",
        "apparentresistivity",
        "rescalc",
        "rescal",
        "rescac",
        "resistivite",
        "résistivité",
        "resistiviteapparente",
        "résistivitéapparente",
    ),
    "line": (
        "lines",
        "profil",
        "profils",
        "profile",
        "ligne",
        "layon",
        "layons",
    ),
    "sounding": ("soundings", "ves", "sondage", "sondages"),
    "current": ("i", "courant", "intensite", "intensité"),
    "voltage": ("vp", "dv", "deltav", "tension"),
    "chargeability": (
        "chg",
        "chargeabilite",
        "chargeabilité",
    ),
    "potential": (
        "sp",
        "v",
        "mv",
        "ps",
        "voltage",
        "selfpotential",
        "potentiel",
    ),
    # "AB" alone is not here: it can mean the full or the half spacing.
    "ab2": ("ab/2",),
    "mn2": ("mn/2",),
    "easting": ("east", "x", "utmx", "xcollar", "collarx"),
    "northing": ("north", "y", "utmy", "ycollar", "collary"),
    "longitude": ("lon", "long"),
    "latitude": ("lat",),
    "x": ("distance", "station", "position", "pk", "chainage", "里程"),
    "elevation": (
        "z",
        "zcollar",
        "collarz",
        "rl",
        "elev",
        "altitude",
        "alt",
        "height",
        "topography",
        "高程",
    ),
    "shot": ("source", "src", "sx", "shotx", "tir"),
    "geophone": ("receiver", "rec", "gx", "geophonex", "trace"),
    "shot_depth": ("sourcedepth", "depthshot"),
    "time": ("t", "temps", "duree", "durée", "arrival"),
    "drawdown": ("s", "rabattement", "rab"),
    "water_level": (
        "waterlevel",
        "level",
        "dynamiclevel",
        "niveau",
        "niveaudynamique",
        "nd",
    ),
    "site": (
        "sites",
        "borehole",
        "boreholes",
        "well",
        "forage",
        "id",
        "name",
        "nom",
        "village",
        "villages",
    ),
    # What a well met, one row for each part of it.
    "top": ("from", "depthfrom", "topdepth"),
    "bottom": ("to", "depthto", "bottomdepth"),
    "target": ("leachate", "saturated", "wet", "lixiviat", "sature"),
    # The table of a drilling campaign.
    "district": (
        "sousprefecture",
        "souspréfectures",
        "souspréfecture",
    ),
    "formation": ("formationgéologique", "formationgeologique"),
    "weathered": (
        "altération",
        "alteration",
        "altérites",
        "alterites",
        "weatheredthickness",
    ),
    "bedrock": ("socle", "rock"),
    "inflow": ("ae", "arrivéesdeau", "arrivéedeau", "inflows"),
    "static_level": (
        "ns",
        "niveaustatique",
        "staticlevel",
        "staticwaterlevel",
        "swl",
    ),
    "pump_x": ("pumpx", "xpump", "pumpedx", "xpumped"),
    "pump_depth": (
        "pumpdepth",
        "depthpump",
        "pumpeddepth",
        "depthpumped",
        "côtepompe",
        "cotepompe",
    ),
    "depth": ("profondeur", "prof", "totale", "profondeurtotale"),
    "flow": (
        "q",
        "rate",
        "pumpingrate",
        "debit",
        "débit",
        "qairlift",
        "discharge",
        "streamflow",
    ),
    # Rivers.
    "date": (
        "datetime",
        "dates",
        "timestamp",
        "time",
        "temps",
        "horodate",
        "dateheure",
        "datetimeutc",
    ),
    "concentration": (
        "ssc",
        "mes",
        "css",
        "tss",
        "spm",
        "concentrationmes",
        "mesconcentration",
        "matieresensuspension",
        "matièresensuspension",
        "suspendedsediment",
        "suspendedsedimentconcentration",
    ),
    "rain": (
        "rainfall",
        "pluie",
        "precipitation",
        "precipitations",
        "précipitations",
    ),
    # Villages and their water points.
    "population": ("pop", "inhabitants", "habitants", "people"),
    "growth": (
        "growthrate",
        "populationgrowth",
        "croissance",
        "tauxdecroissance",
    ),
    "litres": ("litresperperson", "lpcd", "litresparpersonne"),
    "decline": ("flowdecline", "yielddecline", "baisse"),
    "hours": (
        "pumpinghours",
        "hoursperday",
        "hoursperdayopen",
        "heures",
        "heuresparjour",
    ),
    "dry_season": ("dryseasonshare", "saisonseche", "saisonsèche"),
    "outage_days": (
        "outagedayslast12mo",
        "outages",
        "joursdepanne",
        "pannes",
    ),
    "queue_time": ("queueminutes", "peakqueueminutes", "attente"),
    "collection_time": (
        "collectiontimeminutes",
        "tempsdecollecte",
    ),
    "people_per_point": ("usersperpoint", "personnesparpoint"),
    # Water analyses. "NO3-N" is not here: it is not in mg/L of NO3.
    "calcium": ("ca", "ca2+", "ca++", "ca+2"),
    "magnesium": ("mg", "mg2+", "mg++", "mg+2", "magnésium"),
    "sodium": ("na", "na+"),
    "potassium": ("k", "k+"),
    "bicarbonate": (
        "hco3",
        "bicarbonates",
        "hydrogenocarbonate",
        "hydrogénocarbonates",
    ),
    "carbonate": ("co3", "co32", "carbonates"),
    "chloride": ("cl", "chlorure", "chlorures", "chlorides"),
    "sulfate": ("so4", "so42", "sulfates", "sulphate"),
    "nitrate": ("no3", "nitrates"),
    "nitrite": ("no2", "nitrites"),
    "ammonium": ("nh4", "nh4+"),
    "fluoride": ("f", "fluor", "fluorure", "fluorures"),
    "alkalinity": ("alk", "totalalkalinity", "alcalinite", "tac"),
    "ph": (),
    "conductivity": (
        "ec",
        "ce",
        "cond",
        "conductivite",
        "conductivité",
    ),
    "tds": ("totaldissolvedsolids", "std"),
    "turbidity": ("turb", "turbidite", "turbidité"),
    "e_coli": ("ecoli", "escherichiacoli"),
    "aluminium": ("al", "aluminum"),
    "antimony": ("sb", "antimoine"),
    "arsenic": ("as",),
    "barium": ("ba", "baryum"),
    "boron": ("b", "bore"),
    "cadmium": ("cd",),
    "chromium": ("cr", "chrome"),
    "copper": ("cu", "cuivre"),
    "iron": ("fe", "fer"),
    "lead": ("pb", "plomb"),
    "manganese": ("mn", "manganèse"),
    "mercury": ("hg", "mercure"),
    "nickel": ("ni",),
    "selenium": ("se", "sélénium"),
    "uranium": ("u",),
    "zinc": ("zn",),
    "beryllium": ("be", "béryllium"),
    "cobalt": ("co",),
    "lithium": ("li",),
    "molybdenum": ("mo", "molybdène", "molybdene"),
    "vanadium": ("v",),
    "cyanide": ("cn", "cyanure", "cyanures", "totalcyanide"),
    # The free chlorine that stays after the disinfection.
    "chlorine": (
        "freechlorine",
        "residualchlorine",
        "chlore",
        "chlorelibre",
        "chloreresiduel",
        "chlorerésiduel",
    ),
    "suspended_solids": ("tss", "mes", "suspendedsolids"),
}


def check_option(
    value: Any, options: Collection[Any], name: str
) -> Any:
    """Return ``value`` if it is one of ``options``."""
    if isinstance(value, Hashable) and value in options:
        return value
    raise ValidationError(
        f"`{name}` must be one of {', '.join(map(repr, options))}, "
        f"got {value!r}.{closest(value, options)}"
    )


def check_series(
    values: ArrayLike,
    name: str,
    *,
    min_size: int = 1,
    positive: bool = False,
    increasing: bool = False,
) -> NDArray[np.float64]:
    """Return a new one-dimensional array of finite numbers.

    Parameters
    ----------
    values : array-like
        The input is never modified.
    name : str
        Name shown in error messages.
    min_size : int, default=1
        Smallest number of values accepted.
    positive : bool, default=False
        Require values greater than zero.
    increasing : bool, default=False
        Require each value to be greater than the previous one.
    """
    try:
        out = np.array(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise SurveyError(
            f"`{name}` must contain numbers only. {error}"
        ) from error
    if out.ndim != 1:
        raise SurveyError(
            f"`{name}` must have one dimension, got {out.ndim}."
        )
    if out.size < min_size:
        raise SurveyError(
            f"`{name}` needs at least {min_size} values, got "
            f"{out.size}."
        )
    _reject(~np.isfinite(out), out, name, "missing or infinite")
    if positive:
        _reject(out <= 0, out, name, "zero or negative")
    if increasing:
        _reject(
            np.diff(out, prepend=-np.inf) <= 0,
            out,
            name,
            "not increasing",
        )
    return out


def _reject(
    bad: NDArray, values: NDArray, name: str, problem: str
) -> None:
    where = np.flatnonzero(bad)
    if where.size:
        i = where[0]
        raise SurveyError(
            f"`{name}` has {where.size} value(s) that are {problem}. "
            f"The first one is {values[i]:g}, at row {i + 1}."
        )


def normalize_name(name: Any) -> str:
    """Return a column name in lower case, letters and digits only.

    The unit in brackets is removed. A slash is kept, as in "ab/2".

    Examples
    --------
    >>> from watex.utils.validation import normalize_name
    >>> normalize_name("Easting (m)")
    'easting'
    """
    text = re.sub(r"\(.*?\)|\[.*?\]", "", str(name)).lower()
    return re.sub(r"[\s_.\-\ufeff]", "", text)


def match_columns(
    frame: pd.DataFrame,
    required: Sequence[str],
    optional: Sequence[str] = (),
    *,
    columns: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Select the columns WATex needs and give them their WATex names.

    Parameters
    ----------
    frame : DataFrame
        Field data. It is not modified.
    required, optional : sequence of str
        WATex names to look for.
    columns : mapping, optional
        ``{your name: WATex name}``. It takes priority over detection.

    Returns
    -------
    selected : DataFrame
        A copy with the columns found.
    log : list of str
        One sentence for each column that was renamed automatically.
    """
    found, log = find_columns(
        frame, required, optional, columns=columns
    )
    return pd.DataFrame(
        {n: frame[c] for n, c in found.items()}
    ).copy(), log


def find_columns(
    frame: pd.DataFrame,
    required: Sequence[str],
    optional: Sequence[str] = (),
    *,
    columns: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Return ``{WATex name: your name}`` and a log."""
    wanted = [*required, *optional]
    available = ", ".join(map(str, frame.columns)) or "none"
    found: dict[str, Any] = {}
    log: list[str] = []

    for given, name in (columns or {}).items():
        check_option(name, wanted, "columns")
        if given not in frame.columns:
            raise SurveyError(
                f"Column {given!r} not found. Columns are: "
                f"{available}."
            )
        if name in found:
            raise SurveyError(f"Two columns are given for {name!r}.")
        found[name] = given

    used = set(found.values())
    for name in wanted:
        if name in found:
            continue
        if name in frame.columns:
            found[name] = name
            continue
        spellings = {
            normalize_name(name),
            *COLUMN_ALIASES.get(name, ()),
        }
        matches = [
            c
            for c in frame.columns
            if c not in used and normalize_name(c) in spellings
        ]
        if len(matches) > 1:
            raise SurveyError(
                f"Several columns could be {name!r}: "
                f"{', '.join(map(str, matches))}. Choose one with "
                f"columns={{{matches[0]!r}: {name!r}}}."
            )
        if matches:
            found[name] = matches[0]
            log.append(f"Column {matches[0]!r} was read as {name!r}.")
        elif name in required:
            raise SurveyError(
                f"Column {name!r} not found. Columns are: "
                f"{available}. Name it with "
                f"columns={{'your column': {name!r}}}."
            )

    return {n: found[n] for n in wanted if n in found}, log


def known_name(column: Any) -> str:
    """Return the WATex name of a column, or its simple name."""
    text = normalize_name(column)
    for name, others in COLUMN_ALIASES.items():
        if text == normalize_name(name) or text in others:
            return name
    return text


def find_column(frame: pd.DataFrame, name: str, option: str) -> Any:
    """Return the column, whatever its capitals and accents."""
    if name in frame:
        return name
    for column in frame:
        if normalize_name(column) == normalize_name(name):
            return column
    raise SurveyError(
        f"Column {name!r} not found. Columns are: "
        f"{', '.join(map(str, frame.columns))}. Name it with "
        f"`{option}`."
    )


def short(value: float) -> str:
    """Write a number with three digits, without an exponent."""
    return f"{float(f'{value:.3g}'):g}"
