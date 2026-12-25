from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Iterable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ..api.typing import SurveyLike
from ..base import BaseSurveyModel
from ..exceptions import SurveyError, ValidationError
from ..geophysics.ves import VerticalSounding
from ..hydrogeology import PumpingTest
from ..io._table import read_table
from ..utils.units import to_si
from ..utils.validation import check_option, normalize_name
from ..water import WaterQuality


class _Field(NamedTuple):
    #: Name in WATex.
    name: str
    low: float = 0.0
    high: float = np.inf
    #: Multiply a WATex value by this to get that of the platform.
    factor: float = 1.0


# Names and units of the database of WATER4ALL-Africa.
_NUMBERS = {
    "longitude": _Field("longitude", -180, 180),
    "latitude": _Field("latitude", -90, 90),
    "elevation_m": _Field("elevation", -500, 9000),
    "installation_year": _Field("installation_year", 1800, 2200),
    "total_depth_m": _Field("depth"),
    "casing_diameter_mm": _Field("casing_diameter"),
    "screen_top_m": _Field("screen_top"),
    "screen_bottom_m": _Field("screen_bottom"),
    "pump_installation_depth_m": _Field("pump_depth"),
    "static_water_level_m_bgl": _Field("static_level"),
    "dynamic_water_level_m_bgl": _Field("dynamic_level"),
    "duration_minutes": _Field("test_duration"),
    "discharge_m3_h": _Field("flow"),
    "drawdown_m": _Field("drawdown"),
    "transmissivity_m2_day": _Field("transmissivity", factor=86400),
    "specific_capacity_m3_h_m": _Field("specific_capacity"),
    "ph": _Field("ph", 0, 14),
    "ec_us_cm": _Field("conductivity"),
    "turbidity_ntu": _Field("turbidity"),
    "temperature_c": _Field("temperature", -5, 100),
    "free_chlorine_mg_l": _Field("free_chlorine"),
    "tds_mg_l": _Field("tds"),
    "nitrate_mg_l": _Field("nitrate"),
    "geoelectric_depth_to_bedrock_m": _Field("rock_depth"),
    "bedrock_resistivity_ohm_m": _Field("rock_resistivity"),
    "queue_minutes": _Field("queue_time"),
    "collection_time_minutes": _Field("collection_time"),
}
_TEXTS = {
    "external_id": "site",
    "country_code": "country",
    "water_point_type": "type",
    "operational_status": "status",
    "aquifer_type": "aquifer_type",
    "lithology_summary": "lithology",
}
_DATES = {
    "observed_at": "observed",
    "drilling_date": "drilling_date",
    "test_date": "test_date",
    "sampled_at": "sampled",
}
_CODES = {
    "water_point_type": (
        "borehole",
        "hand_dug_well",
        "spring",
        "tap",
        "standpipe",
        "surface_water",
        "rainwater",
        "other",
    ),
    "operational_status": (
        "functional",
        "partially_functional",
        "non_functional",
        "seasonal",
        "abandoned",
        "unknown",
    ),
    "aquifer_type": (
        "weathered_basement",
        "fractured_basement",
        "weathered_fractured",
        "sedimentary",
        "alluvial",
        "other",
        "unknown",
    ),
}
# (shallow, deep): the second one can not be above the first one.
_ORDER = (
    ("screen_top_m", "screen_bottom_m"),
    ("screen_bottom_m", "total_depth_m"),
    ("pump_installation_depth_m", "total_depth_m"),
    ("static_water_level_m_bgl", "dynamic_water_level_m_bgl"),
)
# The public address of the map writes these names in another way.
_PUBLIC = {
    "public_id": "site",
    "verification_level": "verification",
    "published_at": "published",
}
_GRIDS = {"exact": None, "1 km": 0.01, "5 km": 0.05}
_FORMATS = (".csv", ".geojson")
# The map gives this number of points when no limit is asked.
_PAGE = 1500


def write_water4all(
    sites: SurveyLike,
    path: str | PathLike[str] | None = None,
    *,
    results: Mapping[str, BaseSurveyModel | Iterable[BaseSurveyModel]]
    | None = None,
    country: str | None = None,
    coordinates: str = "exact",
) -> pd.DataFrame:
    """Prepare water points for the WATER4ALL-Africa platform.

    The names, the units and the codes become those of the platform,
    and the values are checked as it does. Nothing is sent: you add
    the file yourself on the website.

    Parameters
    ----------
    sites : str, path-like or DataFrame
        One row for each water point, with ``site``, ``longitude`` and
        ``latitude`` in degrees. The Notes list the other columns.
    path : str or path-like, optional
        File to write, ``.csv`` or ``.geojson``.
    results : dict, optional
        For each site, its fitted :class:`~watex.PumpingTest`,
        :class:`~watex.VerticalSounding` or
        :class:`~watex.WaterQuality`, alone or in a list. They have
        priority over the table.
    country : str, optional
        Code of two letters for all the sites, such as ``"CI"``.
        Needed if the table has no column ``country``.
    coordinates : {"exact", "1 km", "5 km"}, default="exact"
        How precise the places in the file are.

    Returns
    -------
    DataFrame
        What the file holds. ``frame.attrs["log"]`` says which columns
        were left out.

    Notes
    -----
    Other columns, with the units of WATex: ``type`` (``"borehole"``
    by default), ``status``, ``depth``, ``screen_top``,
    ``screen_bottom``, ``pump_depth``, ``static_level``,
    ``dynamic_level``, ``drawdown`` and ``rock_depth`` (m), ``flow``
    (m3/h), ``specific_capacity`` (m3/h for each metre),
    ``transmissivity`` (m2/s), ``conductivity`` (µS/cm), ``ph``,
    ``turbidity`` (NTU), ``temperature`` (°C), ``tds`` and ``nitrate``
    (mg/L), ``aquifer_type``, ``lithology``, ``observed``,
    ``drilling_date``, ``test_date``, ``sampled``. The names of the
    platform, such as ``total_depth_m``, are read too.

    Only these columns go to the file. A name, a telephone number or
    an e-mail in another column is never written. Look at
    ``lithology`` yourself, because it is free text.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> wells = pd.DataFrame(
    ...     {
    ...         "site": ["F1"],
    ...         "longitude": [-6.482],
    ...         "latitude": [9.523],
    ...         "depth": [62],
    ...         "flow": [5.8],
    ...         "owner_phone": ["0102030405"],
    ...     }
    ... )
    >>> file = wx.write_water4all(wells, country="CI")
    >>> file[["total_depth_m", "discharge_m3_h"]].iloc[0].tolist()
    [62.0, 5.8]
    >>> "owner_phone" in file
    False
    """
    check_option(coordinates, _GRIDS, "coordinates")
    if path is not None:
        path = Path(path)
        check_option(path.suffix.lower(), _FORMATS, "path")
    table, log = read_table(sites)
    out, left = _to_platform(table)
    if left:
        log.append(f"Columns that were left out: {', '.join(left)}.")
    if "external_id" not in out:
        raise SurveyError("The table needs the column 'site'.")
    out["external_id"] = out["external_id"].astype(str)
    twice = out["external_id"].duplicated()
    if twice.any():
        raise SurveyError(
            f"The site {out['external_id'][twice].iloc[0]!r} is there "
            "twice."
        )
    _add_results(out, results or {}, log)
    if "country_code" not in out:
        out["country_code"] = None
    if country is not None:
        out["country_code"] = out["country_code"].fillna(country)
    if "water_point_type" not in out:
        out["water_point_type"] = "borehole"
    if "operational_status" not in out:
        out["operational_status"] = "unknown"
    out["operational_status"] = out["operational_status"].fillna(
        "unknown"
    )
    _check(out)

    grid = _GRIDS[coordinates]
    if grid is not None:
        for name in ("longitude", "latitude"):
            out[name] = (np.round(out[name] / grid) * grid).round(4)
        log.append(f"The places are rounded to about {coordinates}.")
    names = [*_TEXTS, *_NUMBERS, *_DATES]
    out = out[[n for n in names if n in out and out[n].notna().any()]]
    if path is not None:
        if path.suffix.lower() == ".csv":
            out.to_csv(path, index=False, encoding="utf-8")
        else:
            path.write_text(
                json.dumps(_to_geojson(out), ensure_ascii=False),
                encoding="utf-8",
            )
    out.attrs["log"] = log
    return out


def read_water4all(
    source: str | PathLike[str] | Mapping[str, Any],
) -> pd.DataFrame:
    """Read water points of the WATER4ALL-Africa platform.

    Parameters
    ----------
    source : str, path-like or dict
        A file of the platform or of :func:`write_water4all`
        (``.csv``, ``.geojson`` or ``.json``), the address of its
        public map, ending with ``/api/public/water-points``, or a
        GeoJSON that is already read.

    Returns
    -------
    DataFrame
        One row for each water point, with the names and the units of
        WATex: ``site``, ``longitude``, ``latitude``, ``type``,
        ``status``, ``flow`` (m3/h), ``transmissivity`` (m2/s)...
        ``frame.attrs["log"]`` says what to check.

    Notes
    -----
    The places of the public map can be rounded to 1 or 5 km. Do not
    use them to choose a drilling point.

    Examples
    --------
    >>> import watex as wx
    >>> point = {
    ...     "type": "Feature",
    ...     "geometry": {"type": "Point", "coordinates": [-6.48, 9.5]},
    ...     "properties": {
    ...         "publicId": "W4A-CI-WP-00000001",
    ...         "operationalStatus": "functional",
    ...     },
    ... }
    >>> points = {"type": "FeatureCollection", "features": [point]}
    >>> wx.read_water4all(points)[["site", "status"]].iloc[0].tolist()
    ['W4A-CI-WP-00000001', 'functional']
    """
    log: list[str] = []
    if isinstance(source, Mapping):
        table = _from_geojson(source)
    elif str(source).startswith("https://"):
        table = _from_geojson(_download(str(source)))
        if len(table) >= _PAGE and len(table) % 500 == 0:
            log.append(
                f"The address gave {len(table)} points, which can be "
                "its limit. Ask for a country or a smaller area."
            )
        log.append(
            "The public places can be rounded to 1 or 5 km. Do not "
            "drill at these coordinates."
        )
    elif str(source).startswith("http://"):
        raise ValidationError("Use an address that starts with https.")
    elif Path(source).suffix.lower() in (".geojson", ".json"):
        text = Path(source).read_text(encoding="utf-8-sig")
        try:
            table = _from_geojson(json.loads(text))
        except json.JSONDecodeError as error:
            raise SurveyError(
                f"{Path(source).name!r} is not a JSON file. {error}"
            ) from error
    else:
        table = pd.read_csv(source)
    if table.empty:
        raise SurveyError(
            "The platform answered, but it has no public water point "
            "there yet."
            if str(source).startswith("https://")
            else "There is no water point."
        )

    out = pd.DataFrame(index=table.index)
    known = {
        **_TEXTS,
        **_DATES,
        **_PUBLIC,
        **{n: f.name for n, f in _NUMBERS.items()},
    }
    for column in table:
        name = _snake(column)
        if name not in known or known[name] in out:
            continue
        values = table[column]
        if name in _NUMBERS:
            values = _numbers(values, name) / _NUMBERS[name].factor
        out[known[name]] = values
    if "site" not in out:
        raise SurveyError(
            "The file has no `public_id` and no `external_id`, so it "
            "does not come from the platform."
        )
    out.attrs["log"] = log
    return out


def _to_platform(
    table: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Give their platform names and units to the known columns."""
    ours: dict[str, tuple[str, float]] = {}
    for target, name in {**_TEXTS, **_DATES}.items():
        ours[normalize_name(name)] = ours[normalize_name(target)] = (
            target,
            1.0,
        )
    for target, field in _NUMBERS.items():
        ours[normalize_name(field.name)] = (target, field.factor)
        ours[normalize_name(target)] = (target, 1.0)
    out, left = pd.DataFrame(index=table.index), []
    for column in table:
        target, factor = ours.get(normalize_name(column), ("", 1.0))
        if not target:
            left.append(str(column))
            continue
        if target in out:
            raise SurveyError(
                f"Two columns give {target!r}. Keep only one."
            )
        out[target] = (
            _numbers(table[column], target) * factor
            if target in _NUMBERS
            else table[column]
        )
    return out, left


def _numbers(values: pd.Series, name: str) -> pd.Series:
    try:
        return values.astype(float)
    except (TypeError, ValueError):
        raise SurveyError(
            f"`{name}` must contain numbers only. Leave the cell "
            "empty when the value is not known."
        ) from None


def _add_results(
    out: pd.DataFrame, results: Mapping[str, Any], log: list[str]
) -> None:
    """Write the results of the fitted objects in their rows."""
    place = {site: i for i, site in out["external_id"].items()}
    for site, models in results.items():
        if str(site) not in place:
            raise ValidationError(
                f"`results` has the site {site!r}, which is not in "
                "the table."
            )
        if isinstance(models, BaseSurveyModel):
            models = [models]
        for model in models:
            for name, value in _measured(model, str(site)).items():
                if not np.isfinite(value):
                    continue
                field = _NUMBERS[name]
                if name not in out:
                    out[name] = np.nan
                before = out.loc[place[str(site)], name]
                value = float(value * field.factor)
                if np.isfinite(before) and not np.isclose(
                    before, value, rtol=0.05
                ):
                    log.append(
                        f"{site}: `{name}` of the table, "
                        f"{before:.4g}, was replaced by the result "
                        f"{value:.4g}."
                    )
                out.loc[place[str(site)], name] = float(f"{value:.4g}")


def _measured(model: Any, site: str) -> dict[str, float]:
    """Return the values of a fitted object, in the WATex units."""
    if isinstance(model, PumpingTest):
        model.summary()  # It must be fitted.
        found = {"transmissivity_m2_day": model.transmissivity_}
        if model.method != "recovery":
            minutes = to_si(1, model.time_unit) / 60
            end = model.data_["time"].max() * minutes
            flow = model._rate * 3600
            found |= {"duration_minutes": end, "discharge_m3_h": flow}
            if model._radius is None:
                deep = float(model.data_["drawdown"].iloc[-1])
                found["drawdown_m"] = deep
                if deep > 0:
                    found["specific_capacity_m3_h_m"] = flow / deep
        return found
    if isinstance(model, VerticalSounding):
        model.summary()
        if not len(model.depth_):
            return {}
        return {
            "geoelectric_depth_to_bedrock_m": model.depth_[-1],
            "bedrock_resistivity_ohm_m": model.resistivity_[-1],
        }
    if isinstance(model, WaterQuality):
        model.summary()
        rows = np.flatnonzero(model.site_.astype(str) == site)
        if len(model.site_) == 1:
            rows = np.array([0])
        if len(rows) != 1:
            raise ValidationError(
                f"The analyses must have one row for {site!r}, found "
                f"{len(rows)}."
            )
        sample = model.data_.iloc[rows[0]]
        names = {
            "ph": "ph",
            "ec_us_cm": "conductivity",
            "turbidity_ntu": "turbidity",
            "nitrate_mg_l": "nitrate",
        }
        found = {n: sample.get(c, np.nan) for n, c in names.items()}
        return {**found, "tds_mg_l": model.tds_[rows[0]]}
    raise ValidationError(
        f"A {type(model).__name__} has no place on the platform. Give "
        "a PumpingTest, a VerticalSounding or a WaterQuality."
    )


def _check(out: pd.DataFrame) -> None:
    """Refuse what the platform would refuse."""
    site = out["external_id"]
    for name in ("longitude", "latitude"):
        if name not in out or out[name].isna().any():
            where = (
                site[out[name].isna()].iloc[0] if name in out else ""
            )
            raise SurveyError(
                f"Each site needs its {name}, in degrees."
                + (f" {where!r} has none." if where else "")
            )
    codes = out["country_code"]
    bad = ~codes.astype(str).str.fullmatch("[A-Za-z]{2}")
    if bad.any():
        raise SurveyError(
            f"The country of {site[bad].iloc[0]!r} must be a code of "
            "two letters. Give it with `country`, such as 'CI'."
        )
    out["country_code"] = codes.str.upper()
    for name, field in _NUMBERS.items():
        if name not in out:
            continue
        wrong = (out[name] < field.low) | (out[name] > field.high)
        if wrong.any():
            raise SurveyError(
                f"`{name}` is {out[name][wrong].iloc[0]:g} for "
                f"{site[wrong].iloc[0]!r}, which is not possible."
            )
    for above, under in _ORDER:
        if above in out and under in out:
            wrong = out[above] > out[under]
            if wrong.any():
                raise SurveyError(
                    f"`{above}` is deeper than `{under}` for "
                    f"{site[wrong].iloc[0]!r}."
                )
    for name, options in _CODES.items():
        for value in out[name].dropna() if name in out else ():
            check_option(value, options, name)
    today = pd.Timestamp.now(tz="UTC")
    for name in _DATES:
        if name not in out:
            continue
        try:
            # 03/02 is not the same day in every country.
            dates = pd.to_datetime(
                out[name], utc=True, format="ISO8601"
            )
        except pd.errors.OutOfBoundsDatetime:
            raise SurveyError(
                f"`{name}` has a date too far in the past or in "
                "the future."
            ) from None
        except (TypeError, ValueError):
            raise SurveyError(
                f"`{name}` must contain dates such as 2026-12-22, "
                "with the year first."
            ) from None
        if (dates > today + pd.Timedelta(days=1)).any():
            raise SurveyError(f"`{name}` has a date in the future.")
        out[name] = dates.dt.strftime("%Y-%m-%d")


def _to_geojson(out: pd.DataFrame) -> dict[str, Any]:
    features = []
    for row in out.to_dict("records"):
        place = [row.pop("longitude"), row.pop("latitude")]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": place},
                "properties": {
                    k: v for k, v in row.items() if pd.notna(v)
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _from_geojson(content: Any) -> pd.DataFrame:
    if (
        not isinstance(content, Mapping)
        or content.get("type") != "FeatureCollection"
    ):
        raise SurveyError("The JSON must be a FeatureCollection.")
    rows = []
    for feature in content.get("features", []):
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Point":
            raise SurveyError("Each water point must be a Point.")
        longitude, latitude = geometry["coordinates"][:2]
        rows.append(
            {
                **(feature.get("properties") or {}),
                "longitude": longitude,
                "latitude": latitude,
            }
        )
    return pd.DataFrame(rows)


def _download(address: str) -> Any:
    request = urllib.request.Request(
        address, headers={"User-Agent": "watex"}
    )
    with urllib.request.urlopen(request, timeout=60) as answer:
        return json.loads(answer.read().decode("utf-8"))


def _snake(name: Any) -> str:
    """Return ``public_id`` for ``publicId``."""
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", str(name)).lower()
