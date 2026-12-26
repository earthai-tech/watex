import sys

import numpy as np
import pandas as pd
import pytest

from watex.exceptions import (
    DependencyError,
    SurveyError,
    ValidationError,
)
from watex.utils import geo
from watex.utils.optional import import_optional
from watex.utils.units import to_si
from watex.utils.validation import (
    check_option,
    check_series,
    match_columns,
)


def test_check_series_returns_a_copy():
    source = np.array([1.0, 2.0])
    out = check_series(source, "x")
    out[0] = 9
    assert source[0] == 1


@pytest.mark.parametrize(
    "values, options, message",
    [
        (["a"], {}, "numbers only"),
        ([[1.0]], {}, "one dimension"),
        ([1.0], {"min_size": 3}, "at least 3 values, got 1"),
        ([1.0, np.nan], {}, "missing or infinite.*row 2"),
        (
            [1.0, 0.0],
            {"positive": True},
            "zero or negative.*is 0, at row 2",
        ),
        (
            [1.0, 3.0, 3.0],
            {"increasing": True},
            "not increasing.*row 3",
        ),
    ],
)
def test_check_series_messages(values, options, message):
    with pytest.raises(SurveyError, match=message):
        check_series(values, "x", **options)


def test_check_option():
    assert (
        check_option("theis", ["theis", "cooper_jacob"], "method")
        == "theis"
    )
    with pytest.raises(ValidationError, match="Did you mean 'theis'"):
        check_option("thies", ["theis", "cooper_jacob"], "method")
    with pytest.raises(ValidationError):
        check_option(["theis"], ["theis"], "method")


def test_match_columns_reads_real_headers():
    # Headers of the Gbalo files of WATex 0.3.3, one with a byte order
    # mark.
    erp = pd.DataFrame(
        [[0, 1.0, 2.0, 3]],
        columns=["\ufeffstation", "easting(m)", "northing(m)", "rho"],
    )
    out, log = match_columns(
        erp,
        ["resistivity"],
        ["station", "easting", "northing", "latitude"],
    )
    assert list(out) == [
        "resistivity",
        "station",
        "easting",
        "northing",
    ]
    assert "Column 'rho' was read as 'resistivity'." in log
    ves, _ = match_columns(
        pd.DataFrame({"AB/2": [1], "MN/2": [0.4]}), ["ab2", "mn2"]
    )
    assert list(ves) == ["ab2", "mn2"]


def test_match_columns_does_not_change_input():
    frame = pd.DataFrame({"resistivity": [1.0]})
    out, log = match_columns(frame, ["resistivity"])
    out.loc[0, "resistivity"] = 9
    assert frame.loc[0, "resistivity"] == 1 and log == []


def test_match_columns_explicit_names_win():
    frame = pd.DataFrame({"rho": [1], "SE1": [2]})
    out, log = match_columns(
        frame, ["resistivity"], columns={"SE1": "resistivity"}
    )
    assert out["resistivity"].tolist() == [2] and log == []


@pytest.mark.parametrize(
    "columns, given, message",
    [
        (
            ["a", "b"],
            None,
            "'resistivity' not found. Columns are: a, b",
        ),
        (
            ["rho", "rhoa"],
            None,
            "Several columns could be 'resistivity'",
        ),
        (["a"], {"z": "resistivity"}, "'z' not found"),
        (["a"], {"a": "resistivty"}, "Did you mean 'resistivity'"),
        (
            ["a", "b"],
            {"a": "resistivity", "b": "resistivity"},
            "Two columns",
        ),
    ],
)
def test_match_columns_messages(columns, given, message):
    frame = pd.DataFrame([[1] * len(columns)], columns=columns)
    with pytest.raises(ValidationError, match=message):
        match_columns(frame, ["resistivity"], columns=given)


def test_units():
    np.testing.assert_allclose(to_si([1, 2], "min"), [60, 120])
    assert to_si(1, "L/s") == 1e-3
    assert isinstance(to_si(1, "h"), float)
    with pytest.raises(ValidationError, match="Did you mean 'm3/h'"):
        to_si(1, "m3/hr")


def test_missing_optional_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyproj", None)
    with pytest.raises(
        DependencyError, match=r'pip install "watex\[geo\]"'
    ):
        geo.to_latlon([5e5], [1e6], epsg=32630)


def test_broken_package_is_not_reported_as_missing(
    tmp_path, monkeypatch
):
    (tmp_path / "watex_broken.py").write_text("import watex_not_there")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ModuleNotFoundError) as info:
        import_optional("watex_broken", purpose="Test")
    assert not isinstance(info.value, DependencyError)


def test_utm_zone():
    assert geo.utm_epsg(-33.9, 18.4) == 32734
    assert geo.utm_epsg(0, 180) == 32660
    with pytest.raises(ValidationError, match="swapped"):
        geo.utm_epsg(120, 5)


def test_utm_round_trip():
    pytest.importorskip("pyproj")
    lat, lon = [9.50, 9.51], [-6.49, -6.48]
    easting, northing, epsg = geo.to_utm(lat, lon)
    assert epsg == 32629
    # One hundredth of a degree is about 1.1 km in both directions
    # here.
    assert 1500 < geo.distance_along(easting, northing)[-1] < 1600
    np.testing.assert_allclose(
        geo.to_latlon(easting, northing, epsg=epsg), [lat, lon]
    )


def test_one_point_stays_an_array():
    """pyproj 3.6 warned, and gave a number."""
    pytest.importorskip("pyproj")
    east, north, epsg = geo.to_utm([6.5], [-5.2])
    assert east.shape == north.shape == (1,)
    latitude, longitude = geo.to_latlon(east, north, epsg=epsg)
    assert latitude.shape == longitude.shape == (1,)
    np.testing.assert_allclose(
        [latitude[0], longitude[0]], [6.5, -5.2], atol=1e-8
    )


def test_distance_and_bearing():
    np.testing.assert_allclose(
        geo.distance_along([0, 3, 3], [0, 4, 5]), [0, 5, 6]
    )
    assert geo.bearing([0, 1], [0, 0]) == 90
    assert geo.bearing([0, -1], [0, 0]) == 270
    with pytest.raises(ValidationError):
        geo.bearing([1, 1], [2, 2])


def test_angles():
    assert geo.parse_angle("-3° 30'") == -3.5
    assert geo.parse_angle("3°30,6'O") == pytest.approx(-3.51)
    assert geo.parse_angle(6.5) == 6.5
    for wrong in ("north", "3° 75'"):
        with pytest.raises(ValidationError):
            geo.parse_angle(wrong)
