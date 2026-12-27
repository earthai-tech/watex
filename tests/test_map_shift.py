"""The shift between a map and the GPS."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import watex as wx
from watex.exceptions import SurveyError, ValidationError

SHIFT = np.array([12.0, -7.0])
REAL = np.array([[0, 0], [400, 100], [150, 500], [600, 450]], float)


def marks(gps, on_map=None):
    table = pd.DataFrame(gps, columns=["easting", "northing"])
    if on_map is not None:
        table[["map_easting", "map_northing"]] = on_map
    return table


def roads(spots, source="OpenStreetMap"):
    """Two roads that cross at each spot."""
    lines = []
    for x, y in spots:
        lines.append([[x - 40, y], [x, y], [x + 40, y]])
        lines.append([[x, y - 40], [x, y], [x, y + 40]])
    return pd.DataFrame(
        {
            "kind": "road",
            "source": source,
            "shape": "line",
            "outline": [[np.array(line, float)] for line in lines],
        }
    )


def test_exact_shift():
    found = wx.MapShift().fit(marks(REAL + SHIFT, REAL))
    assert_allclose(found.shift_, SHIFT)
    assert_allclose(found.shift_error_, np.sqrt(34) / 2)
    assert_allclose(found.map_error_, np.sqrt(34 / 4 + 9))
    assert found.is_shifted_
    assert (found.marks_["status"] == "good").all()


def test_circle_holds_the_truth():
    random = np.random.default_rng(1)
    inside = []
    for _ in range(300):
        gps = REAL + SHIFT + random.normal(0, np.sqrt(34), REAL.shape)
        found = wx.MapShift(chance=1e-6).fit(marks(gps, REAL))
        away = np.linalg.norm(found.shift_ - SHIFT)
        inside.append(away <= 2.45 * found.shift_error_)
    assert 0.92 <= np.mean(inside) <= 1


def test_small_shift_is_said():
    found = wx.MapShift().fit(marks(REAL + [2, 1], REAL))
    assert not found.is_shifted_
    assert any("not larger" in note for note in found.fit_log_)


def test_wrong_mark():
    gps = REAL + SHIFT
    gps[2] += (45, 0)
    found = wx.MapShift().fit(
        marks(gps, REAL).assign(name=list("abcd"))
    )
    assert_allclose(found.shift_, SHIFT)
    assert found.marks_["status"].tolist().count("measure again") == 1
    assert found.fit_log_[-1] == "Measure again: c."


def test_marks_that_disagree():
    gps = REAL + [[0, 0], [80, 0], [0, 80], [-80, 0]]
    with pytest.raises(SurveyError, match="do not agree"):
        wx.MapShift().fit(marks(gps, REAL))


def test_large_errors_are_seen():
    gps = REAL + [[12, 0], [-12, 0], [0, 12], [0, -12]]
    found = wx.MapShift(chance=1e-9).fit(marks(gps, REAL))
    # The four gaps are 12 m: 576 m2 for 6 free numbers.
    assert_allclose(found.shift_error_, np.sqrt(576 / 6) / 2)


def test_other_datum():
    found = wx.MapShift().fit(marks(REAL + [120, 90], REAL))
    assert any("datum" in note for note in found.fit_log_)


def test_crossings_are_found():
    places = roads([*REAL, (900, 900)])
    found = wx.MapShift().fit(marks(REAL + SHIFT), places)
    assert_allclose(found.shift_, SHIFT)
    assert_allclose(
        found.marks_[["map_easting", "map_northing"]], REAL
    )


def test_two_shifts_are_possible():
    # The same crossings, 40 m farther.
    places = roads([*REAL, *(REAL + [40, 0])])
    with pytest.raises(SurveyError, match="More than one shift"):
        wx.MapShift().fit(marks(REAL + [20, 0]), places)


def test_no_crossing():
    with pytest.raises(SurveyError, match="Fewer than 3"):
        wx.MapShift().fit(marks(REAL + 5000), roads(REAL))
    alone = roads(REAL).iloc[:1]
    with pytest.raises(SurveyError, match="no crossing"):
        wx.MapShift().fit(marks(REAL), alone)
    with pytest.raises(SurveyError, match="no road"):
        wx.MapShift().fit(marks(REAL), alone.assign(kind="water"))


def test_correct_one_source():
    places = pd.concat(
        [roads(REAL), roads([(900, 900)], source="Google")],
        ignore_index=True,
    )
    places.attrs["crs"] = 32630
    found = wx.MapShift().fit(marks(REAL + SHIFT), places)
    moved = found.correct(places)
    assert moved.attrs == places.attrs
    assert_allclose(
        moved["outline"][0][0], places["outline"][0][0] + SHIFT
    )
    assert_allclose(moved["outline"][9][0], places["outline"][9][0])
    assert_allclose(moved["error"][:8], found.map_error_)
    assert moved["error"][8:].isna().all()
    assert "error" not in places
    with pytest.raises(ValidationError, match="No place comes"):
        found.correct(places, source="Bing")


def test_corrected_places_change_the_distance():
    houses = pd.DataFrame(
        {"kind": ["house"], "easting": [500], "northing": [50]}
    )
    found = wx.MapShift().fit(marks(REAL + SHIFT, REAL))
    square = [(0, 0), (100, 0), (100, 100), (0, 100)]
    near = wx.BlastSurroundings().fit(square, found.correct(houses))
    assert_allclose(near.places_["distance"], 412)
    assert_allclose(
        near.places_["error"], np.hypot(5, found.map_error_)
    )


@pytest.mark.parametrize(
    ("table", "error", "text"),
    [
        ([1, 2], ValidationError, "must be a table"),
        (pd.DataFrame({"x": [1]}), ValidationError, "easting"),
        (marks(REAL[:2]), SurveyError, "3 marks or more"),
        (marks(REAL), ValidationError, "map_easting"),
        (marks(REAL * np.nan), ValidationError, "no coordinates"),
    ],
)
def test_wrong_marks(table, error, text):
    with pytest.raises(error, match=text):
        wx.MapShift().fit(table)


def test_wrong_places():
    with pytest.raises(ValidationError, match="load_places"):
        wx.MapShift().fit(marks(REAL), marks(REAL))


def test_plot():
    gps = REAL + SHIFT
    gps[2] += (45, 0)
    ax = wx.MapShift().fit(marks(gps, REAL)).plot()
    assert ax.get_xlabel() == "To the east (m)"
    plt.close(ax.figure)
