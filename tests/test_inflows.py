import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError


@pytest.fixture
def boreholes():
    return pd.DataFrame(
        {
            "Forage": list("ABCDE"),
            "Altération (m)": [20, 30, 25, 40, 10],
            "Totale (m)": [60, 70, 80, 65, 50],
            "AE (m)": ["42", "55 - 65", "61", "48", None],
            "Q (m3/h)": [2.0, 1.5, 4.0, 0.8, None],
        }
    )


def test_depth_by_hand(boreholes):
    model = wx.InflowDepth(share=0.8).fit(boreholes)
    # The dry borehole of 50 m leaves the count after 42 and 48 m.
    depth, met = model.curve_
    assert depth.tolist() == [42, 48, 55, 61]
    expected = [
        1 - 4 / 5,
        1 - 4 / 5 * 3 / 4,
        1 - 4 / 5 * 3 / 4 * 1 / 2,
        1,
    ]
    assert met == pytest.approx(expected)
    assert model.depth_ == 61
    assert model.median_depth_ == 55
    assert (model.n_dry_, model.n_inflows_) == (1, 5)


def test_table(boreholes):
    table = wx.InflowDepth().fit(boreholes).table_
    assert table["drilled"].sum() == 60 + 70 + 80 + 65 + 50
    assert table["n_inflows"].sum() == 5
    row = table[table["top"] == 60].iloc[0]
    # 10 m in B and C, 5 m in D, for the inflows at 61 and 65 m.
    assert row["drilled"] == 25
    assert row["inflows_per_100m"] == pytest.approx(8)


def test_below_the_weathered_zone(boreholes):
    model = wx.InflowDepth(below="weathered").fit(boreholes)
    assert model.curve_[0].tolist() == [8, 22, 25, 36]
    with pytest.raises(SurveyError, match="weathered"):
        wx.InflowDepth(below="weathered").fit(
            boreholes.drop(columns="Altération (m)")
        )


def test_share_never_reached(boreholes):
    boreholes.loc[2, ["AE (m)", "Q (m3/h)"]] = None
    model = wx.InflowDepth(share=0.9).fit(boreholes)
    assert np.isnan(model.depth_)
    assert any("less than the 90%" in t for t in model.fit_log_)


def test_unknown_inflow_is_not_dry(boreholes):
    boreholes.loc[0, "AE (m)"] = None
    model = wx.InflowDepth().fit(boreholes)
    assert model.n_boreholes_ == 4
    assert any("left out" in text for text in model.fit_log_)


def test_no_inflow(boreholes):
    boreholes[["AE (m)", "Q (m3/h)"]] = np.nan
    with pytest.raises(SurveyError, match="inflow"):
        wx.InflowDepth().fit(boreholes)


def test_reads_its_own_table_again(boreholes):
    once = wx.read_boreholes(boreholes)
    twice = wx.read_boreholes(once)
    pd.testing.assert_frame_equal(once, twice)


def test_plot(boreholes):
    ax = wx.InflowDepth().fit(boreholes).plot()
    low, high = ax.get_ylim()
    assert low > high
    names = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "80% at 61 m" in names
