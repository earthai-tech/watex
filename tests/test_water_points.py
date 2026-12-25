import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


def villages(**more):
    return pd.DataFrame(
        {
            "site": ["A", "Béoumi"],
            "longitude": [-5.28, -5.31],
            "latitude": [6.82, 6.84],
            "population": [800, 2000],
            **more,
        }
    )


def points(**more):
    return pd.DataFrame(
        {
            "site": ["P1", "P2", "P3", "P4"],
            "longitude": [-5.28012, -5.28112, -5.31021, -5.31131],
            "latitude": [6.82013, 6.82117, 6.84011, 6.84123],
            "status": ["functional"] * 4,
            "type": ["borehole"] * 4,
            "flow": [4.0, 2.0, 3.0, 1.0],
            **more,
        }
    )


def problems(model):
    table = model.issues_
    return set(zip(table["site"], table["problem"], strict=True))


def test_good_list_has_no_problem():
    table = points()
    before = table.copy()
    model = wx.WaterPoints().fit(table, villages())
    pd.testing.assert_frame_equal(table, before)
    assert model.issues_.empty
    assert set(model.status_) == {"no problem found"}
    out = model.villages_.set_index("site")
    assert out["flow"].tolist() == [6, 4]
    assert out["people_per_point"].tolist() == [400, 1000]
    # 0.00012 and 0.00013 degrees.
    assert out.loc["A", "distance"] == pytest.approx(20, abs=1)
    assert "quality_ratio" not in out
    assert model.not_analyzed_ == ["P1", "P2", "P3", "P4"]


@pytest.mark.parametrize(
    ("change", "site", "problem", "level"),
    [
        ({"site": ["P1", "P1", "P3", "P4"]}, "P1", "twice", "wrong"),
        ({"flow": [4, -2, 3, 1]}, "P2", "impossible", "wrong"),
        ({"flow": [4, "2 m3", 3, 1]}, "P2", "not a number", "wrong"),
        (
            {"status": ["functional", "?", None, None]},
            "P2",
            "unknown word",
            "wrong",
        ),
        (
            {"observed": ["2026-01-02", "02/01/2026", None, None]},
            "P2",
            "unclear date",
            "wrong",
        ),
        (
            {"observed": [None, "2199-01-01", None, None]},
            "P2",
            "future",
            "wrong",
        ),
        (
            {"observed": [None, "2009-01-01", None, None]},
            "P2",
            "old visit",
            "to check",
        ),
        (
            {"longitude": [0, 0, -5.31, -5.32], "latitude": 0},
            "P2",
            "0, 0",
            "wrong",
        ),
        (
            {"latitude": [6.82013, np.nan, 6.84011, 6.84123]},
            "P2",
            "no place",
            "to check",
        ),
        (
            {"longitude": [-5.28012, 5.28112, -5.31021, -5.31131]},
            "P2",
            "far from the area",
            "to check",
        ),
        (
            {
                "longitude": [-5.28012, -5.28013, -5.31021, -5.32],
                "latitude": [6.82013, 6.82013, 6.84011, 6.84123],
            },
            "P2",
            "same place",
            "to check",
        ),
        (
            {"static_level": [5, 70, 5, 5], "depth": 60},
            "P2",
            "deeper than depth",
            "to check",
        ),
        (
            {
                "static_level": 5,
                "dynamic_level": 15,
                "drawdown": [10, 3, 10, 10],
            },
            "P2",
            "difference of the levels",
            "to check",
        ),
        (
            {"status": ["functional", "En panne", None, None]},
            "P2",
            "does not work",
            "to check",
        ),
        (
            {"village": ["A", "Z", "beoumi", "Beoumi"]},
            "P2",
            "not in the table",
            "to check",
        ),
    ],
)
def test_each_problem_is_found(change, site, problem, level):
    model = wx.WaterPoints().fit(points(**change), villages())
    table = model.issues_
    found = table[
        table["problem"].str.contains(problem)
        & (table["site"] == site)
    ]
    assert found["level"].tolist()[:1] == [level]
    assert (found["advice"].str.len() > 0).all()


def test_exchanged_places_with_and_without_area():
    table = points()
    table.loc[1, ["longitude", "latitude"]] = [6.82117, -5.28112]
    for options, others in (
        ({}, villages()),
        ({"area": (-6, 6, -5, 7)}, None),
    ):
        model = wx.WaterPoints(**options).fit(table, others)
        expected = ("P2", "longitude and latitude exchanged")
        assert problems(model) == {expected}
        assert np.isnan(model.data_["longitude"][1])


def test_wrong_unit_is_found():
    n = 12
    table = pd.DataFrame(
        {
            "site": [f"P{i}" for i in range(n)],
            "longitude": -5.28123 + 0.00123 * np.arange(n),
            "latitude": 6.82013,
            "conductivity": [*np.linspace(200, 700, n - 1), 0.35],
        }
    )
    model = wx.WaterPoints().fit(table)
    assert problems(model) == {
        ("P11", "very different from the other points")
    }


def test_unknown_is_never_good():
    table = points(
        flow=[4, np.nan, 3, 1],
        status=["functional", "functional", "functional", None],
        nitrate=[10, 20, 10, np.nan],
    )
    out = wx.WaterPoints().fit(table, villages()).villages_
    assert out["flow_measured"].tolist() == [4, 3]
    assert "flow" not in out
    ratio = out["quality_ratio"].tolist()
    assert ratio[0] == pytest.approx(0.4)
    assert np.isnan(ratio[1])
    model = wx.WaterPoints(usual_flow={"borehole": 1.5})
    out = model.fit(table, villages()).villages_
    assert out["flow"][0] == 5.5
    assert np.isnan(out["flow"][1])
    # A bad analysis is an alert, whatever the other points say.
    bad = table.assign(nitrate=[10, 20, 75, np.nan])
    model = wx.WaterPoints().fit(bad, villages())
    assert model.villages_["quality_ratio"][1] == pytest.approx(1.5)
    assert model.alerts_["village"].tolist() == ["Béoumi"]


def test_states_of_the_points():
    table = points(
        status=[
            "partially_functional",
            "seasonal",
            "abandoned",
            "non functional",
        ]
    )
    model = wx.WaterPoints(partial=0.25).fit(table, villages())
    out = model.villages_.set_index("site")
    assert out["flow"].tolist() == [3, 0]
    assert out.loc["A", "dry_season"] == pytest.approx(1 / 3)
    assert out.loc["Béoumi", "people_per_point"] == 2000
    supply = wx.SupplyForecast(growth=3).fit(model.villages_)
    assert supply.risk_[1] == "deficit now"


def test_words_of_another_language():
    table = points(
        status=["Funcional", "averiado", "functional", "functional"],
        type=["pozo", "borehole", "borehole", "other"],
    )
    words = {
        "funcional": "functional",
        "Averiado": "non_functional",
        "pozo": "hand_dug_well",
    }
    model = wx.WaterPoints(words=words).fit(table)
    assert model.issues_["problem"].tolist() == [
        "flow of a point that does not work"
    ]
    assert model.data_["type"][0] == "hand_dug_well"
    with pytest.raises(ValidationError, match="must be one of"):
        wx.WaterPoints(words={"a": "b"}).fit(table)


def test_analyses_with_dates():
    lab = pd.DataFrame(
        {
            "site": ["P1", "P1", "P1", "P9"],
            "sampled": [
                "2020-01-01",
                "2026-01-01",
                "2026-06-01",
                "2026-06-01",
            ],
            "nitrate": [200, 60, 10, 90],
            "e_coli": [0, 0, 0, 5],
        }
    )
    model = wx.WaterPoints().fit(points(), villages(), lab)
    assert model.alerts_["site"].tolist() == ["P1"]
    assert model.alerts_["value"].tolist() == [60]
    assert "P9" in " ".join(model.fit_log_)
    germs = lab.assign(site="P2", nitrate=1, e_coli=3)
    model = wx.WaterPoints().fit(points(), villages(), germs)
    assert model.alerts_["substance"].tolist() == ["e_coli"]
    assert wx.PriorityIndex().fit(model.villages_).score_[0] > 0


def test_limits_and_impossible_analyses():
    table = points(fluoride=[1.2, 0.2, 0.2, 0.2])
    model = wx.WaterPoints(limits={"fluoride": 1}).fit(table)
    assert model.alerts_["ratio"].tolist() == [pytest.approx(1.2)]
    assert model.villages_ is None
    assert "name their village" in " ".join(model.fit_log_)


def test_points_without_village_are_said():
    far = points(longitude=[-5.28012, -5.2, -5.31021, -5.31131])
    model = wx.WaterPoints().fit(far, villages())
    assert ("P2", "no village near") in problems(model)
    assert "belong to no village: P2" in " ".join(model.fit_log_)
    table = points(village=["A", "A", "B", "B"])
    out = wx.WaterPoints().fit(table).villages_
    assert out["site"].tolist() == ["A", "B"]


def test_survey_has_priority():
    model = wx.WaterPoints().fit(
        points(), villages(distance=[700, np.nan], queue_time=[5, 40])
    )
    out = model.villages_
    assert out["distance"][0] == 700
    assert out["distance"][1] < 100
    assert out["queue_time"].tolist() == [5, 40]


def test_exchange_goes_both_ways(tmp_path):
    table = points(
        status=["fonctionnel", "en panne", "saisonnier", None],
        transmissivity=[1e-4, 2e-4, 3e-4, 4e-4],
        nitrate=["<0.5", 12, 60, 8],
        observed="2026-02-03",
    )
    first = wx.WaterPoints().fit(table)
    path = tmp_path / "wells.csv"
    file = wx.write_water4all(first.data_, path, country="CI")
    assert file["nitrate_mg_l"].iloc[0] == 0.25
    again = wx.WaterPoints().fit(path)
    np.testing.assert_allclose(
        again.data_["transmissivity"], table["transmissivity"]
    )
    assert again.data_["status"].tolist() == [
        "functional",
        "non_functional",
        "seasonal",
        "unknown",
    ]
    assert again.alerts_["site"].tolist() == ["P3"]


@pytest.mark.parametrize(
    ("options", "change", "message"),
    [
        ({"area": (1, 2, 3)}, {}, "west, south, east and north"),
        ({"area": (-5, 6, -6, 7)}, {}, "west, south"),
        ({"usual_flow": {"well": 1}}, {}, "must be one of"),
        ({"usual_flow": {"borehole": 0}}, {}, "more than 0"),
    ],
)
def test_errors(options, change, message):
    with pytest.raises((SurveyError, ValidationError), match=message):
        wx.WaterPoints(**options).fit(points(**change))
    with pytest.raises(SurveyError, match="needs the column 'site'"):
        wx.WaterPoints().fit(points().drop(columns="site"))
    lab = pd.DataFrame({"site": ["P1"], "nitrate": [1]})
    with pytest.raises(SurveyError, match="year first"):
        wx.WaterPoints().fit(
            points(), None, lab.assign(sampled="1/2/2026")
        )


def test_plots():
    model = wx.WaterPoints().fit(
        points(nitrate=[90, 1, 1, 1], observed="2001-01-01"),
        villages(),
    )
    assert model.plot().get_title(loc="left") == "Water points"
    ax = model.plot("problems")
    assert ax.get_yticklabels()[0].get_text() == "old visit"
    clean = wx.WaterPoints().fit(points())
    ax = clean.plot("problems")
    assert ax.get_title(loc="left") == "No problem found"
    nowhere = points().drop(columns=["longitude", "latitude"])
    with pytest.raises(ValidationError, match="No point has a place"):
        wx.WaterPoints().fit(nowhere).plot()
