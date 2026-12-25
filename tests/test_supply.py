import json

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import (
    NotFittedError,
    SurveyError,
    ValidationError,
)
from watex.supply import _exchange


def villages(**more):
    return pd.DataFrame(
        {
            "site": ["A", "B", "C", "D"],
            "population": [800, 2000, 2600, np.nan],
            "flow": [6.0, 5.8, 4.0, 5.0],
            **more,
        }
    )


NO_ERROR = dict.fromkeys(
    ("population", "litres", "flow", "growth", "decline"), 0
)


def test_forecast_against_the_exact_answer():
    model = wx.SupplyForecast(
        growth=3, decline=2, litres=20, hours=8, errors=NO_ERROR
    ).fit(villages())
    table = model.forecast_.set_index(["site", "year"])
    # 2000 people, 20 litres, 3 years of 3%.
    assert table.loc[("B", 3), "need"] == pytest.approx(40 * 1.03**3)
    assert table.loc[("B", 3), "capacity"] == pytest.approx(
        5.8 * 8 * 0.98**3
    )
    left = np.log(5.8 * 8 / 40) / np.log(1.03 / 0.98)
    assert model.years_left_[1] == pytest.approx(left)
    assert model.years_left_[2] == 0
    assert np.isnan(model.years_left_[3])
    # The flow to add covers the need exactly when nothing is unsure.
    extra = (52 * 1.03**5 - 32 * 0.98**5) / 8
    assert model.extra_flow_[2] == pytest.approx(extra)
    assert model.risk_.tolist() == [
        "enough",
        "deficit expected",
        "deficit now",
        "not enough data",
    ]
    assert "not mean that they have enough" in " ".join(model.fit_log_)


def test_forecast_chance_against_the_normal_law():
    from scipy.stats import norm

    errors = {**NO_ERROR, "population": 0.1, "flow": 0.2}
    model = wx.SupplyForecast(
        growth=3, errors=errors, n_draws=100_000
    ).fit(villages())
    ratio = np.log(40 * 1.03**5 / (5.8 * 8))
    expected = norm.cdf(ratio / np.hypot(0.1, 0.2))
    assert model.deficit_chance_[1] == pytest.approx(
        expected, abs=0.01
    )


def test_forecast_uses_the_columns():
    table = villages(
        growth=[1, 2, np.nan, 3],
        dry_season=[1, 0.5, 1, 1],
        **{"Outage days": [0, 73, 0, 0]},
    )
    model = wx.SupplyForecast(growth=4, errors=NO_ERROR).fit(table)
    now = model.forecast_.query("site == 'B' and year == 0")
    assert now["capacity"].item() == pytest.approx(5.8 * 8 * 0.5 * 0.8)
    assert model.data_["growth"].tolist() == [1, 2, 4, 3]
    assert "`growth` is 4 for the 1 village" in " ".join(
        model.fit_log_
    )
    assert model.predict([10])["year"].unique().tolist() == [0, 10]


def test_forecast_never_ends_without_growth():
    errors = {**NO_ERROR, "flow": 0.05}
    model = wx.SupplyForecast(growth=0, errors=errors).fit(villages())
    assert model.years_left_[0] == np.inf
    assert model.risk_[0] == "enough"
    assert model.to_frame().shape == (4, 7)


@pytest.mark.parametrize(
    ("options", "change", "message"),
    [
        ({}, {}, "growth of the population is not known"),
        ({"growth": 3, "horizons": (0,)}, {}, "years must be"),
        ({"growth": 3, "errors": {"flow": -1}}, {}, "zero or more"),
        ({"growth": 3, "errors": {"rain": 1}}, {}, "must be one of"),
        ({"growth": 3}, {"population": 0}, "more than 0"),
        ({"growth": 3}, {"dry_season": 1.2}, "between 0 and 1"),
        ({"growth": 3}, {"flow": "a lot"}, "numbers only"),
        ({"growth": 3}, {"site": "A"}, "twice"),
        ({"growth": 3}, {"flow": np.nan}, "No village has both"),
    ],
)
def test_forecast_errors(options, change, message):
    with pytest.raises((SurveyError, ValidationError), match=message):
        wx.SupplyForecast(**options).fit(villages().assign(**change))


def survey():
    return pd.DataFrame(
        {
            "site": ["A", "B", "C", "D"],
            "distance": [0, 1000, 500, np.nan],
            "queue_time": [0, 60, 30, np.nan],
            "dry_season": [1, 0, 0.5, 0.2],
        }
    )


def test_priority_scores():
    index = wx.PriorityIndex(n_first=1).fit(survey())
    # The same mark everywhere: the weights have no effect.
    np.testing.assert_allclose(index.score_[:3], [0, 100, 50])
    np.testing.assert_allclose(
        index.marks_["dry_season"], [0, 1, 0.5, 0.8]
    )
    assert index.first_chance_[1] == 1
    row = index.ranking_.loc["D"]
    assert row["status"] == "not enough data"
    assert row["measure_next"] == "distance, queue_time"
    # What is not known widens the interval.
    assert row["high"] - row["low"] > 30
    assert index.data_share_[3] == pytest.approx(1 / 3)


def test_priority_weights():
    table = survey().iloc[:3].assign(cost=[100, 0, 0])
    index = wx.PriorityIndex(
        criteria={"cost": (0, 100)},
        weights={"cost": 9},
        weight_doubt=0,
        n_first=1,
    ).fit(table)
    np.testing.assert_allclose(index.score_, [75, 25, 12.5])
    unsure = wx.PriorityIndex(
        criteria={"cost": (0, 100)}, weights={"cost": 3}, n_first=1
    ).fit(table)
    # At equal score, the weights decide who is first.
    assert 0.3 < unsure.first_chance_[0] < 0.7


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"criteria": {"distance": (5, 5)}}, "two different"),
        ({"criteria": {"cost": (0, 5)}}, "no value for 'cost'"),
        ({"weights": {"distance": 0}}, "more than 0"),
        ({"weights": {"litres": 1}}, "no value for 'litres'"),
        ({"weight_doubt": -1}, "from 0 to 3"),
        ({"min_data": 2}, "from 0 to 1"),
        ({"n_first": 0}, "number from 1"),
    ],
)
def test_priority_errors(options, message):
    with pytest.raises((SurveyError, ValidationError), match=message):
        wx.PriorityIndex(**options).fit(survey())
    with pytest.raises(SurveyError, match="at least two columns"):
        wx.PriorityIndex().fit(survey()[["site", "distance"]])


def test_forecast_goes_to_the_priority():
    forecast = wx.SupplyForecast(growth=3).fit(villages())
    table = survey().merge(forecast.to_frame(), on="site")
    index = wx.PriorityIndex().fit(table)
    assert "deficit_chance" in index.marks_
    assert np.isnan(index.marks_.loc["D", "deficit_chance"])


def test_plots():
    import matplotlib.pyplot as plt

    model = wx.SupplyForecast(growth=3).fit(villages())
    ax = model.plot()
    assert [t.get_text() for t in ax.get_yticklabels()][0] == "C"
    assert "no data" in [t.get_text() for t in ax.texts]
    model.plot("site", site="B")
    with pytest.raises(ValidationError, match="nothing to draw"):
        model.plot("site", site="D")
    wx.PriorityIndex().fit(survey()).plot()
    plt.close("all")
    with pytest.raises(NotFittedError):
        wx.SupplyForecast().plot()


def wells(**more):
    return pd.DataFrame(
        {
            "site": ["F1", "F2"],
            "longitude": [-6.4823, -6.51],
            "latitude": [9.5237, 9.61],
            "depth": [62.0, 55.0],
            "flow": [5.8, np.nan],
            **more,
        }
    )


def pumped(**options):
    time = np.geomspace(1, 600, 20)
    depth = 2 + 0.6 * np.log(time)
    table = pd.DataFrame({"time": time, "drawdown": depth})
    return wx.PumpingTest(method="cooper_jacob").fit(
        table, pumping_rate=6, **options
    )


@pytest.mark.parametrize("suffix", [".csv", ".geojson"])
def test_exchange_round_trip(tmp_path, suffix):
    path = tmp_path / f"wells{suffix}"
    table = wells(
        transmissivity=[4e-4, 1e-4],
        type=["borehole", "hand_dug_well"],
        test_date=["2026-02-03", None],
        contact_name=["x", "y"],
    )
    file = wx.write_water4all(table, path, country="ci")
    assert file["transmissivity_m2_day"].iloc[0] == pytest.approx(
        34.56
    )
    assert "contact_name" not in path.read_text(encoding="utf-8")
    assert "contact_name" in " ".join(file.attrs["log"])
    back = wx.read_water4all(path)
    assert back["country"].tolist() == ["CI", "CI"]
    assert back["status"].tolist() == ["unknown"] * 2
    assert back["type"].tolist() == table["type"].tolist()
    for name in ("longitude", "latitude", "flow", "transmissivity"):
        np.testing.assert_allclose(back[name], table[name])


def test_exchange_results():
    test = pumped()
    ves = wx.VerticalSounding(n_layers=3).fit(
        wx.datasets.load_boundiali(sounding="SE4")
    )
    lab = pd.DataFrame(
        {"site": ["F1", "F2"], "pH": [6.8, 7.1], "EC": [320, 410]}
    )
    water = wx.WaterQuality().fit(lab)
    file = wx.write_water4all(
        wells(),
        results={"F1": [test, ves, water], "F2": water},
        country="CI",
    ).set_index("external_id")
    first = file.loc["F1"]
    assert first["transmissivity_m2_day"] == pytest.approx(
        test.transmissivity_ * 86400, rel=1e-3
    )
    assert first["discharge_m3_h"] == 6
    assert first["duration_minutes"] == 600
    assert first["specific_capacity_m3_h_m"] == pytest.approx(
        6 / first["drawdown_m"], rel=1e-3
    )
    assert first["geoelectric_depth_to_bedrock_m"] == pytest.approx(
        ves.depth_[-1], rel=1e-3
    )
    assert file["ec_us_cm"].tolist() == [320, 410]
    # The level of another borehole is not the drawdown of this one.
    far = wx.write_water4all(
        wells(), results={"F1": pumped(radius=20)}, country="CI"
    )
    assert "drawdown_m" not in far


def test_exchange_rounds_the_places():
    file = wx.write_water4all(
        wells(), country="CI", coordinates="5 km"
    )
    assert file["longitude"].tolist() == [-6.5, -6.5]
    assert file["latitude"].tolist() == [9.5, 9.6]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"latitude": 95}, "not possible"),
        ({"longitude": np.nan}, "needs its longitude"),
        ({"pump_depth": 80}, "deeper than `total_depth_m`"),
        ({"static_level": 9, "dynamic_level": 5}, "deeper than"),
        ({"ph": 15}, "not possible"),
        ({"type": "forage"}, "must be one of"),
        ({"test_date": "2999-01-01"}, "future"),
        ({"test_date": "yesterday"}, "must contain dates"),
        ({"total_depth_m": 60}, "Two columns"),
        ({"country": "Ivory"}, "two letters"),
        ({"site": "F1"}, "twice"),
    ],
)
def test_exchange_checks(change, message):
    with pytest.raises((SurveyError, ValidationError), match=message):
        wx.write_water4all(wells(**change), country="CI")


def test_exchange_errors(tmp_path):
    with pytest.raises(SurveyError, match="two letters"):
        wx.write_water4all(wells())
    with pytest.raises(ValidationError, match="must be one of"):
        wx.write_water4all(wells(), tmp_path / "a.xlsx", country="CI")
    with pytest.raises(ValidationError, match="not in the table"):
        wx.write_water4all(
            wells(), results={"F9": pumped()}, country="CI"
        )
    line = wx.ResistivityProfiling()
    with pytest.raises(ValidationError, match="no place"):
        wx.write_water4all(wells(), results={"F1": line}, country="CI")
    with pytest.raises(ValidationError, match="https"):
        wx.read_water4all("http://example.org/api")
    with pytest.raises(SurveyError, match="FeatureCollection"):
        wx.read_water4all({"type": "Point"})
    with pytest.raises(SurveyError, match="no water point"):
        wx.read_water4all(
            {"type": "FeatureCollection", "features": []}
        )
    path = tmp_path / "bad.json"
    path.write_text("{")
    with pytest.raises(SurveyError, match="not a JSON"):
        wx.read_water4all(path)


def test_exchange_reads_the_public_map(monkeypatch):
    feature = {
        "type": "Feature",
        "id": "W4A-CI-WP-00000001",
        "geometry": {"type": "Point", "coordinates": [-5.3, 6.8]},
        "properties": {
            "publicId": "W4A-CI-WP-00000001",
            "countryCode": "CI",
            "waterPointType": "borehole",
            "operationalStatus": "functional",
            "verificationLevel": "gold",
            "observedAt": None,
            "publishedAt": "2026-10-01T00:00:00Z",
        },
    }
    answer = {
        "type": "FeatureCollection",
        "features": [feature] * 1500,
    }
    asked = []
    monkeypatch.setattr(
        _exchange,
        "_download",
        lambda a: asked.append(a) or json.loads(json.dumps(answer)),
    )
    address = "https://example.org/api/public/water-points?country=CI"
    points = wx.read_water4all(address)
    assert asked == [address]
    answer["features"] = []
    with pytest.raises(SurveyError, match="no public water point"):
        wx.read_water4all(address)
    first = points.iloc[0]
    assert first["site"] == "W4A-CI-WP-00000001"
    assert (first["longitude"], first["latitude"]) == (-5.3, 6.8)
    assert first["verification"] == "gold"
    log = " ".join(points.attrs["log"])
    assert "can be its limit" in log
    assert "Do not drill" in log


def test_scenarios_against_the_exact_answer():
    model = wx.SupplyForecast(
        growth=3, decline=2, errors=NO_ERROR
    ).fit(villages())
    changes = {
        "dry": {"flow_part": 0.5},
        "borehole": {"add_flow": {"C": 4}, "from_year": 2},
        "people": {"more_growth": 1, "litres": {"B": 40}},
    }
    table = model.scenarios(changes, years=[1, 5]).set_index(
        ["scenario", "site", "year"]
    )
    now = table.loc["as now"]
    for site in "ABC":
        exact = model.predict([5]).set_index(["site", "year"])
        assert now.loc[(site, 5), "coverage"] == pytest.approx(
            exact.loc[(site, 5), "coverage"]
        )
        assert table.loc[
            ("dry", site, 5), "capacity"
        ] == pytest.approx(now.loc[(site, 5), "capacity"] / 2)
    new = table.loc["borehole"]["capacity"] - now["capacity"]
    assert new.loc[("C", 1)] == 0
    assert new.loc[("C", 5)] == pytest.approx(4 * 8 * 0.98**3)
    assert new.loc[("B", 5)] == 0
    need = table.loc["people"]["need"]
    assert need.loc[("B", 5)] == pytest.approx(80 * 1.04**5)
    assert need.loc[("A", 5)] == pytest.approx(16 * 1.04**5)
    assert np.isnan(now.loc[("D", 5), "deficit_chance"])
    ax = model.plot("scenarios", changes=changes)
    assert ax.get_title(loc="left").endswith("in 5 years")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"rain": 1}, "must be one of"),
        ({"flow_part": 2}, "not possible"),
        ({"add_flow": {"Z": 1}}, "must be one of"),
        ({"from_year": 2}, "needs `add_flow`"),
    ],
)
def test_scenario_errors(change, message):
    model = wx.SupplyForecast(growth=3).fit(villages())
    with pytest.raises(ValidationError, match=message):
        model.scenarios({"x": change})
    with pytest.raises(ValidationError, match="always there"):
        model.scenarios({"as now": {}})
    with pytest.raises(ValidationError, match="Give the scenarios"):
        model.plot("scenarios")


def later(n=600, more_people=1.0):
    """Villages that follow what the forecast supposes."""
    random = np.random.default_rng(3)
    people = random.uniform(500, 4000, n)
    flow = people * 0.02 / 8 * random.uniform(0.7, 1.8, n)
    first = pd.DataFrame(
        {
            "site": [f"v{i}" for i in range(n)],
            "population": people,
            "flow": flow,
        }
    )

    def noise(error):
        return np.exp(error * random.normal(size=n))

    growth = 1 + (3 + 0.5 * random.normal(size=n)) / 100
    loss = 1 - np.clip(1 + random.normal(size=n), 0, 95) / 100
    # The error of the litres is a part of the need too.
    second = first.assign(
        year=3,
        population=people
        * noise(0.1)
        * noise(0.15)
        * growth**3
        * more_people,
        flow=flow * noise(0.2) * loss**3,
    )
    return first, second


def test_compare_with_a_later_survey():
    first, second = later()
    model = wx.SupplyForecast(growth=3, decline=1, n_draws=1000)
    model.fit(first)
    scores = model.compare_with(second).attrs["scores"]
    assert scores["inside"] == pytest.approx(0.9, abs=0.04)
    assert scores["brier"] < 0.75 * scores["brier_same_chance"]
    wrong = model.compare_with(later(more_people=1.6)[1])
    assert wrong.attrs["scores"]["inside"] < 0.6
    assert "too sure" in " ".join(wrong.attrs["log"])


def test_compare_with_yes_or_no():
    model = wx.SupplyForecast(growth=3).fit(villages())
    seen = pd.DataFrame(
        {
            "site": ["A", "C", "D", "Z"],
            "year": [0, 5, 5, 5],
            "deficit": [0, 1, 1, 0],
        }
    )
    table = model.compare_with(seen)
    assert table["site"].tolist() == ["A", "C", "D"]
    assert table["inside"].isna().all()
    # D has no population, so its chance is not known.
    assert table.attrs["scores"]["villages"] == 2
    assert table.attrs["scores"]["brier"] < 0.01
    for change, message in (
        ({"year": np.nan}, "column 'year'"),
        ({"deficit": 3}, "must be 0 or 1"),
        ({"site": list("WXYZ")}, "No village"),
    ):
        with pytest.raises(SurveyError, match=message):
            model.compare_with(seen.assign(**change))
    with pytest.raises(SurveyError, match="'population' and 'flow'"):
        model.compare_with(seen.drop(columns="deficit"))


def test_priority_reasons_and_map():
    index = wx.PriorityIndex(weight_doubt=0).fit(survey())
    total = index.reasons_.sum(axis=1)
    np.testing.assert_allclose(total[:3], index.score_[:3])
    ranking = index.ranking_
    assert ranking.loc["B", "main_problem"] == "distance"
    assert ranking.loc["A", "main_problem"] == ""
    assert ranking.loc["B", ["rank_low", "rank_high"]].tolist() == [
        1,
        1,
    ]
    assert index.plot(view="reasons").get_xlim() == (0, 100)
    with pytest.raises(ValidationError, match="needs the columns"):
        index.plot(view="map")
    placed = survey().assign(
        longitude=[-5.1, -5.2, -5.3, -5.4], latitude=6.8
    )
    ax = wx.PriorityIndex(n_first=2).fit(placed).plot(view="map")
    assert [t.get_text()[:2] for t in ax.texts] == ["1.", "2."]


def test_priority_says_when_a_problem_counts_twice():
    way = np.arange(10.0)
    table = pd.DataFrame(
        {
            "site": list("abcdefghij"),
            "distance": 100 * way,
            "collection_time": 5 * way + 1,
            "outage_days": [3, 9, 1, 40, 2, 8, 30, 5, 7, 4],
        }
    )
    log = " ".join(wx.PriorityIndex().fit(table).fit_log_)
    assert "`distance` and `collection_time`" in log
    assert "counts twice" in log
    assert log.count("counts twice") == 1
