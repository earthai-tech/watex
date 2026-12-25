import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


def answers(**more):
    return pd.DataFrame(
        {
            "village": ["A"] * 6 + ["B"] * 6,
            "people": [4, 8, 5, 6, 3, 7] * 2,
            "source": ["forage"] * 5 + ["marigot"] + ["robinet"] * 6,
            "collection_time": [10, 20, 45, 15, 25, 60] + [5] * 6,
            "volume": [80, 160, 75, 120, 60, 70] * 2,
            **more,
        }
    )


def fit(table, villages=None, **options):
    return wx.HouseholdSurvey(min_households=5, **options).fit(
        table, villages
    )


def test_numbers_count_people():
    model = fit(answers())
    ladder = model.ladder_.loc["A"]
    assert ladder["basic"] == pytest.approx(21 / 33)
    assert ladder["limited"] == pytest.approx(5 / 33)
    assert ladder["surface water"] == pytest.approx(7 / 33)
    assert ladder.sum() == pytest.approx(1)
    assert model.basic_share_[1] == 1
    litres = model.villages_["litres"][0]
    assert litres == pytest.approx(565 / 33)
    # Everybody has the service, but only six families say it.
    table = model.intervals_.set_index(["site", "value"])
    assert table.loc[("B", "basic_share"), "low"] < 0.75
    assert table.loc[("B", "basic_share"), "high"] == 1


def test_weights_and_all_the_villages():
    table = answers(weight=[1, 1, 1, 1, 1, 5] + [1] * 6)
    people = pd.DataFrame(
        {"site": ["A", "B", "C"], "population": [100, 300, 50]}
    )
    model = fit(table, people)
    share = 21 / (26 + 35)
    assert model.basic_share_[0] == pytest.approx(share)
    both = model.ladder_.loc["all the villages", "basic"]
    assert both == pytest.approx((share + 3) / 4)
    assert "not visited: C" in " ".join(model.fit_log_)


def test_every_family_leaves_no_error():
    people = pd.DataFrame({"site": ["A", "B"], "households": [6, 60]})
    model = fit(answers(), people)
    error = model.villages_["litres_error"]
    assert error[0] == 0
    assert error[1] > 0


def test_safely_managed_is_never_supposed():
    table = answers(
        on_premises="oui", available="yes", source="forage"
    )
    model = fit(table)
    assert set(model.data_["step"]) == {"basic"}
    assert "safely managed" in " ".join(model.fit_log_)
    model = fit(table.assign(safe=[1, 0] * 6))
    assert (
        model.data_["step"].tolist()
        == [
            "safely managed",
            "basic",
        ]
        * 6
    )


def test_unclear_sources():
    table = answers(source=["puits"] * 6 + ["Pozo protegido"] * 6)
    model = fit(table)
    assert np.isnan(model.basic_share_).all()
    assert "well or a spring is protected" in " ".join(model.fit_log_)
    words = {"pozo protegido": "improved"}
    assert fit(table, sources=words).basic_share_[1] == 1
    with pytest.raises(ValidationError, match="must be one of"):
        fit(table, sources={"x": "good"})


def test_impossible_answers_and_private_columns():
    table = answers(
        collection_time=[10, -5, 9999, "long"] + [10] * 8,
        phone="0102030405",
    )
    model = fit(table, None)
    assert model.data_["collection_time"].isna().sum() == 3
    assert "3 answer(s) are not possible" in " ".join(model.fit_log_)
    assert "phone" not in model.data_
    few = wx.HouseholdSurvey().fit(answers())
    assert few.villages_["litres"].isna().all()
    assert "fewer than 10" in " ".join(few.fit_log_)
    few.plot()


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (answers().drop(columns="village"), "column 'village'"),
        (answers()[["village", "people"]], "no answer"),
        (answers().drop(columns="people"), "needs `people`"),
        (answers(weight=np.nan), "`weight` is empty"),
        (answers(village=None), "No household"),
    ],
)
def test_errors(table, message):
    with pytest.raises(SurveyError, match=message):
        fit(table)


def test_intervals_hold_the_truth():
    random = np.random.default_rng(1)
    parts, true = [], {}
    for i in range(200):
        n = 200
        people = random.integers(1, 12, n)
        times = random.gamma(2, 14, n).round()
        true[f"v{i}"] = np.average(times <= 30, weights=people)
        chosen = random.choice(n, 25, replace=False)
        parts.append(
            pd.DataFrame(
                {
                    "village": f"v{i}",
                    "people": people[chosen],
                    "source": "borehole",
                    "collection_time": times[chosen],
                }
            )
        )
    table = wx.HouseholdSurvey().fit(pd.concat(parts)).intervals_
    table = table[table["value"] == "basic_share"].set_index("site")
    real = pd.Series(true)
    inside = table["low"].le(real) & table["high"].ge(real)
    assert inside.mean() == pytest.approx(0.9, abs=0.05)


def test_number_of_families():
    model = fit(answers(people=5))
    # 1.645 squared, times 0.25, divided by 0.1 squared.
    assert model.households_needed(0.1) == 68
    assert model.households_needed(0.1, households=100) == 41
    assert fit(answers()).households_needed(0.1) > 68


def test_survey_goes_to_the_priority():
    model = fit(answers())
    table = model.villages_
    index = wx.PriorityIndex(weight_doubt=0).fit(table)
    exact = table.drop(columns=[c for c in table if "error" in c])
    sure = wx.PriorityIndex(weight_doubt=0).fit(exact)
    wide = index.ranking_["high"] - index.ranking_["low"]
    assert (wide > 1).all()
    assert (sure.ranking_["high"] == sure.ranking_["low"]).all()
    assert index.score_ == pytest.approx(sure.score_, abs=4)
    for view in ("ladder", "litres", "basic_share"):
        assert model.plot(view).get_title(loc="left")
    with pytest.raises(ValidationError, match="must be one of"):
        model.plot("distance")


def visits(change=-0.05, years=6, noise=0.0, **more):
    time = np.arange(years)
    random = np.random.default_rng(0)
    flow = 6 * np.exp(
        change * time + noise * random.normal(size=years)
    )
    return pd.DataFrame(
        {
            "site": "F1",
            "date": [f"{2018 + y}-02-10" for y in time],
            "flow": flow,
            **more,
        }
    )


def test_trend_against_the_exact_answer():
    model = wx.WaterTrend().fit(visits())
    assert model.change_[0] == pytest.approx(
        100 * np.expm1(-0.05), abs=0.01
    )
    assert model.trend_.tolist() == ["falls"]
    # One wrong visit changes little.
    wrong = visits(noise=0.01)
    wrong.loc[2, "flow"] *= 3
    assert wx.WaterTrend().fit(wrong).change_[0] == pytest.approx(
        -4.9, abs=1.5
    )


def test_trend_needs_enough_visits():
    table = pd.concat(
        [visits(years=3), visits(noise=0.1, change=0, site="F2")]
    )
    model = wx.WaterTrend().fit(table)
    assert model.trend_.tolist() == [
        "not enough data",
        "no clear change",
    ]
    assert np.isnan(model.sites_["decline"][0])
    assert "F1" in " ".join(model.fit_log_)
    model.plot("F1")


def test_trend_says_when_seasons_are_mixed():
    dates = ["2020-02-01", "2021-08-01", "2022-03-01", "2023-09-01"]
    table = visits(years=4).assign(date=dates)
    log = " ".join(wx.WaterTrend().fit(table).fit_log_)
    assert "different seasons" in log


def test_failures_and_bad_dates():
    table = visits(years=7)
    table.loc[3, "flow"] = 0
    model = wx.WaterTrend().fit(table)
    assert model.changes_["visits"][0] == 6
    assert "failure" in " ".join(model.fit_log_)
    with pytest.raises(SurveyError, match="year first"):
        wx.WaterTrend().fit(table.assign(date="1/2/2020"))
    with pytest.raises(SurveyError, match="No visit"):
        wx.WaterTrend().fit(table.assign(flow=np.nan))


def test_level_reaches_the_pump():
    table = visits(static_level=10 + 0.5 * np.arange(6))
    model = wx.WaterTrend(value="static_level").fit(table)
    assert model.trend_.tolist() == ["falls"]
    when = model.years_to_depth({"F1": 20})
    assert when["level"][0] == pytest.approx(12.5, abs=0.01)
    assert when["years"][0] == pytest.approx(15, abs=0.1)
    assert model.years_to_depth({"F1": 11})["years"][0] == 0
    rising = visits(static_level=10 - 0.5 * np.arange(6))
    model = wx.WaterTrend(value="static_level").fit(rising)
    assert model.trend_.tolist() == ["rises"]
    assert np.isinf(model.years_to_depth({"F1": 20})["years"][0])
    assert model.plot().yaxis_inverted()
    with pytest.raises(SurveyError, match="water levels"):
        wx.WaterTrend().fit(visits()).years_to_depth({"F1": 1})


def test_trend_goes_to_the_forecast():
    trend = wx.WaterTrend().fit(
        pd.concat([visits(), visits(years=3, site="F2")])
    )
    table = trend.sites_.assign(population=2000, flow=6)
    model = wx.SupplyForecast(growth=3, decline=1).fit(table)
    assert model.data_["decline"].round(1).tolist() == [4.9, 1.0]
    assert model.deficit_chance_[0] > model.deficit_chance_[1]
    # The error of one village replaces the usual one.
    wide = table.assign(decline_error=[0.0, 5.0], decline=5)
    model = wx.SupplyForecast(
        growth=3, errors={"flow": 0, "population": 0, "litres": 0}
    ).fit(wide)
    future = model.forecast_[model.forecast_["year"] == 5]
    size = (future["high"] - future["low"]).to_numpy()
    assert size[1] > 3 * size[0]
    with pytest.raises(SurveyError, match="0 or more"):
        wx.SupplyForecast(growth=3).fit(table.assign(decline_error=-1))
