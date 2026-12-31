"""Jar tests, sensors of a plant, and the invented plant."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


def one_test(water, dose=(10, 20, 30, 40, 50, 60)):
    return pd.DataFrame(
        {"dose": dose[: len(water)], "settled_turbidity": water}
    )


@pytest.fixture(scope="module")
def plant():
    return wx.simulate_plant()


# -- readers -----------------------------------------------------


def test_plant_in_french():
    table = pd.DataFrame(
        {
            "Date": ["14/07/2026 14:00", "14/07/2026 15:00"],
            "Turbidité de l'eau brute (NTU)": ["60,5", ">1000"],
            "pH eau brute": [6.8, 6.7],
            "Sulfate d'alumine (mg/L)": [14, 32],
            "Turbidité décantée (NTU)": [3.1, "panne"],
            "Débit (L/s)": [40, 50],
            "Pompe": [1, 2],
        }
    )
    plant = wx.read_plant(table, flow_unit="L/s")
    assert list(plant) == [
        "date",
        "turbidity",
        "ph",
        "dose",
        "settled_turbidity",
        "flow",
        "Pompe",
    ]
    assert plant["date"][0] == pd.Timestamp("2026-07-14 14:00")
    assert plant["turbidity"].tolist() == [60.5, 1000]
    assert plant["flow"].tolist() == pytest.approx([144, 180])
    assert np.isnan(plant["settled_turbidity"][1])
    assert any("'panne'" in text for text in plant.attrs["log"])


def test_plant_rows_are_sorted_and_averaged():
    table = pd.DataFrame(
        {
            "date": ["2026-01-02", "2026-01-01", "2026-01-01", None],
            "turbidity": [5, 10, 20, 7],
        }
    )
    plant = wx.read_plant(table)
    assert plant["turbidity"].tolist() == [15, 5]
    assert len(plant.attrs["log"]) >= 2


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ({"date": ["2026-01-01"], "note": ["a"]}, "no measurement"),
        ({"date": [None], "turbidity": [1.0]}, "No row has a date"),
    ],
)
def test_plant_without_data(table, message):
    with pytest.raises(SurveyError, match=message):
        wx.read_plant(pd.DataFrame(table))


def test_columns_win_over_the_usual_names():
    table = pd.DataFrame(
        {"date": ["2026-01-01"], "temp": [27.0], "T2": [25.0]}
    )
    plant = wx.read_plant(table, columns={"T2": "temperature"})
    assert plant["temperature"].tolist() == [25]


def test_jars_with_the_water_on_the_first_line():
    table = pd.DataFrame(
        {
            "Essai": [3.0, None, None, 4.0, None],
            "Turbidité brute": [80, None, None, 200, None],
            "Dose coagulant": [10, 20, 30, 20, 40],
            "Turbidité résiduelle": [12, 6, 3, 30, 5],
        }
    )
    jars = wx.read_jar_tests(table)
    assert jars["test"].tolist() == ["3", "3", "3", "4", "4"]
    assert jars["turbidity"].tolist() == [80, 80, 80, 200, 200]


def test_tests_are_found_from_the_dates():
    table = one_test([9, 4, 9, 4], (10, 20, 30, 40))
    table["date"] = ["2026-01-01"] * 2 + ["2026-01-02"] * 2
    assert wx.read_jar_tests(table)["test"].tolist() == list("1122")


def test_a_negative_jar_is_refused():
    with pytest.raises(SurveyError, match="negative at row 2"):
        wx.read_jar_tests(one_test([9, -4]))


def test_a_jar_without_a_value_is_left_out():
    jars = wx.read_jar_tests(one_test([9, np.nan, 3]))
    assert jars["dose"].tolist() == [10, 30]
    with pytest.raises(SurveyError, match="No jar"):
        wx.read_jar_tests(one_test([np.nan]))


# -- jar tests ---------------------------------------------------


def test_the_dose_is_between_two_jars():
    # The logarithm of 5 is in the middle of those of 10 and 2.5.
    test = wx.JarTest(goal=5).fit(one_test([40, 10, 2.5, 2]))
    assert test.status_.tolist() == ["found"]
    assert test.dose_[0] == pytest.approx(25)
    assert (test.low_[0], test.high_[0]) == (20, 30)
    assert np.isnan(test.too_much_[0])


@pytest.mark.parametrize(
    ("water", "status", "dose"),
    [
        ([4, 2, 1.5], "try less", 10),
        ([40, 20, 9], "try more", np.nan),
        ([40, 12, 9, 20], "not reached", np.nan),
    ],
)
def test_tests_that_do_not_answer(water, status, dose):
    test = wx.JarTest().fit(one_test(water))
    assert test.status_.tolist() == [status]
    np.testing.assert_equal(test.dose_, [dose])
    assert len(test.fit_log_) >= 2


def test_too_much_product():
    test = wx.JarTest().fit(one_test([20, 3, 2, 2.4, 6]))
    assert test.too_much_.tolist() == [50]
    # The error of a clear water is not a return of the mud.
    clear = wx.JarTest().fit(one_test([20, 1, 0.4, 0.7, 0.9]))
    assert np.isnan(clear.too_much_[0])


def test_a_test_to_do_again():
    test = wx.JarTest().fit(one_test([20, 4, 15, 2]))
    assert any("Do this test again" in t for t in test.fit_log_)


def test_equal_doses_and_disorder():
    ordered = wx.JarTest().fit(one_test([40, 10, 2.5]))
    table = one_test([2.5, 40, 5, 20], (30, 10, 20, 20))
    table["test"] = "A"
    mixed = wx.JarTest().fit(table)
    assert mixed.dose_ == pytest.approx(ordered.dose_)


def test_the_dose_of_the_invented_plant(plant):
    test = wx.JarTest().fit(plant.jars)
    truth = plant.truth[["date", "dose"]]
    table = test.to_frame().merge(
        truth, on="date", suffixes=("", "_t")
    )
    assert {"turbidity", "ph", "alkalinity"} <= set(table)
    found = table[table["status"] == "found"]
    assert len(found) > 60
    error = np.log(found["dose"] / found["dose_t"])
    assert np.median(np.abs(error)) < 0.04
    assert abs(error.mean()) < 0.03
    inside = found["dose_t"].between(found["low"], found["high"])
    assert inside.mean() > 0.9


def test_figures_of_the_jars(plant):
    many = wx.JarTest().fit(plant.jars)
    ax = many.plot()
    assert ax.get_xlabel() == "Raw turbidity (NTU)"
    assert many.plot("3").get_title(loc="left") == "Test 3"
    with pytest.raises(ValidationError, match="test"):
        many.plot("no")
    # Neither a raw turbidity nor a dose that was found.
    jars = pd.concat([one_test([40, 20])] * 2, ignore_index=True)
    alone = wx.JarTest().fit(jars)
    assert "order" in alone.plot().get_xlabel()
    assert wx.JarTest().fit(one_test([40, 20])).plot() is not None


# -- sensors -----------------------------------------------------


def series(values, step="1h", name="turbidity"):
    date = pd.date_range("2026-01-01", periods=len(values), freq=step)
    return pd.DataFrame({"date": date, name: values})


def noisy(n=400, seed=0):
    random = np.random.default_rng(seed)
    return (50 + 5 * np.sin(np.arange(n) / 20)) * np.exp(
        0.02 * random.normal(size=n)
    )


def test_each_fault_is_found():
    values = noisy().round(1)
    values[50] = 600
    values[100:112] = 48.3
    values[200:206] = 1000
    values[300] = -4
    check = wx.SensorCheck().fit(series(values))
    table = check.problems_
    assert table["problem"].tolist() == [
        "jump",
        "stuck",
        "saturated",
        "impossible",
    ]
    assert table["values"].tolist() == [1, 12, 6, 1]
    assert check.rejected_ == 20
    assert check.share_ == pytest.approx(5)
    assert check.clean_["turbidity"].isna().sum() == 20
    # The file of the user is not changed.
    assert check.data_["turbidity"].notna().all()
    assert len(check.plot().lines) == 5


def test_a_flood_is_not_a_fault():
    values = noisy()
    values[100:200] *= 1 + 20 * np.exp(-np.arange(100) / 20)
    check = wx.SensorCheck().fit(series(values.round(1)))
    assert check.rejected_ == 0


def test_a_flood_of_one_day_is_not_a_jump():
    values = noisy().round(1)
    values[50] = 600
    check = wx.SensorCheck().fit(series(values, "1D"))
    assert check.rejected_ == 0
    assert any("short flood" in text for text in check.fit_log_)


def test_a_coarse_sensor_repeats_its_values():
    random = np.random.default_rng(0)
    slow = np.cumsum(0.01 * random.normal(size=2000))
    ph = (7 + slow - slow.mean()).round(1)
    check = wx.SensorCheck().fit(series(ph, name="ph"))
    assert "impossible" not in set(check.problems_["problem"])
    assert check.share_ < 10


def test_no_false_alarm_on_good_sensors():
    for seed in (1, 2, 3):
        good = wx.simulate_plant(faults=False, random_state=seed)
        limits = {"turbidity": (0, 5000)}
        check = wx.SensorCheck(limits=limits)
        check.fit(good.records, samples=good.samples)
        assert check.problems_.empty


def test_a_drift_needs_hand_samples(plant):
    alone = wx.SensorCheck().fit(plant.records)
    assert alone.drift_.empty
    assert any("samples" in text for text in alone.fit_log_)
    check = wx.SensorCheck().fit(plant.records, samples=plant.samples)
    drift = check.drift_.set_index("quantity")
    # 0.6 in the second half of six months.
    assert drift.loc["ph", "per_month"] == pytest.approx(0.1, abs=0.03)
    assert drift.loc["turbidity", "p_value"] > 0.01
    slow = check.problems_["problem"] == "drift"
    assert check.problems_.loc[slow, "quantity"].tolist() == ["ph"]


def test_a_sensor_always_too_high():
    values = noisy(720)
    hand = series(values)[::48]
    check = wx.SensorCheck().fit(series(1.3 * values), samples=hand)
    assert check.problems_["problem"].tolist() == ["difference"]
    assert check.drift_["difference"][0] == pytest.approx(30)
    few = wx.SensorCheck().fit(series(values), samples=hand[:4])
    assert any("needs 8" in text for text in few.fit_log_)


def test_limits_and_sensors():
    values = noisy().round(1)
    values[10:12] = 200
    table = series(values)
    table["H2S"] = 1.0 + np.arange(len(values)) / 100
    check = wx.SensorCheck(limits={"turbidity": (0, 200)}).fit(table)
    assert check.problems_["problem"].tolist() == ["saturated"]
    own = wx.SensorCheck(sensors=["H2S"]).fit(table)
    assert own.rejected_ == 0
    assert own.plot() is not None
    for wrong in ((5, 1), 3, ("a", 2)):
        with pytest.raises(ValidationError, match="lowest first"):
            wx.SensorCheck(limits={"turbidity": wrong}).fit(table)
    with pytest.raises(ValidationError, match="limits"):
        wx.SensorCheck(limits={"iron": (0, 1)}).fit(table)
    with pytest.raises(ValidationError, match="sensors"):
        wx.SensorCheck(sensors=["iron"]).fit(table)
    with pytest.raises(SurveyError, match="No sensor"):
        wx.SensorCheck().fit(table[["date", "H2S"]])


# -- invented plant ----------------------------------------------


def test_the_plant_is_the_same_again(plant):
    again = wx.simulate_plant()
    pd.testing.assert_frame_equal(plant.records, again.records)
    other = wx.simulate_plant(random_state=1)
    assert not plant.jars.equals(other.jars)
    assert plant.records["turbidity"].max() == 1000
    with pytest.raises(ValidationError, match="days"):
        wx.simulate_plant(days=3)


# -- dose --------------------------------------------------------


@pytest.fixture(scope="module")
def jars():
    return wx.JarTest().fit(wx.simulate_plant(365).jars)


def power_tests(n=60, noise=0.0, seed=0):
    random = np.random.default_rng(seed)
    water = np.exp(random.uniform(np.log(10), np.log(300), n))
    dose = 2 * water**0.5 * np.exp(noise * random.normal(size=n))
    return pd.DataFrame({"turbidity": water, "dose": dose})


def test_the_curve_finds_the_law():
    curve = wx.DoseCurve().fit(power_tests())
    assert curve.a_ == pytest.approx(2)
    assert curve.b_ == pytest.approx(0.5)
    assert curve.predict(100) == pytest.approx(20)
    assert curve.plot().get_xscale() == "log"


def test_the_curve_needs_different_waters():
    table = power_tests()
    with pytest.raises(ValidationError, match="same turbidity"):
        wx.DoseCurve().fit(table.assign(turbidity=50))
    with pytest.raises(ValidationError, match="not enough"):
        wx.DoseCurve().fit(table[:3])
    with pytest.raises(ValidationError, match="no raw turbidity"):
        wx.DoseCurve().fit(one_test([38, 14, 6, 3, 2.4, 5.5]))


@pytest.mark.parametrize("correction", ["linear", "trees", "none"])
def test_the_advice_beats_the_last_test(jars, correction):
    advisor = wx.DoseAdvisor(correction=correction).fit(jars)
    table = advisor.comparison_["error"]
    assert table["advisor"] < 0.5 * table["last jar test"]
    assert 0.8 < advisor.covered_ < 1
    assert advisor.plot().get_ylabel()


def test_a_test_is_advised_with_the_past_only():
    table = power_tests(noise=0.05)
    table["date"] = pd.date_range("2026-01-01", periods=60)
    before = wx.DoseAdvisor().fit(table).tested_
    table.loc[59, "dose"] *= 10
    after = wx.DoseAdvisor().fit(table).tested_
    names = ["dose", "low", "high"]
    pd.testing.assert_frame_equal(before[names], after[names])


def test_the_order_of_the_file_does_not_matter():
    table = power_tests(noise=0.05)
    table["date"] = pd.date_range("2026-01-01", periods=60)
    one = wx.DoseAdvisor().fit(table)
    two = wx.DoseAdvisor().fit(table.sample(frac=1, random_state=1))
    assert one.error_ == pytest.approx(two.error_)


def test_no_dose_without_a_reason():
    table = power_tests(noise=0.05)
    table["ph"] = np.linspace(6.5, 7.5, len(table))
    advisor = wx.DoseAdvisor(limits=(3, 30)).fit(table)
    water = pd.DataFrame(
        {
            "turbidity": [50, 3000, 1, np.nan, 50, 50, 290],
            "ph": [7, 7, 7, 7, np.nan, 9, 7],
        }
    )
    advice = advisor.advise(water)
    assert advice["decision"][0] == "advised"
    assert advice["low"][0] < advice["dose"][0] < advice["high"][0]
    assert (advice["decision"][1:] == "jar test needed").all()
    assert advice["dose"][1:].isna().all()
    for text, word in zip(
        advice["reason"][1:],
        [
            "higher",
            "lower",
            "No turb",
            "No pH",
            "pH is higher",
            "above",
        ],
        strict=True,
    ):
        assert word in text


def test_update_adds_the_tests_once():
    table = power_tests(80, noise=0.05)
    table["date"] = pd.date_range("2026-01-01", periods=80)
    advisor = wx.DoseAdvisor().fit(table[:50]).update(table)
    whole = wx.DoseAdvisor().fit(table)
    assert len(advisor.data_) == 80
    assert advisor.error_ == pytest.approx(whole.error_)
    with pytest.raises(ValidationError, match="date"):
        advisor.update(table.drop(columns="date"))


def test_the_range_grows_after_a_change():
    table = power_tests(120, noise=0.05)
    table["date"] = pd.date_range("2026-01-01", periods=120)
    calm = wx.DoseAdvisor().fit(table[:90])
    wide = calm.advise({"turbidity": 50})
    before = (wide["high"] / wide["low"])[0]
    table.loc[90:, "dose"] *= 1.5
    after = calm.update(table[90:]).advise({"turbidity": 50})
    assert (after["high"] / after["low"])[0] > 1.2 * before


def test_wrong_choices_of_the_advisor(jars):
    with pytest.raises(ValidationError, match="limits"):
        wx.DoseAdvisor(limits=(30, 3)).fit(jars)
    with pytest.raises(ValidationError, match="no uv254"):
        wx.DoseAdvisor(features=["uv254"]).fit(jars)
    with pytest.raises(ValidationError, match="a list"):
        wx.DoseAdvisor(features="ph").fit(jars)
    advisor = wx.DoseAdvisor(features=["ph"]).fit(jars)
    with pytest.raises(ValidationError, match="no ph"):
        advisor.advise({"turbidity": 40})


def test_a_useless_advice_says_so():
    random = np.random.default_rng(0)
    table = power_tests()
    slow = np.cumsum(random.normal(size=60)) * 0.02
    table["dose"] = 20 * np.exp(slow)
    log = wx.DoseAdvisor().fit(table).fit_log_
    assert any("Do not use it yet" in line for line in log)


def test_validate_in_time_uses_the_past():
    from sklearn.dummy import DummyRegressor

    y = np.arange(10.0)
    dates = pd.date_range("2026-01-01", periods=10)[::-1]
    table = wx.validate_in_time(
        DummyRegressor(), np.zeros((10, 1)), y, dates=dates, start=0.3
    )
    # The last row is the oldest: 9, 8, 7, then 6 is predicted.
    assert table["actual"].iloc[0] == 6
    assert table["predicted"].iloc[0] == pytest.approx(8)
    assert table["previous"].iloc[0] == 7
    with pytest.raises(ValidationError, match="not enough"):
        wx.validate_in_time(DummyRegressor(), [[0], [0]], [1, 2])


def test_new_errors_change_the_interval():
    from sklearn.linear_model import LinearRegression

    from watex.uncertainty import ConformalRegressor

    random = np.random.default_rng(0)
    X = random.uniform(1, 2, (80, 1))
    y = X[:, 0] + 0.01 * random.normal(size=80)
    model = ConformalRegressor(LinearRegression()).fit(X, y)
    before = model.predict_interval(X[:1])
    model.update(X[:40], y[:40] + 0.5, recent=50)
    after = model.predict_interval(X[:1])
    assert len(model.errors_) == 50
    assert after["high"][0] > before["high"][0] + 0.3


# -- plan, review, forecast --------------------------------------


def test_plan_of_a_dose():
    plan = wx.DosePlan(solution=50, stock=960, price=2)
    plan = plan.fit([20, 60], flow=[100, 200], alkalinity=60)
    table = plan.to_frame()
    np.testing.assert_allclose(table["kg_per_hour"], [2, 12])
    np.testing.assert_allclose(table["pump"], [40, 240])
    np.testing.assert_allclose(table["cost_per_m3"], [0.04, 0.12])
    # 594 g of alum use 300 g of CaCO3.
    assert table["alkalinity_left"][0] == pytest.approx(49.9, abs=0.1)
    assert plan.per_day_ == pytest.approx(168)
    assert plan.stock_days_ == pytest.approx(960 / 168)
    assert plan.stock_days_worst_ == pytest.approx(960 / 288)
    # 14 kg for 300 m3.
    assert plan.cost_per_m3_ == pytest.approx(28 / 300)
    assert plan.plot().get_ylabel()


def test_plan_without_a_dose():
    advice = pd.DataFrame({"dose": [20, np.nan]}, index=[4, 7])
    plan = wx.DosePlan("other", price=2).fit(
        advice, flow=100, alkalinity=30
    )
    assert plan.cost_per_m3_ == pytest.approx(0.04)
    assert list(plan.table_.index) == [4, 7]
    assert "lime" not in plan.table_
    assert any("1 row(s)" in line for line in plan.fit_log_)
    with pytest.raises(ValidationError, match="stock"):
        plan.plot()
    for wrong in ([1, 2, 3], -1):
        with pytest.raises(ValidationError):
            wx.DosePlan().fit([20, 30], flow=wrong)


def review_data(n=40, factor=1.0):
    date = pd.date_range("2026-01-01", periods=n)
    best = np.linspace(10, 40, n)
    advice = pd.DataFrame(
        {
            "date": date,
            "dose": best,
            "low": best * 0.9,
            "high": best * 1.1,
        }
    )
    hours = date - pd.Timedelta("1h")
    records = pd.DataFrame({"date": hours, "dose": 1.5 * best})
    jars = pd.DataFrame(
        {"date": date, "turbidity": 50.0, "dose": factor * best}
    )
    return advice, records, jars


def test_review_of_a_good_advice():
    advice, records, jars = review_data()
    review = wx.AdviceReview().fit(advice, records, jars)
    table = review.comparison_
    assert table.loc["advice", "error"] == pytest.approx(0, abs=1e-9)
    assert table.loc["operator", "error"] == pytest.approx(50)
    assert review.product_ == pytest.approx(-100 / 3)
    assert review.covered_ == 1
    assert not review.aging_
    assert review.plot().get_ylabel()


def test_review_sees_an_old_advice():
    advice, records, jars = review_data(factor=1.3)
    review = wx.AdviceReview().fit(advice, records, jars)
    assert review.aging_
    assert any("update" in line for line in review.fit_log_)


def test_the_result_of_a_test_is_not_the_dose_before_it():
    # The operator changes the dose at the minute of the test.
    advice, records, jars = review_data()
    now = pd.DataFrame({"date": jars["date"], "dose": jars["dose"]})
    both = pd.concat([records, now])
    review = wx.AdviceReview().fit(advice, both, jars)
    assert review.comparison_.loc["operator", "error"] > 45


def test_review_needs_common_dates():
    advice, records, jars = review_data()
    review = wx.AdviceReview().fit(advice, records)
    assert np.isnan(review.covered_)
    assert any("jar tests" in line for line in review.fit_log_)
    records["date"] += pd.Timedelta("900D")
    with pytest.raises(ValidationError, match="close in time"):
        wx.AdviceReview().fit(advice, records, jars)
    with pytest.raises(ValidationError, match="no date"):
        wx.AdviceReview().fit(advice.drop(columns="date"), records)


@pytest.fixture(scope="module")
def storms():
    return wx.simulate_plant(365, faults=False).records


def test_forecast_of_a_flood(storms):
    forecast = wx.TurbidityForecast("4h").fit(storms)
    assert forecast.delay_["rain"] == 5
    table = forecast.comparison_
    assert table.loc["forecast", "floods_seen"] > 0.7
    assert table.loc["stays as now", "floods_seen"] < 0.1
    late = wx.TurbidityForecast("12h").fit(storms)
    assert late.comparison_.loc["forecast", "floods_seen"] < 0.4
    assert any("must guess" in line for line in late.fit_log_)
    assert forecast.plot().get_ylabel()
    last = forecast.predict(storms[-100:])
    pd.testing.assert_frame_equal(last, forecast.predict())
    assert last["low"][0] < last["forecast"][0] < last["high"][0]
    with pytest.raises(ValidationError, match="fewer"):
        forecast.predict(storms[-20:])


def test_forecast_does_not_see_the_future(storms):
    before = wx.TurbidityForecast("4h").fit(storms).tested_
    changed = storms.copy()
    end = len(storms) - 100
    changed.loc[changed.index[end:], "turbidity"] *= 5
    after = wx.TurbidityForecast("4h").fit(changed).tested_
    same = before["date"] < storms["date"].iloc[end]
    pd.testing.assert_series_equal(
        before["forecast"][same], after["forecast"][same]
    )


def test_rain_that_says_nothing(storms):
    random = np.random.default_rng(0)
    table = storms.assign(rain=random.permutation(storms["rain"]))
    forecast = wx.TurbidityForecast("4h").fit(table)
    assert np.isnan(forecast.delay_["rain"])
    assert any("does not follow" in x for x in forecast.fit_log_)


def test_forecast_from_a_sensor_upstream(storms):
    table = storms.assign(above=storms["turbidity"].shift(-6))
    table = table.drop(columns="rain")[:-6]
    forecast = wx.TurbidityForecast("4h").fit(
        table, upstream=["above"]
    )
    assert forecast.delay_["above"] == 6
    assert forecast.comparison_.loc["forecast", "floods_seen"] > 0.7


def test_forecast_without_what_it_needs(storms):
    table = storms.drop(columns="rain")
    with pytest.raises(ValidationError, match="no rain"):
        wx.TurbidityForecast().fit(table)
    with pytest.raises(ValidationError, match="no column north"):
        wx.TurbidityForecast().fit(storms, rain=["north"])
    with pytest.raises(ValidationError, match="every 3 hours"):
        wx.TurbidityForecast().fit(storms[::24])
    with pytest.raises(ValidationError, match="not enough"):
        wx.TurbidityForecast().fit(storms[:200])
