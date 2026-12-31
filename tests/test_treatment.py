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
