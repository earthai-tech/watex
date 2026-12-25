"""Check of a laboratory table, and estimates from a probe."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import (
    SurveyError,
    ValidationError,
    WatexWarning,
)


def laboratory(n=20, seed=1):
    random = np.random.default_rng(seed)

    def about(middle, part=0.6):
        return middle * np.exp(part * random.normal(size=n))

    return pd.DataFrame(
        {
            "site": [f"S{i + 1}" for i in range(n)],
            "lot": np.repeat(["A", "B"], n // 2),
            "Ca": about(40).round(1),
            "Cl": about(80).round(1),
            "Fe": about(0.8).round(2),
            "Zn": about(0.05).round(3),
        }
    )


def campaign(n=30, seed=2, noise=0.2):
    random = np.random.default_rng(seed)
    salt = np.exp(random.normal(6, 1, n))
    return pd.DataFrame(
        {
            "conductivity": salt,
            "ph": random.normal(7, 0.3, n),
            "Mn": 0.002
            * salt**0.6
            * np.exp(noise * random.normal(size=n)),
        }
    )


def found(check):
    return set(check.problems_["problem"])


def test_good_table_has_no_problem():
    check = wx.LabCheck(batch="lot").fit(laboratory())
    assert check.problems_.empty
    assert not check.summary_["doubtful"].any()
    pd.testing.assert_frame_equal(check.table_, laboratory())


def test_negative_and_low_values_are_hidden():
    table = laboratory()
    table["Cd"] = [-0.01, 0.0, 0.01, 0.05] * 5
    given = table.copy()
    check = wx.LabCheck(limits={"Cd": 0.02}).fit(table)
    row = check.summary_.set_index("quantity").loc["Cd"]
    counts = row[["measured", "under_limit", "negative"]]
    assert counts.tolist() == [5, 10, 5]
    cleaned = check.table_["Cd"].tolist()
    assert cleaned[:4] == ["<0.02"] * 3 + [0.05]
    pd.testing.assert_frame_equal(table, given)


def test_negative_without_a_limit_is_left_empty():
    table = laboratory()
    table["Cd"] = [-0.01, 0.03] * 10
    check = wx.LabCheck().fit(table)
    assert np.isnan(check.table_["Cd"][0])


def test_negative_larger_than_the_limit():
    table = laboratory()
    table["Cd"] = [-0.09, 0.01, 0.03, -0.01] * 5
    check = wx.LabCheck(limits={"Cd": 0.02}).fit(table)
    row = check.problems_.set_index("problem").loc[
        "negative beyond the limit"
    ]
    assert row["samples"] == 5
    assert "limit of 0.09 is safer" in row["detail"]
    safer = wx.LabCheck(limits={"Cd": 0.09}).fit(table)
    assert "negative beyond the limit" not in found(safer)


def test_zero_is_not_a_measurement():
    table = laboratory().assign(Cd=[0, 0.03] * 10, ORP=[0, 5] * 10)
    check = wx.LabCheck().fit(table)
    assert found(check) == {"zeros in place of small values"}
    row = check.summary_.set_index("quantity").loc["Cd"]
    assert row[["measured", "under_limit"]].tolist() == [10, 10]
    known = wx.LabCheck(limits={"Cd": 0.02}).fit(table)
    assert known.table_["Cd"][0] == "<0.02"


def test_conductivity_against_resistivity():
    salt = 400 + 150.0 * np.arange(20)
    table = laboratory().assign(
        conductivity=salt, resistivity=(1e6 / salt).round()
    )
    assert "two measurements disagree" not in found(
        wx.LabCheck().fit(table)
    )
    table.loc[7, "conductivity"] /= 10
    check = wx.LabCheck().fit(table)
    row = check.problems_.iloc[0]
    assert row["samples"] == 1
    assert "S8" in row["detail"] and "1450" in row["detail"]


def test_what_can_be_negative_stays():
    table = laboratory().assign(ORP=[-120, 35] * 10)
    check = wx.LabCheck().fit(table)
    assert check.problems_.empty
    assert check.table_["ORP"][0] == -120


def test_calculated_column():
    table = laboratory()
    table["Na"] = (0.35 * table["Cl"]).round(1)
    check = wx.LabCheck().fit(table)
    problem = check.problems_.iloc[0]
    assert problem["problem"] == "constant ratio"
    assert {problem["quantity"], problem["other"]} == {"Na", "Cl"}
    assert problem["samples"] == 20


def test_column_calculated_in_one_batch():
    table = laboratory()
    late = table["lot"] == "B"
    table.loc[late, "Fe"] = (0.01 * table["Cl"][late]).round(3)
    check = wx.LabCheck(batch="lot").fit(table)
    row = check.problems_.set_index("problem").loc["constant ratio"]
    assert row["batch"] == "B"


def test_double_measurement_and_batch():
    table = laboratory()
    salt = 400 + 30.0 * np.arange(20)
    table["EC (µS/cm)"] = salt
    table["EC probe (µS/cm)"] = salt * 1.02
    table.loc[4, "EC probe (µS/cm)"] = 52
    table.loc[table["lot"] == "B", "Fe"] *= 0.05
    check = wx.LabCheck(batch="lot").fit(table)
    assert "two measurements disagree" in found(check)
    assert "laboratory batches differ" in found(check)
    assert any("S5" in text for text in check.fit_log_)


def test_lab_check_errors():
    table = laboratory()
    with pytest.raises(SurveyError, match="not a column"):
        wx.LabCheck(limits={"As": 1}).fit(table)
    with pytest.raises(ValidationError, match="above zero"):
        wx.LabCheck(limits={"Zn": 0}).fit(table)
    with pytest.raises(SurveyError, match="No column of numbers"):
        wx.LabCheck().fit(table[["site", "lot"]])


def test_clean_table_enters_the_other_tools():
    table = laboratory()
    table["Cd"] = [-0.01, 0.05] * 10
    dirty = wx.GroupComparison(group="lot").fit(table)
    assert any("LabCheck" in text for text in dirty.fit_log_)
    clean = wx.LabCheck(limits={"Cd": 0.02}).fit(table).table_
    groups = wx.GroupComparison(group="lot").fit(clean)
    assert not any("LabCheck" in text for text in groups.fit_log_)


def test_water_reader_names_the_check():
    with pytest.raises(SurveyError, match="LabCheck"):
        wx.read_water(pd.DataFrame({"site": ["a"], "Ca": [-1.0]}))


def test_estimate_finds_the_relation():
    rule = wx.FieldEstimator("Mn").fit(campaign())
    assert rule.predictors_ == ["conductivity"]
    assert rule.skill_ > 0.7
    assert rule.p_value_ < 0.05
    value, low, high = rule.predict(
        {"conductivity": [400.0]}, return_interval=True
    )
    assert low < value < high
    assert value[0] == pytest.approx(0.002 * 400**0.6, rel=0.2)


def test_estimate_says_when_there_is_nothing():
    table = campaign()
    random = np.random.default_rng(0)
    table["Mn"] = np.exp(random.normal(size=len(table)))
    rule = wx.FieldEstimator("Mn").fit(table)
    assert rule.predictors_ == []
    same = rule.predict({"conductivity": [100.0, 900.0]})
    assert same[0] == same[1]
    assert any("chance" in text for text in rule.fit_log_)


def test_estimate_repeats_itself():
    first = wx.FieldEstimator("Mn").fit(campaign())
    again = wx.FieldEstimator("Mn").fit(campaign())
    assert first.p_value_ == again.p_value_
    assert first.formula_ == again.formula_


def test_estimate_refuses_a_copy_of_the_target():
    table = campaign()
    table["tds"] = 5000 * table["Mn"]
    names = ["conductivity", "tds"]
    rule = wx.FieldEstimator("Mn", predictors=names).fit(table)
    assert "tds" not in rule.predictors_
    assert any("calculated from" in text for text in rule.fit_log_)


def test_estimate_outside_the_first_campaign():
    rule = wx.FieldEstimator("Mn").fit(campaign())
    with pytest.warns(WatexWarning, match="outside"):
        rule.predict({"conductivity": [1e6]})


def test_estimate_errors():
    table = campaign()
    with pytest.raises(SurveyError, match="complete samples"):
        wx.FieldEstimator("Mn").fit(table[:5])
    with pytest.raises(SurveyError, match="LabCheck"):
        wx.FieldEstimator("Mn").fit(table.assign(Mn=-table["Mn"]))
    with pytest.raises(SurveyError, match="field probe"):
        wx.FieldEstimator("Mn").fit(table[["Mn"]])


def test_figures():
    table = laboratory()
    table["Na"] = 0.35 * table["Cl"]
    ax = wx.LabCheck().fit(table).plot()
    assert "samples" in ax.get_xlabel()
    ax = wx.FieldEstimator("Mn").fit(campaign()).plot()
    assert ax.get_ylabel() == "Mn, estimated"
