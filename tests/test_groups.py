"""Comparison of small groups of samples."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.statistics import _small
from watex.statistics._groups import correct


def survey(n=16, m=4, shift=2.0, seed=0, names=("Cl", "Fe")):
    random = np.random.default_rng(seed)
    table = pd.DataFrame(
        {
            name: np.r_[
                random.normal(10, 1, n),
                random.normal(10 + shift, 1, m),
            ]
            for name in names
        }
    )
    table["river"] = ["A"] * n + ["B"] * m
    return table


@pytest.mark.parametrize(("n", "m"), [(16, 4), (3, 5), (25, 30)])
def test_same_as_scipy_without_equal_values(n, m):
    data = survey(n, m, 0.7)
    a, b = data["Cl"][:n], data["Cl"][n:]
    study = wx.GroupComparison("river").fit(data[["river", "Cl"]])
    row = study.table_.iloc[0]
    known = stats.mannwhitneyu(a, b, method="exact")
    assert row["p_value"] == pytest.approx(known.pvalue)
    assert row["chance"] == pytest.approx(known.statistic / (n * m))
    change = (a.to_numpy()[:, None] - b.to_numpy()).ravel()
    assert row["difference"] == pytest.approx(np.median(change))


def test_pairs_same_as_scipy():
    random = np.random.default_rng(1)
    change = random.normal(0.5, 1, 14)
    known = stats.wilcoxon(change, method="exact").pvalue
    assert _small.compare_pairs(change) == pytest.approx(known)


def test_equal_values_are_counted_exactly():
    # Two of the ten ways to share them are as far as this one.
    a, b = np.array([1.0, 1.0]), np.array([1.0, 2.0, 2.0])
    ranks = stats.rankdata(np.r_[a, b])
    sums = [ranks[list(c)].sum() for c in combinations(range(5), 2)]
    far = np.abs(np.array(sums) - 6) >= abs(ranks[:2].sum() - 6)
    assert _small.compare_ranks(a, b) == pytest.approx(far.mean())


def test_exact_and_normal_agree_at_their_limit():
    data = survey(31, 31, 0.5, seed=3)["Cl"].to_numpy()
    many = _small.compare_ranks(data[:31], data[31:])
    known = stats.mannwhitneyu(data[:31], data[31:], method="exact")
    assert many == pytest.approx(known.pvalue, abs=0.005)


def test_interval_holds_the_true_difference():
    held = []
    for seed in range(300):
        data = survey(10, 8, 1.5, seed=seed, names=("Cl",))
        row = wx.GroupComparison("river").fit(data).table_.iloc[0]
        held.append(row["low"] <= -1.5 <= row["high"])
    assert 0.91 <= np.mean(held) <= 0.99


def test_corrections_for_many_tests():
    p = np.array([0.01, 0.04, np.nan, 0.03])
    assert correct(p, "holm") == pytest.approx(
        [0.03, 0.06, np.nan, 0.06], nan_ok=True
    )
    assert correct(p, "fdr") == pytest.approx(
        [0.03, 0.04, np.nan, 0.04], nan_ok=True
    )
    assert np.isnan(correct(np.array([np.nan]), "holm")).all()


def test_ratio_and_difference_have_the_same_test():
    data = survey(8, 6)
    linear = wx.GroupComparison("river").fit(data).table_
    log = wx.GroupComparison("river", scale="log").fit(data).table_
    assert log["p_value"].tolist() == linear["p_value"].tolist()
    assert (log["difference"] < 1).all()
    assert log["result"].tolist() == linear["result"].tolist()


def test_ratio_needs_values_above_zero():
    data = survey()
    data.loc[0, "Fe"] = 0
    with pytest.raises(SurveyError, match="'Fe' has values of zero"):
        wx.GroupComparison("river", scale="log").fit(data)


def test_hidden_values_can_be_anywhere_under_their_limit():
    data = pd.DataFrame(
        {
            "river": ["A"] * 5 + ["B"] * 5,
            "Pb": ["<4"] * 3 + ["5", "6,5"] + ["<4", 7, 8, 9, 10],
        }
    )
    study = wx.GroupComparison("river").fit(data)
    row = study.table_.iloc[0]
    assert row["hidden"] == 40
    assert np.isnan(row["median_first"])
    assert row["median_second"] == 8
    # Zero against 10 at one end, 6.5 against zero at the other.
    assert -10 <= row["low"] < row["difference"] < row["high"] <= 6.5
    assert study.data_["Pb"].iloc[4] == 6.5


def test_measured_value_under_the_highest_limit_is_a_tie():
    a, b = ["<5", "<5", "<5", "<5"], [1, 1, 1, 1]
    data = pd.DataFrame({"river": ["A"] * 4 + ["B"] * 4, "x": a + b})
    row = wx.GroupComparison("river").fit(data).table_.iloc[0]
    assert row["p_value"] == 1
    assert row["chance"] == 0.5


def test_quantity_hidden_everywhere_is_not_a_test():
    data = survey()
    alone = wx.GroupComparison("river").fit(data).table_
    data["Cd"] = "<0.02"
    study = wx.GroupComparison("river").fit(data)
    both = study.table_
    assert both["result"].iloc[2] == "all under the limit"
    assert (
        both["p_corrected"][:2].tolist()
        == alone["p_corrected"].tolist()
    )
    assert any("more sensitive" in t for t in study.fit_log_)


def test_too_few_samples_are_not_a_negative_result():
    study = wx.GroupComparison("river").fit(survey(3, 3, 50))
    row = study.table_.iloc[0]
    assert row["result"] == "too few samples"
    assert np.isinf([row["low"], row["high"]]).all()
    assert np.isnan(row["detectable"])
    one = wx.GroupComparison("river").fit(survey(5, 1, 50)).table_
    assert set(one["result"]) == {"too few samples"}


def test_same_stations_remove_their_differences():
    random = np.random.default_rng(2)
    usual = random.normal(100, 40, 9)
    names = [f"S{i}" for i in range(9)]
    flood = pd.DataFrame(
        {"site": names, "season": "flood", "Cl": usual}
    )
    dry = pd.DataFrame(
        {
            "site": names,
            "season": "dry",
            "Cl": usual + random.normal(10, 2, 9),
        }
    )
    # The order of the rows and a lonely station do not matter.
    alone = pd.DataFrame(
        {"site": ["S9"], "season": ["dry"], "Cl": [900.0]}
    )
    data = pd.concat(
        [flood, dry.sample(frac=1, random_state=0), alone]
    )
    apart = wx.GroupComparison("season").fit(data).table_.iloc[0]
    assert apart["result"] == "no clear difference"
    study = wx.GroupComparison("season", paired_by="site").fit(data)
    row = study.table_.iloc[0]
    assert row["result"] == "dry higher"
    assert row["n_first"] == row["n_second"] == 9
    assert -13 < row["low"] < -10 < row["high"] < -7
    assert any("only one of" in t for t in study.fit_log_)


def test_station_twice_in_a_season():
    data = pd.DataFrame(
        {
            "site": ["a", "a", "a"],
            "season": ["dry", "dry", "wet"],
            "Cl": [1.0, 2, 3],
        }
    )
    with pytest.raises(SurveyError, match="'a' is there twice"):
        wx.GroupComparison("season", paired_by="site").fit(data)


def _rivers(seed, length, n=16, m=4):
    random = np.random.default_rng(seed)
    parts = []
    for name, count in (("A", n), ("B", m)):
        place = np.arange(count)
        alike = np.exp(-np.abs(place[:, None] - place) / length)
        values = random.multivariate_normal(
            np.zeros(count), alike, size=5
        ).T
        part = pd.DataFrame(values, columns=list("vwpqr"))
        parts.append(part.assign(river=name, distance=place))
    return pd.concat(parts, ignore_index=True)


def test_close_stations_give_fewer_false_differences():
    with_places, without = [], []
    for seed in range(80):
        data = _rivers(seed, 3.0)
        study = wx.GroupComparison("river")
        with_places.append(
            (study.fit(data).table_["p_value"] < 0.05).mean()
        )
        table = study.fit(data.drop(columns="distance")).table_
        without.append((table["p_value"] < 0.05).mean())
    assert np.mean(without) > 0.25
    assert np.mean(with_places) < 0.1


def test_far_stations_change_little():
    study = wx.GroupComparison("river").fit(_rivers(1, 0.01))
    row = study.neighbours_.iloc[0]
    assert row["worth"] > 14
    assert "distance" not in study.quantity_


@pytest.mark.parametrize(
    "names", [("longitude", "latitude"), ("x", "y")]
)
def test_same_places_ask_for_pairs(names):
    data = survey(6, 6)
    place = np.tile(np.arange(6), 2) / 100
    data[names[0]], data[names[1]] = place - 5, place + 6
    study = wx.GroupComparison("river").fit(data)
    assert study.quantity_.tolist() == ["Cl", "Fe"]
    assert any("`paired_by`" in t for t in study.fit_log_)


def test_nitrogen_is_a_quantity():
    data = survey(names=("N", "NO", "y"))
    data["id"] = np.arange(20)
    data["color"] = "brown"
    study = wx.GroupComparison("River").fit(data)
    assert study.quantity_.tolist() == ["N", "NO", "y"]
    assert any("color" in t for t in study.fit_log_)


def test_three_groups_are_compared_two_by_two():
    data = survey(6, 6, 5)
    data = pd.concat([data, survey(6, 0).assign(river="C")])
    study = wx.GroupComparison("river").fit(data)
    pairs = study.table_[["first", "second"]].drop_duplicates()
    assert pairs.to_numpy().tolist() == [
        ["A", "B"],
        ["A", "C"],
        ["B", "C"],
    ]
    study.plot(groups=("B", "C"))
    with pytest.raises(SurveyError, match="order of the table"):
        study.plot(groups=("C", "B"))


def test_next_campaign():
    study = wx.GroupComparison("river").fit(survey())
    one = study.next_campaign([1.5, 3], n_tests=1)
    # The table of Mann and Whitney needs 4 samples in each group.
    assert one["samples"].tolist()[1] in (4, 5)
    assert one["chance_now"].iloc[0] == pytest.approx(0.68, abs=0.03)
    more = study.next_campaign(1.5, n_tests=20)
    assert more["samples"].iloc[0] > one["samples"].iloc[0]
    # Far from the limit of the exact counts, with the usual formula.
    small = study.next_campaign(0.3, n_tests=1)["samples"].iloc[0]
    usual = 2 * ((1.96 + 0.8416) / 0.3) ** 2 / 0.955
    assert small == pytest.approx(usual, rel=0.05)
    with pytest.raises(ValidationError):
        study.next_campaign(-1)


def test_chance_is_that_of_new_samples():
    random = np.random.default_rng(9)
    a = random.normal(1.5, 1, (3000, 10))
    b = random.normal(0, 1, (3000, 10))
    p = stats.mannwhitneyu(a, b, axis=1, method="exact").pvalue
    found = _small.chance_to_see(1.5, 10, 10, 0.05)
    assert found == pytest.approx((p <= 0.05).mean(), abs=0.03)


@pytest.mark.parametrize("scale", ["linear", "log"])
@pytest.mark.parametrize(
    "kind", ["differences", "samples", "campaign"]
)
def test_figures(kind, scale):
    data = survey(6, 5).astype({"Fe": object})
    data.loc[0:4, "Fe"] = "<9"
    study = wx.GroupComparison("river", scale=scale).fit(data)
    ax = study.plot(kind)
    assert ax.get_title(loc="left")
    study.plot("samples", quantity="Fe")


def test_figure_without_any_interval():
    study = wx.GroupComparison("river").fit(survey(2, 2))
    study.plot()
    data = survey()[["river"]].assign(Cd="<1")
    hidden = wx.GroupComparison("river").fit(data)
    with pytest.raises(SurveyError, match="no difference to draw"):
        hidden.plot()
    hidden.plot("campaign")


def test_wrong_tables():
    data = survey()
    with pytest.raises(SurveyError, match="'group' not found"):
        wx.GroupComparison().fit(data)
    with pytest.raises(SurveyError, match="one group only"):
        wx.GroupComparison("river").fit(data[:5])
    with pytest.raises(SurveyError, match="No column of numbers"):
        wx.GroupComparison("river").fit(data[["river"]])
    data["note"] = "clear"
    with pytest.raises(SurveyError, match="Not a column of numbers"):
        wx.GroupComparison("river").fit(data, quantities=["note"])
