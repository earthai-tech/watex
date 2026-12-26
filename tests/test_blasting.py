"""Vibration of blasts, and the charge that they allow."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import watex as wx
from watex.exceptions import SurveyError, ValidationError


def record(count, seed=0, constant=1500, exponent=1.5, scatter=0.25):
    random = np.random.default_rng(seed)
    r = random.uniform(100, 600, count)
    q = random.uniform(20, 120, count)
    noise = np.exp(scatter * random.standard_normal(count))
    v = constant * (r / np.sqrt(q)) ** -exponent * noise
    return pd.DataFrame({"distance": r, "charge": q, "speed": v})


def test_limit_follows_the_frequency():
    rules = wx.blast_rules("France")
    assert_allclose(
        rules.limit([0.5, 1, 5, 20, 80, 200]),
        [2, 2, 10, 10, 80 / 3, 80 / 3],
    )
    assert wx.BlastRules(speed=6).limit([3, 90]).tolist() == [6, 6]


def test_rules_of_a_country_can_change():
    rules = wx.blast_rules("COTE D'IVOIRE")
    assert (rules.house_distance, rules.other_distance) == (500, 100)
    mine = rules.change(house_distance=300, speed=5)
    assert (mine.house_distance, mine.limit()) == (300, 5)
    assert rules.house_distance == 500
    assert any("500 m" in text for text in rules.sources)


@pytest.mark.parametrize(
    "values",
    [
        {"speed": 0},
        {"air": -1},
        {"house_distance": -5},
        {"weights": [(5, 1), (1, 5)]},
        {"weights": [(1, 0)]},
        {"colour": 3},
    ],
)
def test_wrong_rules(values):
    with pytest.raises(ValidationError):
        wx.BlastRules().change(**values)


def test_unknown_country_and_kind_of_rules():
    with pytest.raises(ValidationError, match="Write yours"):
        wx.blast_rules("atlantis")
    with pytest.raises(ValidationError, match="name of a country"):
        wx.BlastVibration(rules=3).fit()


def test_charge_and_prediction_agree():
    law = wx.BlastVibration(chance=0.1).fit(record(12))
    distance = [150, 400, 900]
    charge = law.max_charge(distance, distance_error=[0, 10, 30])
    found = law.predict(
        distance, charge["charge"], distance_error=[0, 10, 30]
    )
    assert_allclose(found["chance"], 0.1, rtol=0.01)
    found = law.predict(distance, charge["charge_middle"])
    assert_allclose(found["speed"], 10, rtol=1e-4)
    assert_allclose(found["chance"], 0.5, atol=1e-3)


def test_no_blast_too_close_to_a_house():
    law = wx.BlastVibration("côte d'ivoire").fit()
    found = law.max_charge([499, 500])
    assert found["allowed"].tolist() == [False, True]
    assert found["charge"][0] == 0 < found["charge"][1]
    law = wx.BlastVibration({"house_distance": 300}).fit()
    assert law.max_charge(499)["allowed"].all()


def test_blasts_correct_the_law():
    law = wx.BlastVibration().fit(record(200))
    assert_allclose(law.exponent_, 1.5, atol=0.1)
    speed = law.predict(300, 50)["speed"][0]
    assert_allclose(speed, 1500 * (300 / 50**0.5) ** -1.5, rtol=0.1)
    assert_allclose(law.scatter_, np.exp(0.25), rtol=0.05)
    usual = wx.BlastVibration().fit().max_charge(400)["charge"][0]
    assert not law.fit_log_
    law.fit(record(30, constant=1140, exponent=1.6))
    assert law.max_charge(400)["charge"][0] > 1.3 * usual


def test_one_strong_blast_makes_the_charge_smaller():
    usual = wx.BlastVibration().fit().max_charge(400)["charge"][0]
    strong = record(1, constant=6000)
    law = wx.BlastVibration().fit(strong)
    assert law.max_charge(400)["charge"][0] < usual


def test_charge_is_careful_on_other_sites():
    random = np.random.default_rng(5)
    passed = []
    for seed in range(60):
        site = {
            "constant": 1140 * np.exp(random.uniform(-0.8, 0.8)),
            "exponent": 1.6,
            "scatter": random.uniform(0.2, 0.4),
        }
        law = wx.BlastVibration().fit(record(10, seed, **site))
        q = law.max_charge(400)["charge"][0]
        noise = site["scatter"] * random.standard_normal(500)
        v = site["constant"] * (400 / q**0.5) ** -1.6 * np.exp(noise)
        passed.append(np.mean(v > 10))
    assert 0.01 < np.mean(passed) < 0.07


def test_what_the_log_says():
    assert "seismograph" in wx.BlastVibration().fit().fit_log_[0]
    table = record(6).assign(frequency=3.0)
    table.loc[0, "speed"] = np.nan
    log = " ".join(wx.BlastVibration().fit(table).fit_log_)
    for words in ("1 records without", "5 records only", "low freq"):
        assert words in log
    flat = record(80, exponent=0.3, constant=20)
    log = " ".join(wx.BlastVibration().fit(flat).fit_log_)
    assert "falls slowly" in log


def test_outside_of_the_records():
    law = wx.BlastVibration().fit(record(20))
    found = law.predict([300, 5000], 50)
    assert found["outside"].tolist() == [False, True]


@pytest.mark.parametrize(
    ("values", "words"),
    [
        ({"distance": 0, "charge": 1}, "over 0 m"),
        ({"distance": 5, "charge": 0}, "over 0 kg"),
        ({"distance": np.nan, "charge": 1}, "missing"),
        ({"distance": [1, 2], "charge": [1, 2, 3]}, "same length"),
        (
            {"distance": 5, "charge": 1, "distance_error": -1},
            "0 or more",
        ),
    ],
)
def test_wrong_places(values, words):
    with pytest.raises(ValidationError, match=words):
        wx.BlastVibration().fit().predict(**values)


def test_wrong_blasts():
    with pytest.raises(ValidationError, match="must be a table"):
        wx.BlastVibration().fit([1, 2])
    with pytest.raises(SurveyError, match="No blast"):
        wx.BlastVibration().fit(record(3) * 0)


def test_figures():
    for law in (
        wx.BlastVibration("cote d'ivoire").fit(),
        wx.BlastVibration().fit(record(8)),
    ):
        for kind in ("law", "charge"):
            ax = law.plot(kind)
            assert ax.lines
            plt.close(ax.figure)
    with pytest.raises(ValidationError, match="kind"):
        law.plot("map")
