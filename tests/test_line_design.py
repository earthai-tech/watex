"""Choose the array of a line before the field work."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import NotFittedError, ValidationError

SMALL = {"length": 75, "n_trials": 2, "random_state": 0}


@pytest.fixture(scope="module")
def design():
    return wx.LineDesign(
        60,
        800,
        top=6,
        width=10,
        arrays=["wenner", "dipole_dipole"],
        **SMALL,
    ).fit()


def test_the_best_plan_sees_the_target(design):
    plans = design.plans_
    assert design.best_ == "dipole_dipole, 5 m"
    assert design.seen_ == plans.loc[design.best_, "seen"] == 100
    # Wenner has a stronger signal, and shows less of a deep target.
    weak, strong = plans["weakest"][::-1]
    assert weak < strong
    assert plans["found"].iloc[1] < plans["found"].iloc[0] < 1
    assert (plans["electrodes"] == 16).all()
    assert len(design.trials_) == 4
    assert "best" in design.to_frame()


def test_time_counts_the_injections(design):
    survey = design.surveys_["dipole_dipole, 5 m"]
    one = design.plans_.loc["dipole_dipole, 5 m", "minutes"]
    assert one == pytest.approx(len(survey) * 6 / 60)
    pairs = survey.to_frame()[["a", "b"]].drop_duplicates()
    many = wx.LineDesign(60, 800, top=6, width=10, channels=50)
    assert many._time(survey) == pytest.approx(6 * len(pairs))


def test_no_plan_sees_a_target_too_deep():
    found = wx.LineDesign(
        60, 800, top=30, width=5, arrays=["wenner"], **SMALL
    ).fit()
    assert found.seen_ == 0
    assert "No plan" in found.fit_log_[0]


def test_noise_loses_the_weak_values():
    found = wx.LineDesign(
        60,
        800,
        top=6,
        width=10,
        noise=20,
        arrays=["dipole_dipole"],
        **SMALL,
    ).fit()
    assert found.plans_["lost"].iloc[0] > 10
    assert any("lost in the noise" in t for t in found.fit_log_)


def test_a_block_with_a_high_resistivity_under_a_cover():
    found = wx.LineDesign(
        2000,
        100,
        top=3,
        bottom=12,
        width=15,
        cover=(1, 40),
        arrays=["dipole_dipole"],
        **SMALL,
    ).fit()
    assert found.plans_["found"].iloc[0] > 1.5


def test_sequence_for_the_instrument(design, tmp_path):
    path = design.to_sequence(tmp_path / "plan.csv")
    table = pd.read_csv(path)
    assert list(table)[:5] == ["number", *"ABMN"]
    assert table[list("ABMN")].min().min() == 1
    assert table[list("ABMN")].max().max() == 16
    np.testing.assert_allclose(table["xa"], 5 * (table["A"] - 1))
    text = design.to_sequence(tmp_path / "w.txt", "wenner, 5 m")
    assert text.read_text().startswith("number\tA\tB\tM\tN")
    with pytest.raises(ValidationError, match="must be one of"):
        design.to_sequence(path, "other")


def test_plot(design):
    ax = design.plot()
    assert [b.get_width() for b in ax.patches] == [
        *design.plans_["seen"][::-1]
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"target": 700}, "No survey can show it"),
        ({"bottom": 4}, "below `top`"),
        ({"width": 60}, "three times longer"),
        ({"cover": (1,)}, "thickness"),
        ({"spacings": [20]}, "Use 8 or more"),
        ({"arrays": ["pole"]}, "arrays"),
    ],
)
def test_wrong_options(change, message):
    options = {"target": 60, "rock": 800, "top": 6, "width": 10}
    model = wx.LineDesign(**{**options, **SMALL, **change})
    with pytest.raises(ValidationError, match=message):
        model.fit()
    with pytest.raises(NotFittedError):
        model.to_sequence("a.csv")
