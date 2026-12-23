import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.utils.estimator_checks import check_estimator

import watex as wx
from watex.exceptions import ValidationError
from watex.uncertainty import (
    ConformalClassifier,
    ConformalRegressor,
    check_coverage,
)


def sites(n, seed=0):
    """Simulate flows whose error grows with the flow."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, (n, 2))
    level = 1 + X[:, 0]
    return X, level * (1 + 0.15 * rng.normal(size=n))


@pytest.mark.parametrize(
    "model",
    [
        ConformalRegressor(LinearRegression(), coverage=0.6),
        ConformalClassifier(LogisticRegression()),
    ],
    ids=["numbers", "classes"],
)
@pytest.mark.filterwarnings("ignore")
def test_scikit_learn_checks(model):
    check_estimator(model)


@pytest.mark.parametrize("coverage", [0.5, 0.8, 0.95])
def test_intervals_hold_the_asked_part(coverage):
    X, y = sites(300)
    new, truth = sites(4000, seed=1)
    model = ConformalRegressor(LinearRegression(), coverage=coverage)
    table = model.fit(X, y).predict_interval(new)
    inside = (table["low"] <= truth) & (truth <= table["high"])
    assert inside.mean() == pytest.approx(coverage, abs=0.06)
    # The same model can give another coverage without a new fit.
    wide = model.predict_interval(new, coverage=0.99)
    assert (wide["high"] >= table["high"]).all()


def test_scaled_intervals_are_fair_to_large_flows():
    X, y = sites(400)
    tables = [
        check_coverage(
            ConformalRegressor(LinearRegression(), scaled=s), X, y
        )
        for s in (True, False)
    ]
    scaled, same = (t.loc["high", "coverage"] for t in tables)
    assert scaled > same + 0.05
    assert tables[0].loc["all", "sites"] == 400


def test_flow_is_never_negative():
    X, y = sites(60)
    model = ConformalRegressor(LinearRegression(), coverage=0.95)
    low = model.fit(X, y * 0.01).predict_interval(-X)["low"]
    assert low.min() == 0
    assert model.fit(X, y - 100).minimum_ == -np.inf


def test_chance():
    X, y = sites(500)
    new, truth = sites(4000, seed=2)
    model = ConformalRegressor(LinearRegression()).fit(X, y)
    chance = model.predict_chance(new, 6)
    assert ((chance > 0) & (chance < 1)).all()
    for low in (0.0, 0.25, 0.5, 0.75):
        near = (chance >= low) & (chance < low + 0.25)
        assert (truth[near] > 6).mean() == pytest.approx(
            chance[near].mean(), abs=0.1
        )


def test_calibrate_in_another_area():
    X, y = sites(200)
    new, truth = sites(3000, seed=3)
    truth = truth + 4  # The model is wrong here.
    model = ConformalRegressor(LinearRegression()).fit(X, y)

    def coverage():
        table = model.predict_interval(new[500:])
        return (
            (table["low"] <= truth[500:])
            & (truth[500:] <= table["high"])
        ).mean()

    assert coverage() < 0.5
    model.calibrate(new[:500], truth[:500])
    assert coverage() == pytest.approx(0.9, abs=0.04)


def test_new_areas():
    X, flow = wx.datasets.load_bagoue(return_X_y=True)
    wet = flow > 0
    X, flow = X[wet], flow[wet]
    places = X[["easting", "northing"]]
    cv = wx.SpatialBlockKFold(block_size=20_000)
    ridge = wx.GroundwaterRegressor("ridge", features=["power"])
    model = ConformalRegressor(ridge, cv=cv)
    table = check_coverage(model, X, flow, cv=cv, groups=places)
    assert table.loc["all", "coverage"] > 0.85
    found = model.fit(X, flow, groups=places).predict_interval(X)
    assert found.index.equals(X.index)


def test_sets_reach_the_coverage_in_a_rare_class():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(900) < 0.12, "dry", "wet")
    X = rng.normal(size=(900, 2)) + 1.2 * (y == "wet")[:, None]
    tables = [
        check_coverage(
            ConformalClassifier(LogisticRegression(), by_class=b), X, y
        )["coverage"]
        for b in (True, False)
    ]
    assert tables[0]["dry"] > 0.83
    assert tables[1]["dry"] < 0.7
    assert tables[1]["all"] == pytest.approx(0.9, abs=0.03)


def test_sets_always_hold_the_best_class():
    X, y = sites(80)
    model = ConformalClassifier(LogisticRegression(), coverage=0.5)
    model.fit(X, y > 6)
    possible = model.predict_set(X).to_numpy()
    best = model.predict_proba(X).argmax(axis=1)
    assert possible[np.arange(80), best].all()
    # Three sites can not measure a coverage of 90%.
    few = np.where(np.arange(80) < 3, "rare", "usual")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rare = ConformalClassifier(LogisticRegression()).fit(X, few)
    assert rare.predict_set(X)["rare"].all()


def test_errors():
    X, y = sites(12)
    with pytest.raises(ValidationError, match="90 percent is 0.9"):
        ConformalRegressor(LinearRegression(), coverage=90).fit(X, y)
    model = ConformalRegressor(LinearRegression(), coverage=0.95)
    with pytest.raises(ValidationError, match="It needs 19"):
        model.fit(X, y).predict_interval(X)
    with pytest.raises(ValidationError, match="predict_proba"):
        ConformalClassifier(wx.GroundwaterClassifier("svm")).fit(
            X, y > np.median(y)
        )
    sets = ConformalClassifier(LogisticRegression())
    sets.fit(X, y > np.median(y))
    with pytest.raises(ValidationError, match="does not know"):
        sets.calibrate(X, pd.Series(["other"] * 12))
