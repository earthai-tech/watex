import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC
from sklearn.utils.estimator_checks import check_estimator

import watex as wx
from watex.exceptions import ValidationError, WatexWarning

FOREST = RandomForestClassifier(60, min_samples_leaf=3)


def aquifers(seed, known=4, n=900):
    """Simulate layers of three aquifers, few with a known K."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(3, 6))
    truth = rng.integers(0, 3, n)
    X = centers[truth] + rng.normal(size=(n, 6))
    names = np.array(["K1", "K2", "K3"], dtype=object)[truth]
    y = np.full(n, None, dtype=object)
    for name in ("K1", "K2", "K3"):
        layers = np.flatnonzero(names[:600] == name)
        y[rng.choice(layers, known, replace=False)] = name
    return X, y, names


@pytest.fixture(scope="module")
def hongliu():
    X, k = wx.datasets.load_hongliu(return_X_y=True)
    return X, wx.permeability_classes(k)


@pytest.fixture(scope="module")
def fitted(hongliu):
    model = wx.MXS(FOREST, min_agreement=0, random_state=0)
    return model.fit(*hongliu)


@pytest.mark.parametrize(
    "model",
    [wx.MXS(RandomForestClassifier(10)), wx.MXS("svm", n_groups=2)],
    ids=["forest", "svm"],
)
@pytest.mark.filterwarnings("ignore")
def test_scikit_learn_checks(model):
    check_estimator(model)


@pytest.mark.parametrize("estimator", [FOREST, SVC(C=2)])
def test_layers_without_k_help(estimator):
    scores = []
    for seed in range(8):
        X, y, truth = aquifers(seed)
        known = np.flatnonzero(~pd.isna(y))
        few = wx.GroundwaterClassifier(estimator, random_state=seed)
        few.fit(X[known], y[known].tolist())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WatexWarning)
            mxs = wx.MXS(estimator, random_state=seed)
            mxs.fit(X[:600], y[:600])
        scores.append(
            [
                balanced_accuracy_score(
                    truth[600:], m.predict(X[600:])
                )
                for m in (few, mxs)
            ]
        )
    alone, mixed = np.mean(scores, axis=0)
    assert mixed > alone + 0.03


def test_groups_that_do_not_follow_k_are_not_used(hongliu):
    rng = np.random.default_rng(0)
    X, _, _ = aquifers(0)
    log = rng.normal(size=len(X))
    X = np.c_[X, log]
    truth = np.where(log > 0, "K2", "K1").astype(object)
    y = np.where(np.arange(len(X)) < 40, truth, None)
    known = X[:40], y[:40].tolist()
    model = wx.MXS("svm", random_state=0)
    with pytest.warns(WatexWarning, match="known layers only"):
        model.fit(X, y)
    assert not model.uses_groups_
    alone = wx.GroundwaterClassifier("svm", random_state=0).fit(*known)
    good = [
        balanced_accuracy_score(truth[40:], m.predict(X[40:]))
        for m in (model, alone)
    ]
    assert good[0] > good[1] - 0.05
    assert set(model.predict_labels(X)) == {"K1", "K2"}
    with pytest.warns(WatexWarning, match="agree with the known"):
        wx.MXS("svm").fit(*hongliu)


def test_known_k_is_kept(hongliu, fitted):
    # WATex 0.3.3 replaced the measured classes with 0.
    y = hongliu[1]
    known = ~pd.isna(y)
    assert (fitted.labels_[known] == y[known]).all()
    assert all(name.endswith("*") for name in fitted.labels_[~known])


def test_similarity(hongliu, fitted):
    y = hongliu[1]
    counts, shares = fitted.counts_, fitted.similarity_
    assert counts.to_numpy().sum() == 382
    assert counts.loc["K1", 2] == sum(
        (fitted.groups_ == 2) & (y == "K1")
    )
    np.testing.assert_allclose(shares.sum(), 1)
    assert shares.loc["K1", 2] > 0.5
    assert "K12*" in fitted.labels_
    sizes = np.bincount(fitted.groups_)[1:]
    assert (np.diff(sizes) <= 0).all()


def test_predictions_are_classes(hongliu, fitted):
    X = hongliu[0]
    proba = fitted.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert set(fitted.predict(X)) <= set(fitted.classes_)
    np.testing.assert_allclose(
        fitted.predict_risk(X), 1 - proba.max(axis=1)
    )
    assert set(fitted.predict_labels(X)) <= set(fitted.labels_)
    assert "borehole" not in fitted.features_


def test_threshold_only_changes_names(hongliu, fitted):
    X, y = hongliu
    strict = clone(fitted).set_params(threshold=1.0)
    strict.fit(X, y)
    assert "2*" in strict.labels_
    assert (strict.predict(X) == fitted.predict(X)).all()


def test_group_without_k():
    X = np.r_[np.zeros((20, 1)), np.ones((20, 1)), np.full((20, 1), 9)]
    X = X + np.random.default_rng(0).normal(0, 0.01, X.shape)
    y = pd.Series([None] * 60, dtype=object)
    y[0], y[1], y[25] = "K1", "K1", "K2"
    model = wx.MXS("svm", random_state=0).fit(X, y)
    empty = model.groups_[-1]
    assert model.similarity_[empty].isna().all()
    assert model.labels_[-1] == f"{empty}*"
    np.testing.assert_allclose(
        model.predict_proba([[9.0]])[0], [2 / 3, 1 / 3]
    )
    assert model.agreement_ == 1


def test_number_of_groups(hongliu):
    X = np.repeat([[0.0], [10.0], [20.0], [30.0]], 15, axis=0)
    X = X + np.random.default_rng(1).normal(size=X.shape)
    y = np.full(60, np.nan)
    y[[0, 15, 30, 45]] = [1, 2, 1, 2]
    model = wx.MXS("svm", n_groups="auto", random_state=0).fit(X, y)
    assert model.groups_.max() == 4
    assert "4 groups" in " ".join(model.fit_log_)
    assert model.predict([[10.0]]) == [2]


def test_errors(hongliu):
    X, y = hongliu
    k = wx.datasets.load_hongliu()["k"]
    with pytest.raises(ValidationError, match="permeability_classes"):
        wx.MXS().fit(X, k)
    with pytest.raises(ValidationError, match="unknown in all"):
        wx.MXS().fit(X, np.full(len(X), np.nan))
    for wrong in (0, 2.5, "elbow"):
        with pytest.raises(ValidationError, match="n_groups"):
            wx.MXS(n_groups=wrong).fit(X, y)
    with pytest.raises(ValidationError, match="min_agreement"):
        wx.MXS(min_agreement=40).fit(X, y)
    with pytest.raises(ValidationError, match="threshold"):
        wx.MXS(threshold=75).fit(X, y)


def test_permeability_classes():
    out = wx.permeability_classes([0.01, np.nan, 0.0101, 0.07, 1])
    assert out.tolist() == ["K1", None, "K2", "K2", "K3"]
    assert wx.permeability_classes(
        [1, 9], limits=[5], names=["low", "high"]
    ).tolist() == ["low", "high"]
    with pytest.raises(ValidationError, match="not as 0"):
        wx.permeability_classes([0, 0.1])


@pytest.mark.filterwarnings("ignore::watex.exceptions.WatexWarning")
def test_validate_boreholes(hongliu):
    X, y = hongliu
    holes = X["borehole"]
    tables = [
        wx.validate_boreholes(m, X, y, boreholes=holes)["score"]
        for m in (wx.GroundwaterClassifier("svm"), wx.MXS("svm"))
    ]
    for scores in tables:
        # The layers of one pumping test share one K.
        assert scores["random layers"] > 0.7
        assert scores["new boreholes"] < 0.45
        assert scores["simple guess"] <= 0.34
    k = wx.datasets.load_hongliu()["k"]
    numbers = wx.validate_boreholes(
        wx.GroundwaterRegressor("ridge"), X, k, boreholes=holes
    )
    assert numbers.loc["simple guess", "score"] <= 0
    with pytest.raises(ValidationError, match="two boreholes"):
        wx.validate_boreholes(
            wx.MXS(), X, y, boreholes=np.ones(len(X))
        )
    with pytest.raises(ValidationError, match="same length"):
        wx.validate_boreholes(wx.MXS(), X, y, boreholes=[1, 2])


def test_reference():
    assert "permeability coefficient" in wx.cite("learning.mxs")
