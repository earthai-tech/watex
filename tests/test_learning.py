import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.estimator_checks import check_estimator

import watex as wx
from watex.exceptions import (
    SurveyError,
    ValidationError,
    WatexWarning,
)

BLOCK = 10_000


@pytest.fixture(scope="module")
def wet():
    X, flow = wx.datasets.load_bagoue(return_X_y=True)
    return X[flow > 0], flow[flow > 0]


@pytest.fixture(scope="module")
def places(wet):
    return wet[0][["easting", "northing"]]


# --- scikit-learn contract -------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        wx.GroundwaterClassifier(RandomForestClassifier(10)),
        wx.GroundwaterClassifier("svm"),
        wx.GroundwaterRegressor(RandomForestRegressor(10)),
        wx.GroundwaterRegressor("ridge"),
    ],
    ids=["forest classes", "svm", "forest numbers", "ridge"],
)
@pytest.mark.filterwarnings("ignore")
def test_scikit_learn_checks(model):
    check_estimator(model)


# --- spatial validation ----------------------------------------------


def test_no_block_is_in_both_sets(wet, places):
    cv = wx.SpatialBlockKFold(block_size=BLOCK)
    xy = places.to_numpy()
    cells = np.floor((xy - xy.min(axis=0)) / BLOCK)
    seen = []
    for train, test in cv.split(wet[0], groups=places):
        a = {tuple(c) for c in cells[train]}
        b = {tuple(c) for c in cells[test]}
        assert not a & b
        assert len(train) + len(test) == len(xy)
        seen += list(test)
    assert sorted(seen) == list(range(len(xy)))
    assert cv.get_n_splits() == 5
    assert "block_size=10000" in repr(cv)


def test_buffer(wet, places):
    cv = wx.SpatialBlockKFold(block_size=BLOCK, buffer=2000)
    xy = places.to_numpy()
    for train, test in cv.split(wet[0], groups=places):
        gaps = xy[train][:, None] - xy[test][None]
        assert np.hypot(*gaps.T).min() >= 2000
    with pytest.raises(SurveyError, match="no training site"):
        cv.buffer = 1e6
        next(cv.split(wet[0], groups=places))


def test_split_errors_explain(places):
    split = wx.SpatialBlockKFold(block_size=1e6).split
    with pytest.raises(SurveyError, match="only 1 block"):
        next(split(places, groups=places))
    with pytest.raises(ValidationError, match="Give the coordinates"):
        next(split(places))
    with pytest.raises(SurveyError, match="to_utm"):
        degrees = pd.DataFrame({"lon": [1.0, 2], "lat": [1.0, 2]})
        next(split(degrees, groups=degrees))
    with pytest.raises(SurveyError, match="two columns"):
        next(split(places, groups=places["easting"]))
    with pytest.raises(ValidationError, match="`block_size`"):
        wx.SpatialBlockKFold(block_size=0)


def test_validation_sees_a_model_that_only_knows_its_area():
    # The class depends on the area only, and changes between areas.
    random = np.random.default_rng(0)
    xy = random.uniform(0, 100_000, (600, 2))
    areas = random.integers(0, 2, (10, 10))
    cells = (xy // BLOCK).astype(int)
    y = areas[cells[:, 0], cells[:, 1]]
    table = wx.validate_spatially(
        wx.GroundwaterClassifier(KNeighborsClassifier(3)),
        xy,
        y,
        places=xy,
        block_size=BLOCK,
    )
    assert table.loc["simple guess", "score"] == pytest.approx(0.5)
    assert table.loc["random sites", "score"] > 0.8
    assert table.loc["new areas", "score"] < 0.65


def test_validation_of_numbers_and_text(wet, places):
    table = wx.validate_spatially(
        wx.GroundwaterRegressor("ridge"),
        *wet,
        places=places,
        block_size=BLOCK,
        scoring="neg_mean_absolute_error",
    )
    score = table["score"]
    assert score["new areas"] > score["simple guess"]


def test_splitter_works_in_scikit_learn(wet, places):
    X, flow = wet
    scores = cross_val_score(
        wx.GroundwaterClassifier("logistic"),
        X,
        flow > 1,
        groups=places,
        cv=wx.SpatialBlockKFold(4, block_size=BLOCK),
    )
    assert scores.shape == (4,)


# --- models ----------------------------------------------------------


@pytest.mark.parametrize("name", ["random_forest", "svm", "logistic"])
def test_classifier_on_a_table(wet, name):
    X, flow = wet
    y = wx.flow_classes(flow)
    model = wx.GroundwaterClassifier(name, random_state=0).fit(X, y)
    assert model.features_ == [
        "power",
        "magnitude",
        "shape",
        "type",
        "sfi",
        "ohmic_area",
        "geology",
    ]
    assert any("'lwi'" in line for line in model.fit_log_)
    assert model.score(X, y) > 0.6
    # Order, extra columns and new words do not matter.
    new = X[model.features_[::-1]].assign(note="x", geology="BASALT")
    assert set(model.predict(new)) <= set(model.classes_)
    assert hasattr(model, "predict_proba") == (name != "svm")
    if name != "svm":
        assert model.predict_proba(new).sum(axis=1) == pytest.approx(1)
    with pytest.raises(ValidationError, match="'power' not found"):
        model.predict(X.drop(columns="power"))


def test_regressor_on_a_table(wet):
    X, flow = wet
    model = wx.GroundwaterRegressor(random_state=0).fit(X, flow)
    assert model.score(X, flow) > 0.5
    again = wx.GroundwaterRegressor(random_state=0).fit(X, flow)
    assert (model.predict(X) == again.predict(X)).all()
    with pytest.raises(ValidationError, match="GroundwaterClassifier"):
        model.fit(X, wx.flow_classes(flow))


def test_chosen_features(wet):
    X, flow = wet
    model = wx.GroundwaterRegressor("svm", features=["power", "lwi"])
    assert model.fit(X, flow).features_ == ["power", "lwi"]
    assert model.fit_log_ == []
    with pytest.raises(ValidationError, match="'pwr' not found"):
        model.set_params(features=["pwr"]).fit(X, flow)
    with pytest.raises(ValidationError, match="needs a DataFrame"):
        model.fit(X[["power"]].to_numpy(), flow)
    with pytest.raises(ValidationError, match="Did you mean 'ridge'"):
        wx.GroundwaterRegressor("rigde").fit(X, flow)


def test_warns_when_a_filled_value_gives_the_answer(wet):
    X, flow = wx.datasets.load_bagoue(return_X_y=True)
    y = wx.flow_classes(flow)
    model = wx.GroundwaterClassifier("logistic")
    with pytest.warns(WatexWarning, match="'sfi' is 0 at 60 sites"):
        model.fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.set_params(features=["power", "magnitude"]).fit(X, y)
        wx.GroundwaterClassifier("logistic").fit(
            wet[0], wx.flow_classes(wet[1])
        )


# --- features --------------------------------------------------------


def test_flow_classes():
    out = wx.flow_classes([0, 0.1, 1, 1.1, 3, 3.1])
    assert out.tolist() == ["FR0", "FR1", "FR1", "FR2", "FR2", "FR3"]
    two = wx.flow_classes([1, 2], limits=[1], names=["poor", "good"])
    assert two.tolist() == ["poor", "good"]
    with pytest.raises(ValidationError, match="make 2 classes"):
        wx.flow_classes([1], limits=[1], names=["poor"])
    with pytest.raises(ValidationError, match="zero or more"):
        wx.flow_classes([-1])


def test_collect_features_feeds_a_model():
    data = wx.datasets
    sites = {}
    for line in (1, 2, 3):
        erp = wx.ResistivityProfiling().fit(data.load_gbalo(line=line))
        ves = wx.VerticalSounding(n_layers=2).fit(
            data.load_gbalo("ves", sounding=f"SE{line}")
        )
        sites[f"line {line}"] = [erp, ves]
    sites["ERP only"] = erp
    table = wx.collect_features(sites)
    assert list(table.index) == list(sites)
    assert {"power", "shape", "easting", "thickness_1"} <= set(table)
    assert not {"station", "misfit", "depth_1"} & set(table)
    assert np.isnan(table.loc["ERP only", "ohmic_ratio"])
    model = wx.GroundwaterClassifier("logistic")
    assert model.fit(table, [0, 1, 0, 1]).predict(table).shape == (4,)

    with pytest.raises(ValidationError, match="two surveys of one"):
        wx.collect_features({"a": [erp, erp]})
    with pytest.raises(ValidationError, match="fitted WATex surveys"):
        wx.collect_features({"a": [3]})
    with pytest.raises(ValidationError, match="as a dict"):
        wx.collect_features([erp])


def test_equal_blocks_always_go_to_the_same_fold():
    # Ten blocks of three sites: only their order can decide.
    places = np.repeat(np.arange(10.0), 3)[:, None] * [1000, 0]
    cv = wx.SpatialBlockKFold(block_size=500)
    tests = [
        sorted({int(b) for b in places[test, 0] // 1000})
        for _, test in cv.split(places, groups=places)
    ]
    assert tests == [[4, 9], [3, 8], [2, 7], [1, 6], [0, 5]]
