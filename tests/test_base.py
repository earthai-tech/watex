import logging
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError as SklearnNotFittedError
from sklearn.utils.validation import check_is_fitted

import watex as wx
from watex.base import BaseSurveyModel
from watex.exceptions import NotFittedError


class Mean(BaseSurveyModel):
    _kind = "Mean value"
    _results = {"mean": "ohm.m", "count": ""}

    def __init__(self, *, scale=1.0):
        self.scale = scale

    def fit(self, data):
        self.mean_ = float(np.mean(data)) * self.scale
        self.count_ = len(data)
        return self._finish(
            ["Column 'rho' was read as 'resistivity'."]
        )


def test_parameters_and_clone():
    model = Mean(scale=2).fit([1, 2])
    other = clone(model)
    assert other.get_params() == {"scale": 2}
    assert not other.__sklearn_is_fitted__()
    with pytest.raises(TypeError):
        Mean(scal=2)


def test_not_fitted():
    model = Mean()
    for action in (
        lambda: model.mean_,
        model.summary,
        model.to_frame,
        lambda: check_is_fitted(model),
    ):
        with pytest.raises(SklearnNotFittedError):
            action()
    with pytest.raises(
        NotFittedError, match="`mean_` is available after `fit`"
    ):
        model.mean_  # noqa: B018
    assert not hasattr(model, "mean_")
    with pytest.raises(AttributeError, match="no attribute 'median_'"):
        model.median_  # noqa: B018


def test_results():
    model = Mean().fit([1, 2, 6])
    check_is_fitted(model)
    summary = model.summary()
    assert summary.mean == 3 and summary.units["mean"] == "ohm.m"
    assert "read as 'resistivity'" in str(summary)
    assert model.to_frame().to_dict("records") == [
        {"mean": 3.0, "count": 3}
    ]


def test_pickle():
    model = pickle.loads(pickle.dumps(Mean().fit([4])))
    assert model.mean_ == 4


def test_fit_must_set_every_result():
    class Bad(Mean):
        def fit(self, data):
            return self._finish([])

    with pytest.raises(RuntimeError, match="mean"):
        Bad().fit([1])


def test_messages_are_silent_unless_verbose(caplog):
    Mean().fit([1])
    assert not caplog.records
    with (
        wx.option_context(verbose=True),
        caplog.at_level(logging.INFO, "watex"),
    ):
        Mean().fit([1])
    assert "read as" in caplog.text
