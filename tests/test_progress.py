import contextlib
import importlib
import inspect
import io
import pickle
import pkgutil
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone

import watex as wx
from watex.api import (
    Tracked,
    current_tracker,
    listen,
    progress,
    tracked,
)
from watex.exceptions import (
    ConvergenceWarning,
    NotFittedError,
    ValidationError,
    WatexWarning,
)


class Terminal(io.StringIO):
    def isatty(self):
        return True


class Slow(Tracked, BaseEstimator):
    """Some steps, as an inversion has."""

    _results = {"misfit": "%"}

    def __init__(self, steps=3, inner=None, fail=None, verbose=None):
        self.steps = steps
        self.inner = inner
        self.fail = fail
        self.verbose = verbose

    def fit(self, X=None):
        tracker = current_tracker()
        with tracker.stage("search", self.steps) as stage:
            for i in range(self.steps):
                if i == self.fail:
                    raise ValueError("bad")
                stage.debug("a detail")
                stage.step(misfit=3.0 - i)
            stage.end("converged")
        if self.inner is not None:
            self.inner.fit(X)
        self.misfit_ = 1.234
        self.fit_log_ = ["a decision"]
        return self

    @tracked
    def explore(self):
        for _ in current_tracker().loop(range(2), "models"):
            pass
        return self


class Child(Slow):
    def fit(self, X=None):
        return super().fit(X)


def _in_a_terminal(monkeypatch):
    monkeypatch.setattr(progress, "_REDRAW", 0.0)
    with contextlib.redirect_stdout(Terminal()) as out:
        Slow(verbose=1).fit()
    return out.getvalue()


@pytest.fixture(scope="module")
def line():
    plan = wx.make_survey("wenner", n_electrodes=16)
    mesh = wx.Mesh2D.from_survey(plan)
    ground = wx.Ground2D(mesh, mesh.fill(100))
    return ground.simulate(plan, random_state=0)


def _estimators():
    found = {}
    for module in pkgutil.walk_packages(wx.__path__, "watex."):
        if module.name.endswith("_adapters"):
            continue
        for name, item in vars(
            importlib.import_module(module.name)
        ).items():
            if (
                inspect.isclass(item)
                and issubclass(item, BaseEstimator)
                and item.__module__.startswith("watex.")
                and hasattr(item, "fit")
                and not name.startswith("_")
            ):
                found[item.__name__] = item
    return found


@pytest.mark.parametrize("name", sorted(_estimators()))
def test_every_estimator_can_be_followed(name):
    estimator = _estimators()[name]
    options = list(inspect.signature(estimator).parameters.values())
    assert options[-1].name == "verbose"
    assert options[-1].default is None
    assert options[-1].kind is inspect.Parameter.KEYWORD_ONLY
    assert estimator.fit._is_tracked
    assert "verbose : int, optional" in estimator.__doc__


def test_silent_by_default(capsys):
    model = Slow().fit().explore()
    assert capsys.readouterr().out == ""
    history = model.fit_history_
    assert list(history["stage"]) == ["search"] * 3 + ["models"] * 2
    assert list(history["misfit"][:3]) == [3.0, 2.0, 1.0]
    assert (history["seconds"] >= 0).all()


def test_level_1_gives_the_result_only(capsys):
    Slow(verbose=1).fit()
    text = capsys.readouterr().out
    assert text.startswith("Slow: done in")
    assert text.endswith("misfit 1.23 %\n")
    assert text.count("\n") == 1


def test_level_2_gives_steps_and_decisions(capsys):
    Slow(verbose=2).fit()
    text = capsys.readouterr().out
    assert "2/3   misfit 2 " in text
    assert "converged" in text
    assert "note: a decision" in text
    assert "a detail" not in text


@pytest.mark.parametrize("level", [3, 10, np.int64(3)])
def test_level_3_gives_details(capsys, level):
    Slow(verbose=level).fit()
    assert capsys.readouterr().out.count("a detail") == 3


@pytest.mark.parametrize("value", [-1, 1.5, "yes"])
def test_wrong_levels(value):
    with pytest.raises(ValidationError, match="verbose"):
        Slow(verbose=value).fit()
    with pytest.raises(ValidationError, match="verbose"):
        wx.set_options(verbose=value)


def test_session_option_and_its_exceptions(capsys):
    with wx.option_context(verbose=1):
        Slow(verbose=0).fit()
        assert capsys.readouterr().out == ""
        Slow().fit()
        assert "done" in capsys.readouterr().out


def test_bar_in_a_terminal(monkeypatch):
    text = _in_a_terminal(monkeypatch)
    assert "Slow: search [######" in text
    assert "3/3   misfit 1" in text
    # The bar is removed before the last line.
    before, last = text.rsplit("\r", 1)
    assert before.endswith(" ")
    assert last.startswith("Slow: done in")


def test_long_bars_are_cut(monkeypatch):
    monkeypatch.setenv("COLUMNS", "30")
    bars = _in_a_terminal(monkeypatch).split("\r")[:-1]
    assert max(map(len, bars)) <= 29


def test_a_file_gets_few_lines(capsys, monkeypatch):
    monkeypatch.setattr(progress, "_SPARSE", 0.0)
    Slow(verbose=1).fit()
    text = capsys.readouterr().out
    assert "\r" not in text
    assert "Slow: search 1/3   misfit 3" in text


def test_a_fit_inside_another(capsys):
    Slow(inner=Slow(), verbose=1).fit()
    assert capsys.readouterr().out.count("done") == 1
    Slow(inner=Slow(), verbose=3).fit()
    assert "\n  Slow:   " in capsys.readouterr().out
    Slow(inner=Slow(verbose=0), verbose=3).fit()
    assert "\n  Slow:   " not in capsys.readouterr().out


def test_super_does_not_repeat(capsys):
    model = Child(verbose=1).fit()
    assert capsys.readouterr().out.count("done") == 1
    assert len(model.fit_history_) == 3


def test_an_error_says_where(capsys):
    model = Slow(fail=1, verbose=1)
    with pytest.raises(ValueError, match="bad"):
        model.fit()
    text = capsys.readouterr().out
    assert "by ValueError in 'search', 1/3 done" in text
    assert len(model.fit_history_) == 1
    # The next fit is not taken for an inner one.
    Slow(verbose=1).fit()
    assert capsys.readouterr().out.startswith("Slow: done")


def test_history_needs_a_fit():
    with pytest.raises(NotFittedError, match="fit_history_"):
        _ = Slow().fit_history_
    with pytest.raises(NotFittedError):
        _ = wx.ERT().fit_history_


def test_outside_of_a_fit(capsys):
    assert list(current_tracker().loop([1, 2], "x")) == [1, 2]
    assert capsys.readouterr().out == ""


def test_copies(line):
    model = wx.ERT(verbose=0).fit(line)
    again = pickle.loads(pickle.dumps(model))
    pd.testing.assert_frame_equal(
        again.fit_history_, model.fit_history_
    )
    assert clone(model).verbose == 0
    assert not hasattr(clone(model), "_fit_history")


def test_the_inversion_is_followed(line, capsys):
    model = wx.ERT(verbose=2).fit(line)
    text = capsys.readouterr().out
    assert "ERT: inversion" in text
    assert "smoothing" in text
    steps = model.fit_history_.query("stage == 'inversion'")
    assert len(steps) >= model.n_iter_ > 0
    assert steps["misfit"].notna().any()


def test_verbose_changes_no_result(line, capsys):
    quiet = wx.ERT().fit(line).section_
    loud = wx.ERT(verbose=3).fit(line).section_
    pd.testing.assert_frame_equal(quiet, loud)


def test_warnings_name_the_file_of_the_user(line):
    with pytest.warns(ConvergenceWarning) as seen:
        wx.ERT(max_iter=1).fit(line)
    assert seen[0].filename == __file__
    X, flow = wx.datasets.load_bagoue(return_X_y=True)
    with pytest.warns(WatexWarning, match="sfi") as seen:
        wx.GroundwaterRegressor("ridge").fit(X, flow)
    assert seen[0].filename == __file__
    sites = pd.DataFrame(
        {"erp": [wx.datasets.load_gbalo(line=1), "missing.csv"]}
    )
    for call in ("fit", "fit_transform", "measure"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(wx.SurveyFeatures(on_error="skip"), call)(sites)
        assert caught, call
        if call == "measure":
            assert caught[0].filename == __file__


def test_simulations_of_a_surrogate(capsys):
    model = wx.Surrogate(
        {"a": (1, 2)}, n_simulations=16, random_state=0, verbose=2
    ).fit(lambda a: [a, a**2])
    assert "simulations: 16/16" in capsys.readouterr().out
    done = model.fit_history_.query("stage == 'simulations'")
    assert len(done) == 16


@pytest.mark.parametrize(
    ("name", "live"),
    [
        (r"\msys-dd50a72ab4668b33-pty0-to-master", True),
        (r"\cygwin-e022582115c10879-pty4-from-master", True),
        (r"\Device\NamedPipe\other", False),
        ("", False),
    ],
)
def test_the_terminal_of_git_bash(name, live):
    assert bool(progress._MSYS.search(name)) is live


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(3.21, "3.2 s"), (59.99, "1 min 0 s"), (3720, "1 h 2 min")],
)
def test_durations(seconds, text):
    assert progress._duration(seconds) == text


def test_listen_gets_each_step_and_can_stop():
    seen = []
    with listen(seen.append):
        Slow().fit()
    assert [s["step"] for s in seen] == [1, 2, 3]
    assert {s["total"] for s in seen} == {3}
    assert seen[-1]["misfit"] == 1.0

    def stop(step):
        if step["step"] == 2:
            raise KeyboardInterrupt

    model = Slow()
    with pytest.raises(KeyboardInterrupt), listen(stop):
        model.fit()
    assert len(model.fit_history_) == 2
    Slow().fit()  # nobody listens any more
    assert len(seen) == 3
