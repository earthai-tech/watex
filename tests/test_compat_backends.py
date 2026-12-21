import threading

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone

from watex import backends
from watex.compat.aliases import make_alias
from watex.compat.numpy import trapezoid
from watex.compat.pandas import is_text
from watex.exceptions import ValidationError, WatexDeprecationWarning


def test_function_alias():
    def new(x, y=1):
        """Doc."""
        return x + y

    old = make_alias(new, "watex.utils.old", "watex.new")
    with pytest.warns(
        WatexDeprecationWarning, match="Use `watex.new`"
    ) as record:
        assert old(1, y=2) == 3
    assert record[0].filename == __file__
    assert old.__doc__ == "Doc."


def test_class_alias_works_like_the_class():
    class New(BaseEstimator):
        def __init__(self, depth=1):
            self.depth = depth

    Old = make_alias(New, "watex.Old", "watex.New")  # noqa: N806
    with pytest.warns(WatexDeprecationWarning):
        obj = Old(depth=5)
    assert isinstance(obj, New) and isinstance(obj, Old)
    assert obj.get_params() == {"depth": 5}
    with pytest.warns(WatexDeprecationWarning):
        assert clone(obj).depth == 5

    class Child(Old):
        pass

    with pytest.warns(WatexDeprecationWarning):
        assert isinstance(Child(), Child)


def test_trapezoid():
    assert trapezoid([0.0, 1.0], [0.0, 2.0]) == 1.0


def test_is_text():
    assert is_text(pd.Series(["a", None]))
    assert is_text(pd.Series(["a"], dtype="string"))
    assert not is_text(pd.Series([1.0]))
    assert not is_text(pd.Series([1, "a"], dtype=object))


@pytest.fixture
def fake_backend(monkeypatch):
    calls = []

    def factory():
        calls.append(1)
        return backends.Backend("fake", np, np.asarray, np.asarray)

    monkeypatch.setattr(
        backends, "_factories", dict(backends._factories)
    )
    monkeypatch.setattr(backends, "_loaded", {})
    backends.register_backend("fake", factory)
    yield calls
    backends.set_backend("numpy")


def test_backend_choice(fake_backend):
    assert backends.get_backend().name == "numpy"
    assert backends.list_backends() == ["fake", "numpy"]
    assert fake_backend == []
    with backends.use_backend("fake") as b:
        assert backends.get_backend() is b
    assert backends.get_backend().name == "numpy"
    backends.set_backend("fake")
    seen = []
    t = threading.Thread(
        target=lambda: seen.append(backends.get_backend().name)
    )
    t.start()
    t.join()
    assert seen == ["fake"] and fake_backend == [1]


def test_backend_errors(fake_backend):
    with pytest.raises(
        ValidationError, match="Available: fake, numpy"
    ):
        backends.set_backend("jax")
    with pytest.raises(ValidationError, match="already registered"):
        backends.register_backend("numpy", lambda: None)


def test_numpy_backend_uses_double_precision():
    b = backends.get_backend()
    assert b.asarray([1, 2]).dtype == np.float64
    assert b.to_numpy(b.xp.exp(b.asarray([0.0]))).tolist() == [1.0]
