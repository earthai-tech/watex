import inspect

import pytest
import sklearn.exceptions

from watex import exceptions as ex


def test_all_classes_have_a_watex_parent():
    for name in ex.__all__:
        assert issubclass(
            getattr(ex, name), (ex.WatexError, ex.WatexWarning)
        )


@pytest.mark.parametrize(
    "error, standard",
    [
        (ex.SurveyError, ValueError),
        (ex.DependencyError, ImportError),
        (ex.NotFittedError, sklearn.exceptions.NotFittedError),
        (ex.WatexDeprecationWarning, FutureWarning),
    ],
)
def test_standard_except_clauses_work(error, standard):
    with pytest.raises(standard):
        raise error("x")


def test_every_class_is_documented_and_exported():
    classes = {
        n
        for n, c in vars(ex).items()
        if inspect.isclass(c) and c.__module__ == ex.__name__
    }
    assert classes == set(ex.__all__)
    assert all(getattr(ex, n).__doc__ for n in classes)
