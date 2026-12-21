import pytest

from watex.decorators import (
    deprecated,
    renamed_parameter,
    requires,
    with_docs,
)
from watex.exceptions import DependencyError, WatexDeprecationWarning


def test_deprecated_warns_at_the_call_site():
    @deprecated("Use `new`.")
    def old(x):
        return x + 1

    with pytest.warns(
        WatexDeprecationWarning, match="Use `new`"
    ) as record:
        assert old(1) == 2
    assert record[0].filename == __file__


def test_renamed_parameter():
    @renamed_parameter("rho", "resistivity")
    def f(*, resistivity=0):
        return resistivity

    assert f(resistivity=3) == 3
    with pytest.warns(
        WatexDeprecationWarning, match="renamed `resistivity`"
    ):
        assert f(rho=5) == 5
    with pytest.raises(TypeError, match="old name"):
        f(rho=1, resistivity=2)


def test_renamed_parameter_rejects_a_wrong_name():
    with pytest.raises(TypeError, match="no parameter"):
        renamed_parameter("a", "b")(lambda c: c)


def test_requires():
    @requires("watex_missing_package")
    def f():
        return 1

    with pytest.raises(
        DependencyError, match="pip install watex_missing_package"
    ):
        f()


def test_with_docs_keeps_indentation():
    @with_docs({"ax": "\n    ax : Axes\n        Where to draw.\n    "})
    def f():
        """Plot 100%.

        Parameters
        ----------
        %(ax)s
        """

    assert "        ax : Axes\n            Where to draw.\n" in _raw(f)
    assert "100%" in f.__doc__


def _raw(f):
    # Python 3.13 removes the common indentation of docstrings.
    lines = f.__doc__.splitlines()
    pad = " " * (8 - (len(lines[2]) - len(lines[2].lstrip())))
    return "\n".join(pad + x for x in lines) + "\n"


def test_with_docs_rejects_unknown_names():
    with pytest.raises(KeyError):

        @with_docs({})
        def f():
            """
            %(typo)s
            """
