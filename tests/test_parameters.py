"""Wrong values of parameters are refused before the calculation."""

import importlib
import inspect
import pkgutil

import numpy as np
import pytest
from sklearn.base import BaseEstimator

import watex
from watex import SpatialBlockKFold, make_survey
from watex.api.progress import Tracked
from watex.compat.sklearn import (
    COUNT,
    FRACTION,
    JOBS,
    NOT_NEGATIVE,
    NUMBER,
    POSITIVE,
    SEED,
    SHARE,
    YES_NO,
    HasMethods,
    StrOptions,
    check_params,
    validate_params,
    whole_from,
)
from watex.exceptions import ValidationError


def estimators():
    found = set()
    for module in pkgutil.walk_packages(watex.__path__, "watex."):
        if module.name.endswith("__main__"):
            continue
        for item in vars(
            importlib.import_module(module.name)
        ).values():
            if (
                inspect.isclass(item)
                and issubclass(item, Tracked)
                and issubclass(item, BaseEstimator)
                and item.__module__.startswith("watex.")
                and item._get_param_names()
                and not item.__name__.startswith("_")
            ):
                found.add(item)
    return sorted(found, key=lambda item: item.__name__)


ESTIMATORS = estimators()
RULES = [
    (item, name)
    for item in ESTIMATORS
    for name, rule in item._parameter_constraints.items()
    if rule != "no_validation"
]


def options_of(item):
    """Return a value for each option that has no default."""
    return {
        name: BaseEstimator()
        for name, p in inspect.signature(item).parameters.items()
        if p.default is p.empty
    }


@pytest.mark.parametrize("item", ESTIMATORS)
def test_every_option_has_a_rule(item):
    options = set(item._get_param_names()) - {"verbose"}
    assert options == set(item._parameter_constraints)


@pytest.mark.parametrize("item", ESTIMATORS)
def test_defaults_follow_the_rules(item):
    defaults = {
        name: p.default
        for name, p in inspect.signature(item).parameters.items()
        if p.default is not p.empty
    }
    check_params(item._parameter_constraints, defaults)


@pytest.mark.parametrize(("item", "name"), RULES)
def test_fit_refuses_a_wrong_option_before_the_data(item, name):
    # The data are wrong too, and the option comes first.
    values = [object(), -7.5, "nothing like this"]
    for value in values:
        model = item(**options_of(item) | {name: value})
        needed = [
            p
            for p in inspect.signature(model.fit).parameters.values()
            if p.default is p.empty and p.kind is not p.VAR_KEYWORD
        ]
        args = {p.name: 1 for p in needed}
        rules = {
            k: v
            for k, v in item._parameter_constraints.items()
            if k == name
        }
        try:
            check_params(rules, {name: value})
        except ValidationError:
            with pytest.raises(ValidationError, match="must be"):
                model.fit(**args)
        else:
            # A free number, such as a place, or the name of a column.
            free = str in item._parameter_constraints[name]
            assert value == -7.5 or free


@pytest.mark.parametrize(
    ("rule", "right", "wrong", "message"),
    [
        (
            NUMBER,
            [-3, 2.5, np.float32(1)],
            [np.nan, np.inf],
            "a number",
        ),
        (POSITIVE, [1, 0.1], [0, -1, "x", None], "a number above 0"),
        (NOT_NEGATIVE, [0, 3], [-0.1], "a number, 0 or more"),
        (FRACTION, [0.03], [0, 1], "a number between 0 and 1"),
        (SHARE, [0, 1], [1.1], "a number from 0 to 1"),
        (
            COUNT,
            [1, np.int64(4)],
            [0, 2.0, True],
            "a whole number from 1",
        ),
        (
            [whole_from(2, 10)],
            [2, 10],
            [11],
            "a whole number from 2 to 10",
        ),
        (JOBS, [1, -1, None], [0], "up to -1 or None"),
        (YES_NO, [True, np.False_], ["no", 1], "True or False"),
        (
            SEED,
            [None, 0],
            ["a", -1],
            "a whole number from 0, a RandomState",
        ),
        (
            ["array-like"],
            [[1], (1,)],
            ["ab", {}, 3],
            "a list or an array",
        ),
        ([dict, None], [{}, None], [3], "a dict or None"),
        ([BaseEstimator], [BaseEstimator()], [3], "a BaseEstimator"),
        ([StrOptions(["b", "a"])], ["a"], ["c", 1], "one of 'b', 'a'"),
    ],
)
def test_rules(rule, right, wrong, message):
    for value in right:
        check_params({"it": rule}, {"it": value})
    for value in wrong:
        with pytest.raises(ValidationError) as error:
            check_params({"it": rule}, {"it": value})
        text = str(error.value)
        assert text.startswith("`it` must be ")
        assert message in text


@pytest.mark.parametrize(
    ("rule", "value", "hint"),
    [
        (FRACTION, 5, "so 5 percent is 0.05"),
        (POSITIVE, "12", "without quotes"),
        ([StrOptions(["wenner"])], "wener", "Did you mean 'wenner'"),
        ([HasMethods(["fit", "predict"])], 3, "`fit` and `predict`"),
    ],
)
def test_hints(rule, value, hint):
    with pytest.raises(ValidationError, match=hint):
        check_params({"it": rule}, {"it": value})


def test_functions():
    with pytest.raises(ValidationError, match="`spacing`.*quotes"):
        make_survey(spacing="5")
    with pytest.raises(ValidationError, match="`n_splits`.*from 2"):
        SpatialBlockKFold(1, block_size=1000)


def test_decorator_keeps_the_function():
    @validate_params({"depth": POSITIVE})
    def drill(depth, *, bit="tricone"):
        """Drill."""
        return depth, bit

    assert drill.__doc__ == "Drill."
    assert drill(3) == drill(depth=3) == (3, "tricone")
    with pytest.raises(TypeError, match="depth"):
        drill()
    with pytest.raises(TypeError, match="no parameter 'deep'"):
        validate_params({"deep": POSITIVE})(drill)
