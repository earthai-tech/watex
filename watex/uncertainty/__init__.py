"""How far a prediction can be from the truth."""

from ._conformal import (
    ConformalClassifier,
    ConformalRegressor,
    check_coverage,
)

__all__ = [
    "ConformalClassifier",
    "ConformalRegressor",
    "check_coverage",
]
