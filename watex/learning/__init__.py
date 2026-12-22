"""Prediction of groundwater from geophysical features."""

from ._features import (
    collect_features,
    flow_classes,
    permeability_classes,
)
from ._mixture import MXS
from ._models import GroundwaterClassifier, GroundwaterRegressor
from ._surrogate import Surrogate

__all__ = [
    "MXS",
    "GroundwaterClassifier",
    "GroundwaterRegressor",
    "Surrogate",
    "collect_features",
    "flow_classes",
    "permeability_classes",
]
