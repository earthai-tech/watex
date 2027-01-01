"""Validation of predictions at places without a borehole."""

from ._spatial import SpatialBlockKFold
from ._time import validate_in_time
from ._validate import validate_boreholes, validate_spatially

__all__ = [
    "SpatialBlockKFold",
    "validate_boreholes",
    "validate_in_time",
    "validate_spatially",
]
