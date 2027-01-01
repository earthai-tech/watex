"""Give surveys, models and results to other programs."""

from ._gimli import from_pygimli, to_pygimli
from ._mining import write_model
from ._simpeg import from_simpeg, to_simpeg

__all__ = [
    "from_pygimli",
    "from_simpeg",
    "to_pygimli",
    "to_simpeg",
    "write_model",
]
