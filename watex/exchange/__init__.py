"""Give surveys and models to pyGIMLi and SimPEG, and take theirs."""

from ._gimli import from_pygimli, to_pygimli
from ._simpeg import from_simpeg, to_simpeg

__all__ = [
    "from_pygimli",
    "from_simpeg",
    "to_pygimli",
    "to_simpeg",
]
