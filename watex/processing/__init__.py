"""From signals to resistances and phases."""

from ._signals import pseudorandom_signal, shot_from_signals
from ._spread import SpreadSpectrumProcessor

__all__ = [
    "SpreadSpectrumProcessor",
    "pseudorandom_signal",
    "shot_from_signals",
]
