"""Correct the field data, and turn signals into resistances."""

from ._processor import DataProcessor
from ._signals import pseudorandom_signal, shot_from_signals
from ._spread import SpreadSpectrumProcessor

__all__ = [
    "DataProcessor",
    "SpreadSpectrumProcessor",
    "pseudorandom_signal",
    "shot_from_signals",
]
