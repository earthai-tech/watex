"""Electrodes, arrays and measurements of an electrical survey."""

from ._arrays import make_survey
from ._shots import Shot, SpreadSpectrumSurvey
from ._spectral import SpectralSurvey
from ._survey import ElectricalSurvey

__all__ = [
    "Shot",
    "SpreadSpectrumSurvey",
    "ElectricalSurvey",
    "SpectralSurvey",
    "make_survey",
]
