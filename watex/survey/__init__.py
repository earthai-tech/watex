"""Electrodes, arrays and measurements of an electrical survey."""

from ._arrays import make_borehole_survey, make_survey
from ._gradient import gradient_factor
from ._join import join_surveys
from ._shots import Shot, SpreadSpectrumSurvey
from ._spectral import SpectralSurvey
from ._survey import ElectricalSurvey
from ._water import Water

__all__ = [
    "Shot",
    "SpreadSpectrumSurvey",
    "ElectricalSurvey",
    "SpectralSurvey",
    "Water",
    "gradient_factor",
    "join_surveys",
    "make_borehole_survey",
    "make_survey",
]
