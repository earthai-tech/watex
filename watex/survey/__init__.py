"""Electrodes, arrays and measurements of an electrical survey."""

from ._arrays import make_borehole_survey, make_survey
from ._gradient import gradient_factor
from ._refraction import RefractionSurvey, make_refraction
from ._shots import Shot, SpreadSpectrumSurvey
from ._site import SiteSurvey, Tank, join_sites
from ._site_plan import make_site_survey
from ._spectral import SpectralSurvey
from ._survey import ElectricalSurvey
from ._water import Water

__all__ = [
    "RefractionSurvey",
    "Shot",
    "SpreadSpectrumSurvey",
    "ElectricalSurvey",
    "SiteSurvey",
    "SpectralSurvey",
    "Tank",
    "Water",
    "gradient_factor",
    "make_borehole_survey",
    "join_sites",
    "make_site_survey",
    "make_refraction",
    "make_survey",
]
