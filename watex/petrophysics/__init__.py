"""Rock models that link electrical and hydraulic properties."""

from ._decay import StretchedExponential
from ._permeability import SIPPermeabilityRegressor
from ._rocks import (
    ArchieModel,
    SurfaceConductivityModel,
    WaxmanSmitsModel,
    archie,
)
from ._spectra import (
    ColeCole,
    DebyeDecomposition,
    DoubleColeCole,
    HavriliakNegami,
    MaximumPhaseAngle,
)

__all__ = [
    "ArchieModel",
    "ColeCole",
    "DebyeDecomposition",
    "DoubleColeCole",
    "HavriliakNegami",
    "MaximumPhaseAngle",
    "SIPPermeabilityRegressor",
    "StretchedExponential",
    "SurfaceConductivityModel",
    "WaxmanSmitsModel",
    "archie",
]
