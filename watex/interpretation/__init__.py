"""Three-dimensional blocks of the ground, and the bodies in them."""

from ._block import GroundBlock
from ._bodies import TargetBodies
from ._build import make_block
from ._drillholes import Drillholes, make_drillholes
from ._ore import OreEstimate
from ._quarry import QuarryEstimate
from ._target import TargetSection
from ._view3d import View3D, check_boreholes
from ._volume import ERT3D, IP3D

__all__ = [
    "ERT3D",
    "Drillholes",
    "GroundBlock",
    "IP3D",
    "OreEstimate",
    "QuarryEstimate",
    "TargetBodies",
    "TargetSection",
    "View3D",
    "check_boreholes",
    "make_block",
    "make_drillholes",
]
