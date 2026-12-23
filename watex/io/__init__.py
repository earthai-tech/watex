"""Read field files: profiles, soundings, sections, tests, analyses."""

from ._boreholes import read_boreholes
from ._erp import read_erp, read_profiles
from ._ert import read_ert
from ._flow import read_flow_tests
from ._gradient import read_gradient
from ._pumping import read_pumping
from ._sip import read_sip
from ._sp import read_sp
from ._srs import read_srs
from ._syscal import read_syscal
from ._ves import read_soundings, read_ves
from ._water import read_water
from ._waypoints import read_waypoints

__all__ = [
    "read_boreholes",
    "read_erp",
    "read_ert",
    "read_flow_tests",
    "read_gradient",
    "read_profiles",
    "read_pumping",
    "read_sip",
    "read_sp",
    "read_srs",
    "read_soundings",
    "read_syscal",
    "read_ves",
    "read_water",
    "read_waypoints",
]
