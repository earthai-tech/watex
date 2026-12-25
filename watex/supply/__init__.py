"""Water supply of villages: needs, priorities, shared data."""

from ._exchange import read_water4all, write_water4all
from ._forecast import SupplyForecast
from ._points import WaterPoints
from ._priority import PriorityIndex

__all__ = [
    "PriorityIndex",
    "SupplyForecast",
    "WaterPoints",
    "read_water4all",
    "write_water4all",
]
