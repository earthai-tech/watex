"""Type names used in signatures."""

from __future__ import annotations

from os import PathLike as _PathLike
from typing import TypeAlias, Union

import pandas as pd
from numpy.typing import ArrayLike, NDArray

__all__ = ["ArrayLike", "NDArray", "PathLike", "SurveyLike"]

PathLike: TypeAlias = Union[str, _PathLike]
SurveyLike: TypeAlias = Union[str, _PathLike, pd.DataFrame]
