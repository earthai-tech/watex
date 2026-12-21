from __future__ import annotations

import numpy as np

from ._base import Backend


def numpy_backend() -> Backend:
    return Backend(
        name="numpy",
        xp=np,
        asarray=lambda x: np.asarray(x, dtype=np.float64),
        to_numpy=np.asarray,
    )
