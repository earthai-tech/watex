"""NumPy differences between 1.26 and 2.x."""

from __future__ import annotations

import numpy as np

__all__ = ["trapezoid"]

# ``trapz`` was renamed in NumPy 2.0.
trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
