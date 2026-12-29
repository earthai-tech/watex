from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..api.typing import NDArray
from ._volume import VolumeSolver

__all__ = ["SplitSolver"]


class SplitSolver:
    """The potentials of a large site, one part after the other.

    Each part has its own cells: fine under its electrodes, and larger
    around. It gives the same answers as a
    :class:`~watex.forward.VolumeSolver` for the whole site, with less
    memory.

    Parameters
    ----------
    solvers : sequence of VolumeSolver
        One for each part.
    cells : sequence of ndarray of int
        For each cell of a part, that of the whole site.
    rows : sequence of ndarray of int
        The measurements of each part.

    Attributes
    ----------
    uniform : ndarray
        Resistance of each measurement over a uniform ground of
        1 ohm.m, with the hills.
    """

    def __init__(
        self,
        solvers: Sequence[VolumeSolver],
        cells: Sequence[NDArray],
        rows: Sequence[NDArray],
    ) -> None:
        self._parts = list(zip(solvers, cells, rows, strict=True))
        self._count = sum(map(len, rows))
        self.uniform = np.empty(self._count)
        for solver, _, some in self._parts:
            self.uniform[some] = solver.uniform

    def measure(self, resistivity: NDArray) -> NDArray:
        """Return the resistance of each measurement (ohm)."""
        out = np.empty(self._count)
        for solver, cells, some in self._parts:
            out[some] = solver.measure(resistivity[cells])
        return out

    def sensitivity(
        self, resistivity: NDArray, blocks: NDArray, count: int
    ) -> tuple[NDArray, NDArray]:
        """Return the resistances and their derivatives.

        The same as in :class:`~watex.forward.VolumeSolver`.
        """
        voltage = np.empty(self._count)
        out = np.empty((self._count, count), dtype=np.float32)
        for solver, cells, some in self._parts:
            voltage[some], out[some] = solver.sensitivity(
                resistivity[cells], blocks[cells], count
            )
        return voltage, out
